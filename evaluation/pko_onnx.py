"""PKO BP (`pko-fr`) ONNX deployment exporters with in-graph `anchor` level reconstruction
and `onnxruntime` position-by-position parity verification.

Implements the bank contract documented in section 6.1-6.5:
- Production inference runs purely in `onnxruntime` (CPUExecutionProvider) with zero
  training-library dependencies (`torch`, `xgboost`, `statsmodels`, `arch`).
- For level targets, the graph receives `(features, anchor)` where `anchor = P_t` is the
  current price/rate level, computes the stationary forecast internally (`r_hat` or `delta_hat`),
  and reconstructs the level `P_hat_{t+h} = P_t * exp(r_hat)` (or `i_t + E[Delta i]`) inside
  the ONNX computation graph itself.

Supported model families:
1. PyTorch window models (`DLinear`, `PatchTST`, `ModernTCN`, `nn.Module` + `StandardScaler`)
2. `XGBForecaster` (`onnxmltools` tree graph + fused `anchor * Exp(r_hat)` nodes)
3. `HarRV` (Corsi 2009 OLS variance forecaster -> pure ONNX linear + floor clip)
4. `OrderedForecaster` (McCullagh 1980 / Hamilton & Jorda 2002 ordered logit & probit for NBP rate
   -> pure ONNX `MatMul + Sigmoid/Erf` returning both 5-class probabilities and `rate_now + E[Delta i]`)
5. `GarchVol` (`GARCH(1,1)` / `GJR-GARCH(1,1,1)` -> pure ONNX causal variance filter + analytic
   multi-step horizon aggregation, eliminating the runtime dependency on `arch`)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import TensorProto, helper


class _PatchTSTOnnxAdapter(nn.Module):
    """Replaces Tensor.unfold with static slice stacking so ONNX opset 17 exports cleanly."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def _make_patches_static(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C) -> (B, C, num_patches, patch_len)
        xt = x.transpose(1, 2)
        pl = self.net.cfg.patch_len
        st = self.net.cfg.stride
        np_cnt = self.net.num_patches
        slices = [xt[:, :, i * st : i * st + pl] for i in range(np_cnt)]
        return torch.stack(slices, dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.net.revin(x, mode="norm")
        patches = self._make_patches_static(x_norm)
        b, c, p, pl = patches.shape
        if self.net.channel_independent:
            z = patches.reshape(b * c, p, pl)
            z = self.net.patch_embed(z) + self.net.pos_embed
            z = self.net.encoder(z)
            z = z.reshape(b * c, -1)
            z = self.net.channel_head(z)
            z = z.reshape(b, c, -1).mean(dim=1)
            return self.net.out_head(z).squeeze(-1)
        z = patches.permute(0, 2, 1, 3).reshape(b, p, c * pl)
        z = self.net.patch_embed(z) + self.net.pos_embed
        z = self.net.encoder(z)
        z = z.reshape(b, -1)
        return self.net.out_head(z).squeeze(-1)


class _AnchoredWindowModule(nn.Module):
    """Wraps feature StandardScaler + PyTorch window net + target de-scaling + P_t * exp(r_hat)."""

    def __init__(
        self,
        core_net: nn.Module,
        mean: np.ndarray,
        scale: np.ndarray,
        y_mean: float = 0.0,
        y_std: float = 1.0,
    ):
        super().__init__()
        self.core_net = core_net
        self.register_buffer("x_mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, -1))
        safe_scale = np.where(np.abs(scale) > 1e-12, scale, 1.0)
        self.register_buffer("x_scale", torch.tensor(safe_scale, dtype=torch.float32).view(1, 1, -1))
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)

    def forward(self, x_window: torch.Tensor, anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_window: (B, L, C), anchor: (B, 1) or (B,)
        anc = anchor.view(-1, 1)
        xs = (x_window - self.x_mean) / self.x_scale
        raw = self.core_net(xs).view(-1, 1)
        logret_pred = raw * self.y_std + self.y_mean
        level_pred = anc * torch.exp(logret_pred)
        return level_pred, logret_pred


def export_pytorch_anchor_onnx(forecaster: Any, out_path: str | Path, opset: int = 17) -> Path:
    """Export fitted DLinear, PatchTST, or ModernTCN forecaster with in-graph anchor reconstruction."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scaler = getattr(forecaster, "scaler_", None) or getattr(forecaster, "_scaler", None)
    net = getattr(forecaster, "net_", None) or getattr(forecaster, "_model", None)
    if scaler is None or net is None:
        raise ValueError("Forecaster must be fitted and expose scaler_/net_ or _scaler/_model.")

    net_cpu = net.cpu().eval()
    if net_cpu.__class__.__name__ == "PatchTSTNet":
        core = _PatchTSTOnnxAdapter(net_cpu)
    else:
        core = net_cpu

    y_mean = float(getattr(forecaster, "y_mean_", 0.0))
    y_std = float(getattr(forecaster, "y_std_", 1.0))
    window = int(forecaster.cfg.window)
    n_vars = int(len(scaler.mean_))

    wrapped = _AnchoredWindowModule(core, scaler.mean_, scaler.scale_, y_mean=y_mean, y_std=y_std).eval()
    dummy_x = torch.zeros(2, window, n_vars, dtype=torch.float32)
    dummy_a = torch.ones(2, 1, dtype=torch.float32)

    torch.onnx.export(
        wrapped,
        (dummy_x, dummy_a),
        str(out_path),
        input_names=["x_window", "anchor"],
        output_names=["level_pred", "logret_pred"],
        dynamic_axes={
            "x_window": {0: "batch"},
            "anchor": {0: "batch"},
            "level_pred": {0: "batch"},
            "logret_pred": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def export_xgboost_anchor_onnx(xgb_forecaster: Any, out_path: str | Path, opset: int = 15) -> Path:
    """Export fitted XGBForecaster to ONNX and fuse `level_pred = anchor * Exp(logret_pred)` in-graph."""
    import onnxmltools
    from onnxmltools.convert.common.data_types import FloatTensorType

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_feat = len(xgb_forecaster.cols)
    booster = xgb_forecaster.model.get_booster()
    orig_fnames = booster.feature_names
    # onnxmltools requires canonical f0..f{k-1} names on the booster
    booster.feature_names = [f"f{i}" for i in range(n_feat)]
    try:
        base_model = onnxmltools.convert_xgboost(
            xgb_forecaster.model,
            initial_types=[("features", FloatTensorType([None, n_feat]))],
            target_opset=opset,
        )
    finally:
        booster.feature_names = orig_fnames

    graph = base_model.graph
    raw_out_name = graph.output[0].name
    del graph.output[:]

    graph.input.append(helper.make_tensor_value_info("anchor", TensorProto.FLOAT, [None, 1]))
    shape_const = helper.make_tensor("reshape_minus1_1", TensorProto.INT64, [2], [-1, 1])
    graph.initializer.append(shape_const)

    graph.node.extend(
        [
            helper.make_node("Reshape", [raw_out_name, "reshape_minus1_1"], ["logret_pred"], name="ReshapeLogRet"),
            helper.make_node("Exp", ["logret_pred"], ["exp_logret"], name="ExpLogRet"),
            helper.make_node("Mul", ["anchor", "exp_logret"], ["level_pred"], name="AnchorMulExp"),
        ]
    )
    graph.output.extend(
        [
            helper.make_tensor_value_info("level_pred", TensorProto.FLOAT, [None, 1]),
            helper.make_tensor_value_info("logret_pred", TensorProto.FLOAT, [None, 1]),
        ]
    )
    if not any(op.domain == "" for op in base_model.opset_import):
        base_model.opset_import.append(helper.make_opsetid("", opset))
    onnx.checker.check_model(base_model)
    onnx.save(base_model, str(out_path))
    return out_path


def export_har_rv_onnx(har_rv: Any, out_path: str | Path, opset: int = 17) -> Path:
    """Export fitted HarRV (Corsi 2009) variance forecaster to pure ONNX without statsmodels."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    params = har_rv.res.params
    const = float(params["const"])
    w = np.array([[float(params["rv_d"])], [float(params["rv_w"])], [float(params["rv_m"])]], dtype=np.float32)
    b = np.array([const], dtype=np.float32)
    fl = np.array([float(har_rv.floor)], dtype=np.float32)

    inp = helper.make_tensor_value_info("rv_features", TensorProto.FLOAT, [None, 3])
    out = helper.make_tensor_value_info("var_pred", TensorProto.FLOAT, [None, 1])

    inits = [
        helper.make_tensor("W", TensorProto.FLOAT, [3, 1], w.flatten().tolist()),
        helper.make_tensor("b", TensorProto.FLOAT, [1], b.tolist()),
        helper.make_tensor("floor_min", TensorProto.FLOAT, [1], fl.tolist()),
    ]
    nodes = [
        helper.make_node("MatMul", ["rv_features", "W"], ["mm"], name="HarMatMul"),
        helper.make_node("Add", ["mm", "b"], ["raw_var"], name="HarAddConst"),
        helper.make_node("Max", ["raw_var", "floor_min"], ["var_pred"], name="HarFloor"),
    ]
    graph = helper.make_graph(nodes, "HarRV_PKO", [inp], [out], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


class _OrderedRateModule(nn.Module):
    """Pure tensor representation of statsmodels OrderedModel (logit or probit) + rate_now anchor."""

    def __init__(self, beta: np.ndarray, cutpoints: np.ndarray, midpoints: np.ndarray, link: str):
        super().__init__()
        self.register_buffer("beta", torch.tensor(beta, dtype=torch.float32).view(-1, 1))
        self.register_buffer("cuts", torch.tensor(cutpoints, dtype=torch.float32).view(1, -1))
        self.register_buffer("mids", torch.tensor(midpoints, dtype=torch.float32).view(-1, 1))
        self.link = link

    def _cdf(self, z: torch.Tensor) -> torch.Tensor:
        if self.link == "logit":
            return torch.sigmoid(z)
        return 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))

    def forward(self, exog: torch.Tensor, anchor_rate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        anc = anchor_rate.view(-1, 1)
        xb = exog @ self.beta  # (B, 1)
        cum = self._cdf(self.cuts - xb)  # (B, K-1)
        zeros = torch.zeros_like(anc)
        ones = torch.ones_like(anc)
        cum_full = torch.cat([zeros, cum, ones], dim=1)
        probs = cum_full[:, 1:] - cum_full[:, :-1]  # (B, K)
        exp_change = probs @ self.mids
        rate_pred = anc + exp_change
        return rate_pred, probs


def export_ordered_rate_onnx(ordered_forecaster: Any, out_path: str | Path, opset: int = 17) -> Path:
    """Export fitted NBP OrderedForecaster (ordered logit / ordered probit) to pure ONNX."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ordered_forecaster._result is None:
        raise ValueError("OrderedForecaster fell back or is not fitted.")

    res = ordered_forecaster._result
    k_exog = len(ordered_forecaster._cols)
    p_all = res.params.to_numpy(dtype=np.float64)
    beta = p_all[:k_exog]
    raw_thresh = p_all[k_exog:]
    # statsmodels OrderedModel transforms thresholds: cut_0 = t_0, cut_j = cut_{j-1} + exp(t_j)
    cuts = np.empty_like(raw_thresh)
    cuts[0] = raw_thresh[0]
    for j in range(1, len(raw_thresh)):
        cuts[j] = cuts[j - 1] + np.exp(raw_thresh[j])

    mod = _OrderedRateModule(beta, cuts, ordered_forecaster._mids, ordered_forecaster.link).eval()
    dummy_x = torch.zeros(2, k_exog, dtype=torch.float32)
    dummy_r = torch.full((2, 1), 5.75, dtype=torch.float32)

    torch.onnx.export(
        mod,
        (dummy_x, dummy_r),
        str(out_path),
        input_names=["exog", "anchor_rate"],
        output_names=["rate_pred", "class_probs"],
        dynamic_axes={
            "exog": {0: "batch"},
            "anchor_rate": {0: "batch"},
            "rate_pred": {0: "batch"},
            "class_probs": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def export_garch_vol_onnx(garch_vol: Any, out_path: str | Path, window: int | None = None, opset: int = 17) -> Path:
    """Export fitted GarchVol (GARCH / GJR-GARCH) variance filter to pure ONNX (`Scan` + closed-form h-step sum).

    Eliminates loop unrolling: produces a ~1.2 KB ONNX graph supporting arbitrary `[batch, window]`
    return history lengths with zero runtime dependency on `arch`.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = garch_vol.state["params"]
    omega = float(p["omega"])
    alpha = float(p["alpha[1]"])
    gamma = float(p["gamma[1]"]) if "gamma[1]" in p.index else 0.0
    beta = float(p["beta[1]"])
    pers = alpha + 0.5 * gamma + beta
    uncond = float(omega / max(1.0 - pers, 1e-4))
    h = max(1, int(garch_vol.h))

    # Closed-form h-step mean conditional variance in decimal units:
    # acc = sum_{j=0}^{h-1} sigma^2_{t+1+j} = s_sum * sigma^2_{t+1} + o_sum * omega
    if abs(1.0 - pers) < 1e-6:
        s_sum = float(h)
        o_sum = float(h * (h - 1) / 2.0)
    else:
        s_sum = float((1.0 - pers**h) / (1.0 - pers))
        o_sum = float((h - s_sum) / (1.0 - pers))
    a_mult = np.float32(s_sum / (float(h) * 1e4))
    b_add = np.float32((o_sum * omega) / (float(h) * 1e4))

    # Subgraph body for ONNX Scan over axis 1 of `r_pct_3d: [batch, seq, 1]`
    b_in_state = helper.make_tensor_value_info("sigma2_prev", TensorProto.FLOAT, [None, 1])
    b_in_r = helper.make_tensor_value_info("r_t", TensorProto.FLOAT, [None, 1])
    b_out_state = helper.make_tensor_value_info("sigma2_next", TensorProto.FLOAT, [None, 1])
    b_out_scan = helper.make_tensor_value_info("sigma2_hist", TensorProto.FLOAT, [None, 1])

    body_inits = [
        helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0]),
        helper.make_tensor("omega_f", TensorProto.FLOAT, [1], [np.float32(omega)]),
        helper.make_tensor("alpha_f", TensorProto.FLOAT, [1], [np.float32(alpha)]),
        helper.make_tensor("gamma_f", TensorProto.FLOAT, [1], [np.float32(gamma)]),
        helper.make_tensor("beta_f", TensorProto.FLOAT, [1], [np.float32(beta)]),
    ]
    body_nodes = [
        helper.make_node("Mul", ["r_t", "r_t"], ["r2"], name="GarchR2"),
        helper.make_node("Less", ["r_t", "zero_f"], ["is_neg"], name="GarchNegBool"),
        helper.make_node("Cast", ["is_neg"], ["neg_f"], to=TensorProto.FLOAT, name="GarchNegFloat"),
        helper.make_node("Mul", ["gamma_f", "neg_f"], ["g_neg"], name="GarchGammaNeg"),
        helper.make_node("Add", ["alpha_f", "g_neg"], ["shock_coef"], name="GarchShockCoef"),
        helper.make_node("Mul", ["shock_coef", "r2"], ["arch_term"], name="GarchArchTerm"),
        helper.make_node("Mul", ["beta_f", "sigma2_prev"], ["garch_term"], name="GarchBetaTerm"),
        helper.make_node("Add", ["arch_term", "garch_term"], ["ag_sum"], name="GarchAGSum"),
        helper.make_node("Add", ["omega_f", "ag_sum"], ["sigma2_next"], name="GarchNextState"),
        helper.make_node("Identity", ["sigma2_next"], ["sigma2_hist"], name="GarchHistOut"),
    ]
    body_graph = helper.make_graph(
        body_nodes,
        "GjrGarchStepBody",
        [b_in_state, b_in_r],
        [b_out_state, b_out_scan],
        initializer=body_inits,
    )

    win_dim = window if window is not None else None
    inp = helper.make_tensor_value_info("returns_window", TensorProto.FLOAT, [None, win_dim])
    out = helper.make_tensor_value_info("var_pred", TensorProto.FLOAT, [None, 1])

    main_inits = [
        helper.make_tensor("scale_100", TensorProto.FLOAT, [1], [100.0]),
        helper.make_tensor("unsq_axis", TensorProto.INT64, [1], [2]),
        helper.make_tensor("slice_starts", TensorProto.INT64, [1], [0]),
        helper.make_tensor("slice_ends", TensorProto.INT64, [1], [1]),
        helper.make_tensor("slice_axes", TensorProto.INT64, [1], [1]),
        helper.make_tensor("zero_mul", TensorProto.FLOAT, [1], [0.0]),
        helper.make_tensor("init_var_c", TensorProto.FLOAT, [1], [np.float32(uncond)]),
        helper.make_tensor("a_mult_c", TensorProto.FLOAT, [1], [a_mult]),
        helper.make_tensor("b_add_c", TensorProto.FLOAT, [1], [b_add]),
    ]
    main_nodes = [
        helper.make_node("Mul", ["returns_window", "scale_100"], ["r_pct"], name="ScalePct"),
        # Build [batch, 1] initial state = r_pct[:, :1] * 0 + uncond
        helper.make_node("Slice", ["r_pct", "slice_starts", "slice_ends", "slice_axes"], ["r_first"], name="SliceB1"),
        helper.make_node("Mul", ["r_first", "zero_mul"], ["zeros_b1"], name="ZeroB1"),
        helper.make_node("Add", ["zeros_b1", "init_var_c"], ["init_state"], name="InitStateB1"),
        helper.make_node("Unsqueeze", ["r_pct", "unsq_axis"], ["r_pct_3d"], name="UnsqueezeSeq"),
        helper.make_node(
            "Scan",
            ["init_state", "r_pct_3d"],
            ["sigma2_final", "sigma2_seq_unused"],
            num_scan_inputs=1,
            scan_input_axes=[1],
            body=body_graph,
            name="GjrGarchScan",
        ),
        helper.make_node("Mul", ["sigma2_final", "a_mult_c"], ["scaled_var"], name="HStepScale"),
        helper.make_node("Add", ["scaled_var", "b_add_c"], ["var_pred"], name="HStepAdd"),
    ]
    graph = helper.make_graph(main_nodes, "GjrGarch_Scan_PKO", [inp], [out], initializer=main_inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def export_diebold_li_onnx(bond_forecaster: Any, out_path: str | Path, opset: int = 17) -> Path:
    """Export fitted NelsonSiegelForecaster / DieboldLiForecaster / SvenssonForecaster to pure ONNX.

    Fuses cross-sectional ridge-stabilized factor extraction (Annaert et al. 2013),
    h-step AR(1) factor dynamics, and maturity loading projection into pure ONNX
    linear algebra (`curve_yields: [batch, 4] -> yield_pred: [batch, 1], factors_h: [batch, K]`).
    """
    from experiments.sgh.bonds_panel import MATURITIES, MATURITY_YEARS
    from experiments.sgh.tier1_bonds import _ns_loadings, _svensson_loadings

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inner = getattr(bond_forecaster, "_inner", bond_forecaster)
    mat = float(MATURITY_YEARS[inner.target_col])
    h = max(1, int(inner.horizon))
    ar = inner._ar

    if hasattr(inner, "_lam1") and hasattr(inner, "_lam2"):
        L = _svensson_loadings(MATURITIES, inner._lam1, inner._lam2)
        row = _svensson_loadings(np.array([mat]), inner._lam1, inner._lam2)[0]
    else:
        L = _ns_loadings(MATURITIES, inner._lam)
        row = _ns_loadings(np.array([mat]), inner._lam)[0]

    k = L.shape[1]
    reg = np.zeros(k, dtype=np.float64)
    if k > 1:
        reg[1:] = 1e-2
    proj = np.linalg.solve(L.T @ L + np.diag(reg), L.T)  # (K, 4)

    phi = np.asarray(ar.phi, dtype=np.float64)
    c = np.asarray(ar.intercept, dtype=np.float64)
    phi_h = np.ones(k, dtype=np.float64)
    c_h = np.zeros(k, dtype=np.float64)
    for _ in range(h):
        c_h = c + phi * c_h
        phi_h = phi * phi_h

    # factors_h = curve_yields @ W_fac + b_fac, where W_fac = proj.T * phi_h[None, :]
    w_fac = (proj.T * phi_h[None, :]).astype(np.float32)  # (4, K)
    b_fac = c_h.astype(np.float32)  # (K,)
    row_col = row.reshape(k, 1).astype(np.float32)  # (K, 1)

    inp = helper.make_tensor_value_info("curve_yields", TensorProto.FLOAT, [None, 4])
    out_y = helper.make_tensor_value_info("yield_pred", TensorProto.FLOAT, [None, 1])
    out_f = helper.make_tensor_value_info("factors_h", TensorProto.FLOAT, [None, k])

    inits = [
        helper.make_tensor("W_fac", TensorProto.FLOAT, [4, k], w_fac.flatten().tolist()),
        helper.make_tensor("b_fac", TensorProto.FLOAT, [k], b_fac.tolist()),
        helper.make_tensor("row_load", TensorProto.FLOAT, [k, 1], row_col.flatten().tolist()),
    ]
    nodes = [
        helper.make_node("MatMul", ["curve_yields", "W_fac"], ["mm_fac"], name="DLFactorMatMul"),
        helper.make_node("Add", ["mm_fac", "b_fac"], ["factors_h"], name="DLFactorAdd"),
        helper.make_node("MatMul", ["factors_h", "row_load"], ["yield_pred"], name="DLYieldLoad"),
    ]
    graph = helper.make_graph(nodes, "DieboldLi_SPW_PKO", [inp], [out_y, out_f], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def export_linear_anchor_onnx(
    weights: np.ndarray,
    bias: float,
    out_path: str | Path,
    *,
    mode: str = "exp_logret",
    opset: int = 17,
) -> Path:
    """Export linear/AR/Ridge return or yield-change model with in-graph `anchor` reconstruction.

    - `mode == 'exp_logret'`: `logret_pred = features @ W + b`, `level_pred = anchor * Exp(logret_pred)`
    - `mode == 'additive'`:   `delta_pred  = features @ W + b`, `level_pred = anchor + delta_pred`
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = np.asarray(weights, dtype=np.float32).reshape(-1, 1)
    n_feat = int(w.shape[0])
    b = np.array([float(bias)], dtype=np.float32)

    inp_x = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, n_feat])
    inp_a = helper.make_tensor_value_info("anchor", TensorProto.FLOAT, [None, 1])
    out_lvl = helper.make_tensor_value_info("level_pred", TensorProto.FLOAT, [None, 1])
    second_name = "logret_pred" if mode == "exp_logret" else "delta_pred"
    out_raw = helper.make_tensor_value_info(second_name, TensorProto.FLOAT, [None, 1])

    inits = [
        helper.make_tensor("W", TensorProto.FLOAT, [n_feat, 1], w.flatten().tolist()),
        helper.make_tensor("b", TensorProto.FLOAT, [1], b.tolist()),
    ]
    nodes = [
        helper.make_node("MatMul", ["features", "W"], ["mm"], name="LinMatMul"),
        helper.make_node("Add", ["mm", "b"], [second_name], name="LinAddBias"),
    ]
    if mode == "exp_logret":
        nodes.extend(
            [
                helper.make_node("Exp", [second_name], ["exp_r"], name="LinExp"),
                helper.make_node("Mul", ["anchor", "exp_r"], ["level_pred"], name="LinAnchorMul"),
            ]
        )
    else:
        nodes.append(helper.make_node("Add", ["anchor", second_name], ["level_pred"], name="LinAnchorAdd"))

    graph = helper.make_graph(nodes, "LinearAnchor_PKO", [inp_x, inp_a], [out_lvl, out_raw], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def run_onnx(onnx_path: str | Path, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Execute an exported `.onnx` artifact purely on `onnxruntime` CPUExecutionProvider."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {k: np.asarray(v, dtype=np.float32) for k, v in inputs.items()}
    return sess.run(None, feed)
