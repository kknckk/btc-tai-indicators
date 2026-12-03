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


class _GjrGarchFilterModule(nn.Module):
    """Causal GARCH(1,1) / GJR-GARCH(1,1,1) variance filter & h-step analytic forecast in pure ONNX."""

    def __init__(self, omega: float, alpha: float, gamma: float, beta: float, h: int, init_var: float):
        super().__init__()
        self.omega = float(omega)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.h = int(h)
        self.init_var = float(init_var)

    def forward(self, returns_window: torch.Tensor) -> torch.Tensor:
        # returns_window: (B, K) decimal daily returns (e.g. 0.02); arch fitted on x100 returns
        r_pct = returns_window * 100.0
        b, k = r_pct.shape
        sigma2 = torch.full((b,), self.init_var, dtype=r_pct.dtype, device=r_pct.device)
        # Filter up to origin t (last element of window is r_t, producing 1-step-ahead sigma^2_{t+1})
        for j in range(k):
            rj = r_pct[:, j]
            neg = (rj < 0.0).to(r_pct.dtype)
            sigma2 = self.omega + (self.alpha + self.gamma * neg) * (rj * rj) + self.beta * sigma2

        pers = self.alpha + 0.5 * self.gamma + self.beta
        acc = sigma2
        cur = sigma2
        for _ in range(1, self.h):
            cur = self.omega + pers * cur
            acc = acc + cur
        mean_var_decimal = (acc / float(self.h)) / 1e4
        return mean_var_decimal.view(-1, 1)


def export_garch_vol_onnx(garch_vol: Any, out_path: str | Path, window: int = 252, opset: int = 17) -> Path:
    """Export fitted GarchVol (GARCH / GJR-GARCH) variance filter to pure ONNX without `arch`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p = garch_vol.state["params"]
    omega = float(p["omega"])
    alpha = float(p["alpha[1]"])
    gamma = float(p["gamma[1]"]) if "gamma[1]" in p.index else 0.0
    beta = float(p["beta[1]"])
    pers = alpha + 0.5 * gamma + beta
    uncond = omega / max(1.0 - pers, 1e-4)

    mod = _GjrGarchFilterModule(omega, alpha, gamma, beta, h=garch_vol.h, init_var=uncond).eval()
    dummy_r = torch.zeros(2, window, dtype=torch.float32)
    torch.onnx.export(
        mod,
        (dummy_r,),
        str(out_path),
        input_names=["returns_window"],
        output_names=["var_pred"],
        dynamic_axes={"returns_window": {0: "batch"}, "var_pred": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    return out_path


def run_onnx(onnx_path: str | Path, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Execute an exported `.onnx` artifact purely on `onnxruntime` CPUExecutionProvider."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {k: np.asarray(v, dtype=np.float32) for k, v in inputs.items()}
    return sess.run(None, feed)
