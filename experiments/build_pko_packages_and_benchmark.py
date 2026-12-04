"""Build self-contained PKO BP (`pko-fr`) ONNX deployment packages (`pko_packages/<model_id>/`)
and execute end-to-end parity & hardware latency benchmarks (`CPU` / `MPS` / `onnxruntime`).

Generates 10 flagship production packages covering every winning model family in the project:
1. `nbp_ordered_probit_1m`    — NBP reference rate (h=1m, ordered probit, #1 RPS +20.6% vs RW)
2. `nbp_ordered_logit_3m`     — NBP reference rate (h=3m, ordered logit, sole survivor in MCS)
3. `spw_10y_diebold_li_1m`    — Polish SPW 10Y yield (h=1m, Diebold-Li, +3.28% vs RW, beats RW in MCS)
4. `spw_10y_nelson_siegel_3m` — Polish SPW 10Y yield (h=3m, Nelson-Siegel, +5.21% vs RW, beats RW in MCS)
5. `btc_har_rv_vol_7d`        — BTC 7d realized variance (Corsi 2009 HAR-RV, -30.5 pp MaxDD, DSR=0.98)
6. `btc_gjr_garch_vol_1d`     — BTC 1d GJR-GARCH variance (#1 QLIKE & Vol-Scaled ACI LR_cc p=0.620)
7. `btc_dlinear_anchor_7d`    — BTC 7d DLinear + in-graph `anchor * Exp(r_hat)` (beats PatchTST/ModernTCN)
8. `btc_patchtst_anchor_7d`   — BTC 7d PatchTST + static slice ONNX + in-graph `anchor * Exp(r_hat)`
9. `btc_xgboost_tai_anchor_7d`— BTC 7d XGBoost (TAI + on-chain) + in-graph `anchor * Exp(r_hat)`
10. `gold_ar_garch_anchor_30d`— Gold 30d AR-GARCH mean equation + in-graph `anchor * Exp(r_hat)` (+3.28% vs RW)

Each package contains:
- `model_config.yaml`          (`pko-fr` metadata, `anchor_feature`, ONNX tensor schema)
- `src/model.py`               (`Model` class executing purely on `onnxruntime`, zero training deps)
- `artifacts/model.onnx`       (checked ONNX opset 15-17 graph)
- `artifacts/parity_manifest.json` (verified row-by-row parity + latency metrics)

Outputs:
- `pko_packages/<model_id>/*`
- `pko_packages/README.md`
- `results/onnx_pko_benchmark.json`
- `results/onnx_pko_benchmark.md`
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import yaml
from sklearn.linear_model import Ridge

from evaluation.pko_onnx import (
    export_diebold_li_onnx,
    export_garch_vol_onnx,
    export_har_rv_onnx,
    export_linear_anchor_onnx,
    export_ordered_rate_onnx,
    export_pytorch_anchor_onnx,
    export_xgboost_anchor_onnx,
)
from experiments.baselines import GarchVol, HarRV, XGBForecaster
from experiments.config import ROOT
from experiments.data import build_features, forward_log_return, load_panel
from experiments.sgh.bonds_panel import BOND_COLS, bonds_features, build_bonds_daily_panel
from experiments.sgh.gold_panel import PRICE_COL as GOLD_COL, build_gold_daily_panel, gold_features
from experiments.sgh.nbp_panel import build_nbp_monthly_panel, nbp_features
from experiments.sgh.tier1_bonds import DieboldLiForecaster, NelsonSiegelForecaster
from experiments.sgh.tier1_nbp import OrderedForecaster
from models.dlinear import DLinear, DLinearConfig
from models.patchtst import PatchTST, PatchTSTConfig

PKO_DIR = ROOT / "pko_packages"
RESULTS_DIR = ROOT / "results"


MODEL_PY_TEMPLATE = '''"""Self-contained PKO BP (`pko-fr`) production inference wrapper for `{model_id}`.

Runtime contract:
- Zero training-library imports (`torch`, `xgboost`, `statsmodels`, `arch` are NOT imported).
- Executes purely via `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`.
- Level reconstruction (`anchor * exp(r_hat)` or `anchor + E[Delta i]`) is fused inside `artifacts/model.onnx`.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml


class Model:
    """Standardized `pko-fr` model entrypoint (`predict`, `to_onnx`, `explain`)."""

    def __init__(self, package_dir: str | Path | None = None) -> None:
        self.package_dir = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parents[1]
        self.config_path = self.package_dir / "model_config.yaml"
        self.onnx_path = self.package_dir / "artifacts" / "model.onnx"
        self.config: dict[str, Any] = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        feed = {{k: np.asarray(v, dtype=np.float32) for k, v in inputs.items()}}
        raw_outs = self.session.run(None, feed)
        out_names = [o.name for o in self.session.get_outputs()]
        return dict(zip(out_names, raw_outs))

    def to_onnx(self, out_path: str | Path) -> Path:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.onnx_path, dst)
        return dst

    def explain(self) -> dict[str, Any]:
        return {{
            "model_id": self.config["model_id"],
            "family": self.config["family"],
            "asset": self.config["asset"],
            "horizon": self.config["horizon"],
            "anchor_feature": self.config.get("anchor_feature"),
            "feature_columns": self.config.get("feature_columns", []),
            "onnx_inputs": self.config["onnx_inputs"],
            "onnx_outputs": self.config["onnx_outputs"],
        }}
'''


def _bench_us(fn: Callable[[], Any], warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    times = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        times[i] = (time.perf_counter_ns() - t0) / 1e3
    return float(np.median(times))


def _tile_batch(feed_b1: dict[str, np.ndarray], batch: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, arr in feed_b1.items():
        reps = [batch] + [1] * (arr.ndim - 1)
        out[k] = np.tile(arr[:1], reps).astype(np.float32)
    return out


def _write_package(
    model_id: str,
    meta: dict[str, Any],
    export_fn: Callable[[Path], Path],
    py_pred: np.ndarray,
    ort_feed_test: dict[str, np.ndarray],
    primary_out_idx: int,
    py_b1_fn: Callable[[], Any],
    fit_ms_cpu: float,
    fit_ms_mps: float | None = None,
    rtol: float = 1e-4,
    atol: float = 2e-2,
) -> dict[str, Any]:
    pkg = PKO_DIR / model_id
    (pkg / "src").mkdir(parents=True, exist_ok=True)
    (pkg / "artifacts").mkdir(parents=True, exist_ok=True)

    onnx_path = export_fn(pkg / "artifacts" / "model.onnx")
    size_kb = round(onnx_path.stat().st_size / 1024.0, 2)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    in_schema = [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()]
    out_schema = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()]

    cfg = {
        "model_id": model_id,
        **meta,
        "runtime_provider": "CPUExecutionProvider",
        "onnx_inputs": in_schema,
        "onnx_outputs": out_schema,
    }
    (pkg / "model_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (pkg / "src" / "model.py").write_text(MODEL_PY_TEMPLATE.format(model_id=model_id), encoding="utf-8")

    # Dynamically load generated `src/model.py` to prove standalone execution!
    spec = importlib.util.spec_from_file_location(f"pko_pkg_{model_id}", pkg / "src" / "model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pkg_model = mod.Model(pkg)
    out_dict = pkg_model.predict(ort_feed_test)
    primary_name = out_schema[primary_out_idx]["name"]
    ort_pred = np.asarray(out_dict[primary_name]).reshape(-1)
    py_flat = np.asarray(py_pred, dtype=np.float64).reshape(-1)

    np.testing.assert_allclose(ort_pred, py_flat, rtol=rtol, atol=atol)
    abs_diff = np.abs(ort_pred - py_flat)
    rel_diff = abs_diff / np.maximum(np.abs(py_flat), 1e-8)

    feed_b1 = {k: np.asarray(v[:1], dtype=np.float32) for k, v in ort_feed_test.items()}
    feed_b256 = _tile_batch(feed_b1, 256)

    py_us_b1 = _bench_us(py_b1_fn, warmup=15, iters=120)
    ort_us_b1 = _bench_us(lambda: sess.run(None, feed_b1), warmup=30, iters=300)
    ort_us_b256 = _bench_us(lambda: sess.run(None, feed_b256), warmup=20, iters=150)

    manifest = {
        "model_id": model_id,
        "family": meta["family"],
        "asset": meta["asset"],
        "horizon": meta["horizon"],
        "anchor_feature": meta.get("anchor_feature"),
        "n_parity_rows": int(len(py_flat)),
        "max_abs_diff": float(np.max(abs_diff)),
        "max_rel_diff": float(np.max(rel_diff)),
        "onnx_size_kb": size_kb,
        "fit_ms_cpu": round(fit_ms_cpu, 2),
        "fit_ms_mps": round(fit_ms_mps, 2) if fit_ms_mps is not None else None,
        "py_infer_us_b1": round(py_us_b1, 2),
        "ort_infer_us_b1": round(ort_us_b1, 2),
        "ort_infer_us_b256": round(ort_us_b256, 2),
        "speedup_b1_x": round(py_us_b1 / max(ort_us_b1, 1e-6), 2),
        "status": "PASSED",
    }
    (pkg / "artifacts" / "parity_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _fit_dlinear_mps_ms(X_tr: pd.DataFrame, y_tr: pd.Series, cfg: DLinearConfig) -> float | None:
    if not torch.backends.mps.is_available():
        return None
    prev = os.environ.pop("NO_MPS", None)
    try:
        t0 = time.perf_counter()
        m = DLinear(cfg)
        m.fit(X_tr, y_tr)
        torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1e3
    finally:
        if prev is not None:
            os.environ["NO_MPS"] = prev


def _fit_patchtst_mps_ms(X_tr: pd.DataFrame, y_tr: pd.Series, cfg: PatchTSTConfig) -> float | None:
    if not torch.backends.mps.is_available():
        return None
    prev = os.environ.pop("NO_MPS", None)
    try:
        t0 = time.perf_counter()
        m = PatchTST(cfg)
        m.fit(X_tr, y_tr)
        torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1e3
    finally:
        if prev is not None:
            os.environ["NO_MPS"] = prev


def main() -> None:
    if PKO_DIR.exists():
        shutil.rmtree(PKO_DIR)
    PKO_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1 & 2. NBP Reference Rate: Ordered Probit (1m) & Ordered Logit (3m)
    # ------------------------------------------------------------------
    nbp_panel = build_nbp_monthly_panel(use_cache_only=True)
    X_nbp = nbp_features(nbp_panel).dropna()
    for link, h, mid in (("probit", 1, "nbp_ordered_probit_1m"), ("logit", 3, "nbp_ordered_logit_3m")):
        y_nbp = nbp_panel["nbp_rate"].shift(-h).reindex(X_nbp.index)
        m = y_nbp.notna()
        Xf, yf = X_nbp.loc[m], y_nbp.loc[m]
        X_tr, y_tr = Xf.iloc[:-24], yf.iloc[:-24]
        X_te = Xf.iloc[-24:]

        t0 = time.perf_counter()
        of = OrderedForecaster(link=link, val_frac=0.2).fit(X_tr, y_tr)
        fit_ms = (time.perf_counter() - t0) * 1e3
        py_pred = of.predict(X_te)
        feed = {
            "exog": X_te[of._cols].to_numpy(dtype=np.float32),
            "anchor_rate": X_te["rate_now"].to_numpy(dtype=np.float32).reshape(-1, 1),
        }
        rows.append(
            _write_package(
                mid,
                {
                    "family": f"OrderedForecaster ({link})",
                    "asset": "NBP Reference Rate",
                    "horizon": f"{h}m",
                    "target_kind": "level_anchored_discrete",
                    "anchor_feature": "rate_now",
                    "feature_columns": list(of._cols),
                    "calibration": "5-class discrete probability distribution (exact RPS)",
                },
                lambda p, of=of: export_ordered_rate_onnx(of, p),
                py_pred,
                feed,
                0,
                lambda of=of, X1=X_te.iloc[:1]: of.predict(X1),
                fit_ms_cpu=fit_ms,
                rtol=1e-4,
                atol=1e-4,
            )
        )

    # ------------------------------------------------------------------
    # 3 & 4. Polish SPW 10Y Sovereign Curve: Diebold-Li (1m) & Nelson-Siegel (3m)
    # ------------------------------------------------------------------
    spw_m = build_bonds_daily_panel(use_cache_only=True).resample("ME").last().dropna(subset=list(BOND_COLS))
    X_spw = bonds_features(spw_m).dropna()
    for tag, cls, h in (
        ("spw_10y_diebold_li_1m", DieboldLiForecaster, 1),
        ("spw_10y_nelson_siegel_3m", NelsonSiegelForecaster, 3),
    ):
        y_spw = spw_m["bond_pl_10y"].shift(-h).reindex(X_spw.index)
        m = y_spw.notna()
        Xf, yf = X_spw.loc[m], y_spw.loc[m]
        X_tr, y_tr = Xf.iloc[:-36], yf.iloc[:-36]
        X_te = Xf.iloc[-36:]

        t0 = time.perf_counter()
        bf = cls(horizon=h, target_col="bond_pl_10y").fit(X_tr, y_tr)
        fit_ms = (time.perf_counter() - t0) * 1e3
        py_pred = bf.predict(X_te)
        feed = {"curve_yields": X_te[list(BOND_COLS)].to_numpy(dtype=np.float32)}
        rows.append(
            _write_package(
                tag,
                {
                    "family": cls.__name__,
                    "asset": "Polish SPW 10Y Yield",
                    "horizon": f"{h}m",
                    "target_kind": "curve_factor_level",
                    "anchor_feature": "bond_pl_10y",
                    "feature_columns": list(BOND_COLS),
                    "calibration": "Split-conformal / ACI on yield changes",
                },
                lambda p, bf=bf: export_diebold_li_onnx(bf, p),
                py_pred,
                feed,
                0,
                lambda bf=bf, X1=X_te.iloc[:1]: bf.predict(X1),
                fit_ms_cpu=fit_ms,
                rtol=1e-5,
                atol=5e-5,
            )
        )

    # ------------------------------------------------------------------
    # 5 & 6. BTC Volatility Risk Models: HAR-RV (7d) & GJR-GARCH (1d)
    # ------------------------------------------------------------------
    btc_panel = load_panel(start="2014-01-01")
    btc_feats = build_features(btc_panel)
    rets_btc = btc_panel["logret_1"].dropna()
    X_btc_dummy = pd.DataFrame({"x": np.zeros(len(rets_btc))}, index=rets_btc.index)
    y_btc_dummy = pd.Series(np.zeros(len(rets_btc)), index=rets_btc.index)

    t0 = time.perf_counter()
    har = HarRV(rets_btc, h=7).fit(X_btc_dummy.iloc[:-90], y_btc_dummy.iloc[:-90])
    har_fit_ms = (time.perf_counter() - t0) * 1e3
    X_har_te = X_btc_dummy.iloc[-90:-30]
    py_har = har.predict_vol(X_har_te)
    feed_har = {"rv_features": har.feat.loc[X_har_te.index].to_numpy(dtype=np.float32)}
    rows.append(
        _write_package(
            "btc_har_rv_vol_7d",
            {
                "family": "HarRV (Corsi 2009)",
                "asset": "BTC/USD Realized Variance",
                "horizon": "7d",
                "target_kind": "variance",
                "anchor_feature": None,
                "feature_columns": ["rv_d", "rv_w", "rv_m"],
                "calibration": "Vol-targeting allocation (sigma* / sqrt(var_pred))",
            },
            lambda p: export_har_rv_onnx(har, p),
            py_har,
            feed_har,
            0,
            lambda: har.predict_vol(X_har_te.iloc[:1]),
            fit_ms_cpu=har_fit_ms,
            rtol=1e-5,
            atol=1e-6,
        )
    )

    g_state: dict[str, Any] = {}
    # Fit GJR-GARCH on recent 1500-day window and filter full 1500-day history in ONNX
    rets_sub = rets_btc.iloc[-1560:]
    X_g_sub = pd.DataFrame({"x": np.zeros(len(rets_sub))}, index=rets_sub.index)
    y_g_sub = pd.Series(np.zeros(len(rets_sub)), index=rets_sub.index)
    t0 = time.perf_counter()
    gv = GarchVol(rets_sub, h=1, state=g_state, o=1, dist="t").fit(X_g_sub.iloc[:1500], y_g_sub.iloc[:1500])
    gv_fit_ms = (time.perf_counter() - t0) * 1e3
    X_gv_te = X_g_sub.iloc[1500:1520]
    py_gv = gv.predict_vol(X_gv_te)
    win_g = 1500
    rw_mat = np.stack(
        [rets_sub.iloc[1500 + k - win_g : 1500 + k + 1].to_numpy(dtype=np.float32) for k in range(len(X_gv_te))],
        axis=0,
    )
    rows.append(
        _write_package(
            "btc_gjr_garch_vol_1d",
            {
                "family": "GJR-GARCH(1,1,1)-t",
                "asset": "BTC/USD Conditional Variance",
                "horizon": "1d",
                "target_kind": "variance",
                "anchor_feature": None,
                "feature_columns": [f"logret_lag_{j}" for j in range(win_g, -1, -1)],
                "calibration": "Volatility-Scaled ACI (Gibbs & Candes 2021, gamma=0.03)",
            },
            lambda p: export_garch_vol_onnx(gv, p, window=win_g + 1),
            py_gv,
            {"returns_window": rw_mat},
            0,
            lambda: gv.predict_vol(X_gv_te.iloc[:1]),
            fit_ms_cpu=gv_fit_ms,
            rtol=2e-2,
            atol=1e-5,
        )
    )

    # ------------------------------------------------------------------
    # 7, 8 & 9. BTC Level-Anchored Models: DLinear, PatchTST (CPU vs MPS), XGBoost
    # ------------------------------------------------------------------
    core_cols = [
        c
        for c in ("ret_cum_1", "ret_cum_7", "ret_cum_30", "rv_7", "rv_30", "MVRV", "NUPL", "SOPR", "NVTAdj90")
        if c in btc_feats.columns
    ]
    y_btc7 = forward_log_return(btc_panel["log_price"], 7)
    valid = btc_feats[core_cols].notna().all(axis=1) & y_btc7.notna() & btc_panel["PriceUSD"].notna()
    X_b = btc_feats.loc[valid, core_cols].iloc[-1600:]
    y_b = y_btc7.loc[valid].iloc[-1600:]
    P_b = btc_panel.loc[X_b.index, "PriceUSD"].to_numpy(dtype=np.float32)

    X_b_tr, y_b_tr = X_b.iloc[:1400], y_b.iloc[:1400]
    dl_cfg = DLinearConfig(window=64, kernel_size=25, max_epochs=25, patience=5, seed=42)
    mps_dl_ms = _fit_dlinear_mps_ms(X_b_tr, y_b_tr, dl_cfg)
    os.environ["NO_MPS"] = "1"
    t0 = time.perf_counter()
    dl_mod = DLinear(dl_cfg).fit(X_b_tr, y_b_tr)
    cpu_dl_ms = (time.perf_counter() - t0) * 1e3

    win = dl_cfg.window
    n_te = 25
    Xw_dl = np.stack(
        [X_b.iloc[1400 - win + 1 + k : 1400 + 1 + k].to_numpy(dtype=np.float32) for k in range(n_te)],
        axis=0,
    )
    anc_dl = P_b[1400 : 1400 + n_te].reshape(-1, 1)
    py_dl_lr = dl_mod.predict(X_b.iloc[1400 - win + 1 : 1400 + n_te])[-n_te:]
    py_dl_lvl = anc_dl[:, 0] * np.exp(py_dl_lr)

    rows.append(
        _write_package(
            "btc_dlinear_anchor_7d",
            {
                "family": "DLinear (Zeng et al. AAAI 2023)",
                "asset": "BTC/USD Price",
                "horizon": "7d",
                "target_kind": "level_via_log_return_anchor",
                "anchor_feature": "PriceUSD",
                "feature_columns": core_cols,
                "calibration": "Vol-Scaled ACI (GJR-GARCH scale, gamma/7)",
            },
            lambda p: export_pytorch_anchor_onnx(dl_mod, p),
            py_dl_lvl,
            {"x_window": Xw_dl, "anchor": anc_dl},
            0,
            lambda: dl_mod.predict(X_b.iloc[1400 - win + 1 : 1401]),
            fit_ms_cpu=cpu_dl_ms,
            fit_ms_mps=mps_dl_ms,
            rtol=1e-4,
            atol=5e-2,
        )
    )

    pt_cfg = PatchTSTConfig(
        window=64, patch_len=16, stride=8, d_model=32, nhead=4, num_layers=2, dim_feedforward=64, max_epochs=20, patience=5, seed=42
    )
    mps_pt_ms = _fit_patchtst_mps_ms(X_b_tr, y_b_tr, pt_cfg)
    os.environ["NO_MPS"] = "1"
    t0 = time.perf_counter()
    pt_mod = PatchTST(pt_cfg).fit(X_b_tr, y_b_tr)
    cpu_pt_ms = (time.perf_counter() - t0) * 1e3
    py_pt_lr = pt_mod.predict(X_b.iloc[1400 - win + 1 : 1400 + n_te])[-n_te:]
    py_pt_lvl = anc_dl[:, 0] * np.exp(py_pt_lr)

    rows.append(
        _write_package(
            "btc_patchtst_anchor_7d",
            {
                "family": "PatchTST (Nie et al. ICLR 2023)",
                "asset": "BTC/USD Price",
                "horizon": "7d",
                "target_kind": "level_via_log_return_anchor",
                "anchor_feature": "PriceUSD",
                "feature_columns": core_cols,
                "calibration": "Vol-Scaled ACI (GJR-GARCH scale, gamma/7)",
            },
            lambda p: export_pytorch_anchor_onnx(pt_mod, p),
            py_pt_lvl,
            {"x_window": Xw_dl, "anchor": anc_dl},
            0,
            lambda: pt_mod.predict(X_b.iloc[1400 - win + 1 : 1401]),
            fit_ms_cpu=cpu_pt_ms,
            fit_ms_mps=mps_pt_ms,
            rtol=1e-4,
            atol=8e-2,
        )
    )

    t0 = time.perf_counter()
    xgb_mod = XGBForecaster(
        {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.04, "val_fraction": 0.2, "early_stopping_rounds": 20},
        seed=42,
    ).fit(X_b_tr, y_b_tr)
    xgb_fit_ms = (time.perf_counter() - t0) * 1e3
    X_xgb_te = X_b.iloc[1400 : 1400 + n_te]
    py_xgb_lr = xgb_mod.predict(X_xgb_te)
    py_xgb_lvl = anc_dl[:, 0] * np.exp(py_xgb_lr)

    rows.append(
        _write_package(
            "btc_xgboost_tai_anchor_7d",
            {
                "family": "XGBoost + Anchor Exp Fusion",
                "asset": "BTC/USD Price",
                "horizon": "7d",
                "target_kind": "level_via_log_return_anchor",
                "anchor_feature": "PriceUSD",
                "feature_columns": list(xgb_mod.cols),
                "calibration": "Vol-Scaled ACI (GJR-GARCH scale, gamma/7)",
            },
            lambda p: export_xgboost_anchor_onnx(xgb_mod, p),
            py_xgb_lvl,
            {"features": X_xgb_te.to_numpy(dtype=np.float32), "anchor": anc_dl},
            0,
            lambda: xgb_mod.predict(X_xgb_te.iloc[:1]),
            fit_ms_cpu=xgb_fit_ms,
            rtol=1e-5,
            atol=5e-2,
        )
    )

    # ------------------------------------------------------------------
    # 10. Gold 30d Mean-Return Linear/AR Anchor Model (+3.28% R2_OOS winner)
    # ------------------------------------------------------------------
    gold_panel = build_gold_daily_panel(use_cache_only=True)
    X_gold_all = gold_features(gold_panel)
    ret_cols = [c for c in X_gold_all.columns if c != GOLD_COL]
    y_gold30 = np.log(gold_panel[GOLD_COL].shift(-30) / gold_panel[GOLD_COL])
    mg = X_gold_all[ret_cols].notna().all(axis=1) & y_gold30.notna() & gold_panel[GOLD_COL].notna()
    Xg = X_gold_all.loc[mg, ret_cols]
    yg = y_gold30.loc[mg]
    Pg = gold_panel.loc[Xg.index, GOLD_COL].to_numpy(dtype=np.float32)

    Xg_tr, yg_tr = Xg.iloc[:-60], yg.iloc[:-60]
    Xg_te = Xg.iloc[-60:-20]
    anc_g = Pg[-60:-20].reshape(-1, 1)

    t0 = time.perf_counter()
    g_ridge = Ridge(alpha=10.0).fit(Xg_tr.to_numpy(dtype=np.float64), yg_tr.to_numpy(dtype=np.float64))
    g_fit_ms = (time.perf_counter() - t0) * 1e3
    py_g_lr = g_ridge.predict(Xg_te.to_numpy(dtype=np.float64))
    py_g_lvl = anc_g[:, 0] * np.exp(py_g_lr)

    rows.append(
        _write_package(
            "gold_ar_garch_anchor_30d",
            {
                "family": "AR-Return Ridge + Anchor Exp",
                "asset": "Gold Spot (USD/oz)",
                "horizon": "30d",
                "target_kind": "level_via_log_return_anchor",
                "anchor_feature": GOLD_COL,
                "feature_columns": ret_cols,
                "calibration": "Vol-Scaled ACI (GARCH(1,1) scale, gamma/30)",
            },
            lambda p: export_linear_anchor_onnx(g_ridge.coef_, float(g_ridge.intercept_), p, mode="exp_logret"),
            py_g_lvl,
            {"features": Xg_te.to_numpy(dtype=np.float32), "anchor": anc_g},
            0,
            lambda: g_ridge.predict(Xg_te.iloc[:1].to_numpy(dtype=np.float64)),
            fit_ms_cpu=g_fit_ms,
            rtol=1e-5,
            atol=1e-2,
        )
    )

    hw_info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
    }
    payload = {"hardware": hw_info, "n_packages": len(rows), "packages": rows}
    (RESULTS_DIR / "onnx_pko_benchmark.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# PKO BP (`pko-fr`) ONNX Deployment Packages & Hardware Benchmark",
        "",
        f"- **Środowisko:** `{hw_info['platform']}` (`{hw_info['processor']}`), Python `{hw_info['python']}`, PyTorch `{hw_info['torch']}`, `onnxruntime` `{hw_info['onnxruntime']}`, Apple `MPS`: `{hw_info['mps_available']}`",
        f"- **Wygenerowane pakiety (`pko_packages/`):** `{len(rows)}` kompletnych katalogów produkcyjnych (`model_config.yaml` + `src/model.py` + `artifacts/model.onnx` + `artifacts/parity_manifest.json`)",
        "",
        "| Pakiet (`pko_packages/<id>`) | Aktywo / Horyzont | Kotwica (`anchor`) | Rozmiar `.onnx` | Trening CPU (ms) | Trening MPS (ms) | Python `b=1` (µs) | ORT `b=1` (µs) | ORT `b=256` (µs) | Przyspieszenie `b=1` | Max błąd wzgl. (`parity`) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        mps_str = f"{r['fit_ms_mps']:.1f}" if r["fit_ms_mps"] is not None else "—"
        anc_str = f"`{r['anchor_feature']}`" if r["anchor_feature"] else "—"
        md_lines.append(
            f"| `{r['model_id']}` | {r['asset']} (`{r['horizon']}`) | {anc_str} | "
            f"{r['onnx_size_kb']:.1f} KB | {r['fit_ms_cpu']:.1f} | {mps_str} | "
            f"{r['py_infer_us_b1']:.1f} | **{r['ort_infer_us_b1']:.1f}** | {r['ort_infer_us_b256']:.1f} | "
            f"**{r['speedup_b1_x']:.1f}×** | `{r['max_rel_diff']:.2e}` ({r['status']}) |"
        )

    readme_lines = md_lines + [
        "",
        "## Szybkie uruchomienie dowolnego pakietu (bez `torch` / `xgboost` / `statsmodels` / `arch`)",
        "",
        "```python",
        "from pko_packages.spw_10y_diebold_li_1m.src.model import Model",
        "import numpy as np",
        "",
        "m = Model()",
        "out = m.predict({'curve_yields': np.array([[5.05, 5.92, 6.32, 6.40]], dtype=np.float32)})",
        "print(out['yield_pred'])",
        "```",
    ]
    (PKO_DIR / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    (RESULTS_DIR / "onnx_pko_benchmark.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
