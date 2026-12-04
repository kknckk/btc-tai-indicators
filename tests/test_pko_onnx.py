"""End-to-end parity tests for PKO BP (`pko-fr`) ONNX export + in-graph `anchor` reconstruction
across all 5 core model families using `onnxruntime` CPUExecutionProvider."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.pko_onnx import (
    export_diebold_li_onnx,
    export_garch_vol_onnx,
    export_har_rv_onnx,
    export_linear_anchor_onnx,
    export_ordered_rate_onnx,
    export_pytorch_anchor_onnx,
    export_xgboost_anchor_onnx,
    run_onnx,
)
from experiments.baselines import GarchVol, HarRV, XGBForecaster
from experiments.sgh.bonds_panel import BOND_COLS, bonds_features, demo_bonds_panel
from experiments.sgh.tier1_bonds import DieboldLiForecaster, SvenssonForecaster
from experiments.sgh.tier1_nbp import OrderedForecaster
from models.dlinear import DLinear, DLinearConfig
from models.moderntcn import ModernTCN, ModernTCNConfig
from models.patchtst import PatchTST, PatchTSTConfig


def test_pytorch_models_anchor_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n, n_vars = 180, 4
    X = pd.DataFrame(rng.normal(size=(n, n_vars)), columns=[f"c{i}" for i in range(n_vars)])
    y = pd.Series(rng.normal(scale=0.02, size=n))
    anchors = np.array([[65000.0], [72000.0], [81000.0]], dtype=np.float32)

    specs = [
        ("dlinear", DLinear(DLinearConfig(window=32, kernel_size=9, max_epochs=3, patience=2, seed=42))),
        ("patchtst", PatchTST(PatchTSTConfig(window=32, patch_len=8, stride=8, d_model=16, nhead=2, num_layers=1, dim_feedforward=32, max_epochs=3, patience=2, seed=42))),
        ("moderntcn", ModernTCN(ModernTCNConfig(window=32, d_model=16, ffn_dim=32, kernel_size=9, num_blocks=1, max_epochs=3, patience=2, seed=42))),
    ]

    for name, model in specs:
        model.fit(X, y)
        win = model.cfg.window
        # Build 3 test windows from tail of X
        Xw = np.stack([X.iloc[n - win - 2 + k : n - 2 + k].to_numpy(dtype=np.float32) for k in range(3)], axis=0)
        py_preds = model.predict(X.iloc[n - win - 2 : n])[-3:]
        py_levels = anchors[:, 0] * np.exp(py_preds)

        onnx_path = export_pytorch_anchor_onnx(model, tmp_path / f"{name}.onnx")
        ort_level, ort_logret = run_onnx(onnx_path, {"x_window": Xw, "anchor": anchors})

        np.testing.assert_allclose(ort_logret[:, 0], py_preds, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(ort_level[:, 0], py_levels, rtol=1e-4, atol=2e-2)


def test_xgboost_anchor_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 220
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"feat_{i}" for i in range(5)])
    y = pd.Series(0.01 * X["feat_0"] - 0.005 * X["feat_1"] + rng.normal(scale=0.01, size=n))

    xf = XGBForecaster(
        {"n_estimators": 40, "max_depth": 3, "learning_rate": 0.05, "val_fraction": 0.2, "early_stopping_rounds": 10},
        seed=42,
    )
    xf.fit(X.iloc[:180], y.iloc[:180])

    X_test = X.iloc[180:190]
    anchors = np.linspace(50000.0, 55000.0, len(X_test), dtype=np.float32).reshape(-1, 1)
    py_logret = xf.predict(X_test)
    py_level = anchors[:, 0] * np.exp(py_logret)

    onnx_path = export_xgboost_anchor_onnx(xf, tmp_path / "xgb_anchor.onnx")
    ort_level, ort_logret = run_onnx(onnx_path, {"features": X_test.to_numpy(dtype=np.float32), "anchor": anchors})

    np.testing.assert_allclose(ort_logret[:, 0], py_logret, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ort_level[:, 0], py_level, rtol=1e-5, atol=2e-2)


def test_har_rv_and_garch_vol_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    idx = pd.date_range("2020-01-01", periods=600, freq="D")
    rets = pd.Series(rng.normal(scale=0.025, size=600), index=idx)
    X_dummy = pd.DataFrame({"x": np.zeros(600)}, index=idx)
    y_dummy = pd.Series(np.zeros(600), index=idx)

    har = HarRV(rets, h=7).fit(X_dummy.iloc[:500], y_dummy.iloc[:500])
    py_var = har.predict_vol(X_dummy.iloc[500:510])
    rv_feats = har.feat.iloc[500:510].to_numpy(dtype=np.float32)

    har_onnx = export_har_rv_onnx(har, tmp_path / "har_rv.onnx")
    (ort_var,) = run_onnx(har_onnx, {"rv_features": rv_feats})
    np.testing.assert_allclose(ort_var[:, 0], py_var, rtol=1e-5, atol=1e-7)

    state: dict = {}
    gv = GarchVol(rets, h=7, state=state, o=1, dist="t").fit(X_dummy.iloc[:500], y_dummy.iloc[:500])
    py_gvar = gv.predict_vol(X_dummy.iloc[500:505])
    # With full 500-day history window, causal GJR-GARCH filter matches `arch` analytic forecast closely
    win = 500
    rw = np.stack([rets.iloc[500 + k - win : 500 + k + 1].to_numpy(dtype=np.float32) for k in range(5)], axis=0)
    garch_onnx = export_garch_vol_onnx(gv, tmp_path / "gjr_garch.onnx", window=win + 1)
    (ort_gvar,) = run_onnx(garch_onnx, {"returns_window": rw})
    np.testing.assert_allclose(ort_gvar[:, 0], py_gvar, rtol=2e-2, atol=1e-5)


def test_ordered_nbp_rate_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n = 160
    idx = pd.date_range("2010-01-31", periods=n, freq="ME")
    rate_now = pd.Series(np.clip(4.0 + np.cumsum(rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5], size=n, p=[0.08, 0.17, 0.50, 0.17, 0.08])), 0.1, 8.0), index=idx)
    cpi = pd.Series(2.5 + rng.normal(scale=1.2, size=n), index=idx)
    pmi = pd.Series(50.0 + rng.normal(scale=3.0, size=n), index=idx)
    X = pd.DataFrame({"rate_now": rate_now, "rate_l1": rate_now.shift(1).bfill(), "cpi": cpi, "pmi": pmi}, index=idx)
    steps = rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5], size=n, p=[0.10, 0.18, 0.44, 0.18, 0.10])
    y = rate_now + pd.Series(steps, index=idx)

    for link in ("logit", "probit"):
        of = OrderedForecaster(link=link, val_frac=0.2).fit(X.iloc[:130], y.iloc[:130])
        assert of._result is not None
        X_te = X.iloc[130:145]
        py_rate = of.predict(X_te)

        onnx_path = export_ordered_rate_onnx(of, tmp_path / f"nbp_ordered_{link}.onnx")
        ort_rate, ort_probs = run_onnx(
            onnx_path,
            {
                "exog": X_te[of._cols].to_numpy(dtype=np.float32),
                "anchor_rate": X_te["rate_now"].to_numpy(dtype=np.float32).reshape(-1, 1),
            },
        )
        np.testing.assert_allclose(ort_probs.sum(axis=1), np.ones(len(X_te)), atol=1e-5)
        np.testing.assert_allclose(ort_rate[:, 0], py_rate, rtol=1e-4, atol=1e-5)


def test_diebold_li_and_svensson_onnx_parity(tmp_path: Path) -> None:
    panel = demo_bonds_panel(360)
    X = bonds_features(panel).dropna()
    y = panel["bond_pl_10y"].shift(-7).reindex(X.index)
    m = y.notna()
    X_fit, y_fit = X.loc[m].iloc[:250], y.loc[m].iloc[:250]
    X_te = X.loc[m].iloc[250:275]

    for tag, mod in (
        ("diebold_li", DieboldLiForecaster(horizon=7, target_col="bond_pl_10y")),
        ("svensson", SvenssonForecaster(horizon=7, target_col="bond_pl_10y")),
    ):
        mod.fit(X_fit, y_fit)
        py_pred = mod.predict(X_te)
        onnx_path = export_diebold_li_onnx(mod, tmp_path / f"{tag}.onnx")
        ort_y, ort_fac = run_onnx(onnx_path, {"curve_yields": X_te[list(BOND_COLS)].to_numpy(dtype=np.float32)})
        assert ort_fac.shape[0] == len(X_te)
        np.testing.assert_allclose(ort_y[:, 0], py_pred, rtol=1e-5, atol=2e-5)


def test_linear_anchor_onnx_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(29)
    X = rng.normal(size=(20, 5)).astype(np.float32)
    w = np.array([0.01, -0.02, 0.005, 0.0, 0.015], dtype=np.float32)
    b = -0.001
    anc = np.linspace(2000.0, 2500.0, 20, dtype=np.float32).reshape(-1, 1)
    onnx_path = export_linear_anchor_onnx(w, b, tmp_path / "lin_anc.onnx", mode="exp_logret")
    ort_lvl, ort_lr = run_onnx(onnx_path, {"features": X, "anchor": anc})
    py_lr = X @ w + b
    py_lvl = anc[:, 0] * np.exp(py_lr)
    np.testing.assert_allclose(ort_lr[:, 0], py_lr, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ort_lvl[:, 0], py_lvl, rtol=1e-5, atol=1e-3)
