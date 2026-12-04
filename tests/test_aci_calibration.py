"""Unit tests for causal Adaptive Conformal Inference (ACI) and Volatility-Scaled ACI."""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation.calibration import calibrate_frame_aci, rolling_aci


def test_aci_converges_under_secular_volatility_shift() -> None:
    rng = np.random.default_rng(42)
    n = 1500
    # Secular volatility compression (mimicking BTC 2013 -> 2026: sigma drops 4x)
    sigma = np.linspace(0.06, 0.015, n)
    y = rng.normal(0.0, sigma)
    yhat = np.zeros(n)

    lo, hi, cov, a_path = rolling_aci(y, yhat, alpha=0.20, gamma=0.02, h=1, cal_window=180, min_cal=30)
    m = np.isfinite(lo)
    emp_cov = float(cov[m].mean())
    # Gibbs & Candes (2021) theorem guarantees empirical coverage tightly tracks 1 - alpha = 0.80
    assert abs(emp_cov - 0.80) < 0.02


def test_aci_strictly_causal_under_delayed_feedback() -> None:
    rng = np.random.default_rng(7)
    n = 300
    y = rng.normal(0.0, 0.03, size=n)
    yhat = np.zeros(n)
    var_pred = np.full(n, 0.03**2)
    df = pd.DataFrame({"y_true": y, "y_pred": yhat, "var_pred": var_pred})

    full_out, _ = calibrate_frame_aci(df, alpha=0.20, gamma=0.015, h=7, vol_scaled=True)
    cut = 200
    # Mutating future y_true from `cut - 6` onward MUST NOT change interval [lo, hi] at index `cut`
    df_perturbed = df.copy()
    df_perturbed.iloc[cut - 6 :, df_perturbed.columns.get_loc("y_true")] = 999.0
    pert_out, _ = calibrate_frame_aci(df_perturbed, alpha=0.20, gamma=0.015, h=7, vol_scaled=True)

    np.testing.assert_allclose(full_out["lo"].iloc[: cut + 1], pert_out["lo"].iloc[: cut + 1], equal_nan=True)
    np.testing.assert_allclose(full_out["hi"].iloc[: cut + 1], pert_out["hi"].iloc[: cut + 1], equal_nan=True)
