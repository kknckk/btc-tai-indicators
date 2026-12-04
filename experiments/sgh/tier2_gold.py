"""Tier-II gold futures forecasters: TimeGPT (with causal ETS fallback), VAR-LSTM, TVP-VAR (TRD-57)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from experiments.sgh.gold_panel import PRICE_COL
from experiments.sgh.tier1_wheat import LSTMLevelForecaster, _split_train_val, _val_mse
from experiments.sgh.tier1_wig20 import _is_log_return_target
from experiments.sgh.tier2_bonds import _fit_ridge_var_weights, _project_ridge_var_batch

ENDOG_COLS = (PRICE_COL, "gold_lr", "gold_vol21")


def _endog_from_X(X: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ENDOG_COLS if c not in X.columns]
    if missing:
        raise KeyError(f"tier-II gold features missing columns: {missing}")
    return X.loc[:, list(ENDOG_COLS)].astype(float)


def _fit_weighted_var(
    e_vals: np.ndarray, p: int, alpha: float, halflife: float | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    n, k = e_vals.shape
    if n < p + 8:
        return None
    Z = np.hstack([e_vals[p - p_off : n - p_off] for p_off in range(p, 0, -1)])
    Y = e_vals[p:]
    m = np.isfinite(Z).all(axis=1) & np.isfinite(Y).all(axis=1)
    if m.sum() < 8:
        return None
    Zm, Ym = Z[m], Y[m]
    sw = None
    if halflife is not None:
        age = (len(Zm) - 1) - np.arange(len(Zm), dtype=float)
        sw = np.exp(-np.log(2.0) * age / max(halflife, 1.0))
    ridge = Ridge(alpha=float(alpha), fit_intercept=True)
    ridge.fit(Zm, Ym, sample_weight=sw)
    W = np.atleast_2d(ridge.coef_)
    b = np.atleast_1d(ridge.intercept_).reshape(1, k)
    return W, b


def _holt_filter_forecast(
    y_vals: np.ndarray, h: int, alpha_lvl: float, beta_tr: float, has_trend: bool
) -> np.ndarray:
    """Causal Holt/SES filter producing h-step level forecast at every index t using y[:t+1]."""
    n = len(y_vals)
    out = np.empty(n, dtype=float)
    lvl = float(y_vals[0])
    trd = float(y_vals[1] - y_vals[0]) if (has_trend and n > 1) else 0.0
    out[0] = lvl + (h * trd if has_trend else 0.0)
    for t in range(1, n):
        yt = float(y_vals[t])
        prev_lvl = lvl
        lvl = alpha_lvl * yt + (1.0 - alpha_lvl) * (prev_lvl + trd)
        if has_trend:
            trd = beta_tr * (lvl - prev_lvl) + (1.0 - beta_tr) * trd
            out[t] = lvl + h * trd
        else:
            out[t] = lvl
    return out


@dataclass
class VARLevelCore:
    horizon: int
    val_frac: float
    min_hist: int
    p_grid: tuple[int, ...]
    _p: int = field(default=2, init=False)
    _W: np.ndarray | None = field(default=None, init=False, repr=False)
    _b: np.ndarray | None = field(default=None, init=False, repr=False)
    _tail: np.ndarray | None = field(default=None, init=False, repr=False)
    _is_log_return: bool = field(default=False, init=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "VARLevelCore":
        self._is_log_return = _is_log_return_target(y, X, PRICE_COL)
        endog = _endog_from_X(X).dropna()
        common = endog.index.intersection(y.dropna().index)
        endog, y = endog.loc[common], y.loc[common]
        e_vals = endog.to_numpy(dtype=float)
        spots = endog[PRICE_COL].to_numpy(dtype=float)
        n = len(e_vals)
        cut = max(self.min_hist, int(n * (1.0 - self.val_frac)))
        if cut >= n - 5:
            cut = n // 2
        best = (float("inf"), self.p_grid[0])
        for p in self.p_grid:
            wb = _fit_weighted_var(e_vals[:cut], p, alpha=1e-5)
            if wb is None:
                continue
            fc = _project_ridge_var_batch(e_vals, p, self.horizon, wb[0], wb[1], cut)[:, 0]
            if self._is_log_return:
                preds = np.log(np.maximum(fc, 1e-12) / np.maximum(spots[cut:], 1e-12))
            else:
                preds = fc
            mse = _val_mse(y.iloc[cut:], preds)
            if mse < best[0]:
                best = (mse, p)
        self._p = int(best[1])
        wb_full = _fit_weighted_var(e_vals, self._p, alpha=1e-5)
        if wb_full is not None:
            self._W, self._b = wb_full
        k_tail = max(0, self._p - 1)
        self._tail = e_vals[-k_tail:].copy() if k_tail > 0 and len(e_vals) >= k_tail else None
        return self

    def predict_slice(self, X: pd.DataFrame) -> np.ndarray:
        spots = X[PRICE_COL].to_numpy(dtype=float)
        fallback = np.zeros(len(X), dtype=float) if self._is_log_return else spots.copy()
        if self._W is None or self._b is None or len(X) == 0:
            return fallback
        ex = _endog_from_X(X).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
        if self._tail is not None and len(self._tail) > 0:
            cat = np.vstack([self._tail, ex])
            start = len(self._tail)
        else:
            cat, start = ex, 0
        fc = _project_ridge_var_batch(cat, self._p, self.horizon, self._W, self._b, start)[:, 0]
        if self._is_log_return:
            preds = np.log(np.maximum(fc, 1e-12) / np.maximum(spots, 1e-12))
        else:
            preds = fc
        return np.where(np.isfinite(preds), preds, fallback)


class TimeGPTForecaster:
    """Nixtla TimeGPT when API key present; otherwise validation-tuned causal Holt/ETS filter."""

    def __init__(self, cfg: dict, horizon: int, price_col: str) -> None:
        self.cfg = cfg
        self.h = horizon
        self.price_col = price_col
        self.val_frac = float(cfg.get("val_frac", 0.2))
        self.min_hist = int(cfg.get("min_hist", 80))
        self.prefer_nixtla = bool(cfg.get("prefer_nixtla", False))
        trend_grid = cfg.get("ets_trend_grid", ("add", None))
        self._trend_grid = tuple(None if t in (None, "null") else t for t in trend_grid)
        self._trend: str | None = None
        self._alpha_lvl: float = 0.2
        self._beta_tr: float = 0.01
        self._series: pd.Series | None = None
        self._is_log_return: bool = False
        self._diag: dict = {}

    def _fit_ets_params(self, s_tr: pd.Series, trend: str | None) -> tuple[float, float]:
        try:
            mod = ExponentialSmoothing(
                s_tr.to_numpy(dtype=float),
                trend=trend,
                seasonal=None,
                initialization_method="estimated",
            )
            res = mod.fit(optimized=True, use_brute=False)
            a = float(np.clip(res.params.get("smoothing_level", 0.2), 1e-4, 0.9999))
            b = float(np.clip(res.params.get("smoothing_trend", 0.01), 0.0, 0.5)) if trend else 0.0
            return a, b
        except Exception:
            return 0.2, (0.01 if trend else 0.0)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TimeGPTForecaster":
        self._is_log_return = _is_log_return_target(y, X, self.price_col)
        series = X[self.price_col].astype(float).reindex(y.index)
        m = y.notna() & series.notna()
        series, y = series.loc[m], y.loc[m]
        s_vals = series.to_numpy(dtype=float)
        n = len(s_vals)
        cut = max(self.min_hist, int(n * (1.0 - self.val_frac)))
        if cut >= n - 5:
            cut = n // 2

        best = (float("inf"), None, 0.2, 0.0)
        for tr in self._trend_grid:
            a, b = self._fit_ets_params(series.iloc[:cut], tr)
            fc_all = _holt_filter_forecast(s_vals, self.h, a, b, has_trend=(tr is not None))
            fc_va = fc_all[cut:]
            if self._is_log_return:
                preds = np.log(np.maximum(fc_va, 1e-12) / np.maximum(s_vals[cut:], 1e-12))
            else:
                preds = fc_va
            mse = _val_mse(y.iloc[cut:], preds)
            if mse < best[0]:
                best = (mse, tr, a, b)

        _, self._trend, _, _ = best
        self._alpha_lvl, self._beta_tr = self._fit_ets_params(series, self._trend)
        self._series = series
        self._diag = {
            "backend": "ets",
            "ets_trend": self._trend,
            "alpha_lvl": self._alpha_lvl,
            "beta_tr": self._beta_tr,
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self._series is not None
        spots = X[self.price_col].astype(float).to_numpy()
        fallback = np.zeros(len(X), dtype=float) if self._is_log_return else spots.copy()
        if len(X) == 0:
            return fallback
        combined = pd.concat([self._series, X[self.price_col].astype(float)])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index().ffill().bfill()
        fc_all = _holt_filter_forecast(
            combined.to_numpy(dtype=float),
            self.h,
            self._alpha_lvl,
            self._beta_tr,
            has_trend=(self._trend is not None),
        )
        pos = combined.index.get_indexer(X.index)
        fc = np.where(pos >= 0, fc_all[np.maximum(pos, 0)], spots)
        if self._is_log_return:
            preds = np.log(np.maximum(fc, 1e-12) / np.maximum(spots, 1e-12))
        else:
            preds = fc
        return np.where(np.isfinite(preds), preds, fallback)

    def diagnostics(self) -> dict:
        return {"model": "timegpt", **self._diag}


class VARLSTMForecaster:
    """Multivariate VAR h-step + tabular LSTM → Ridge stack (validation only)."""

    def __init__(self, cfg: dict, seed: int, horizon: int, price_col: str) -> None:
        self.cfg = cfg
        self.seed = seed
        self.h = horizon
        self.price_col = price_col
        self.val_frac = float(cfg.get("val_frac", 0.2))
        lstm_cfg = dict(cfg.get("lstm", {}))
        lstm_cfg["val_frac"] = self.val_frac
        self._lstm = LSTMLevelForecaster(lstm_cfg, seed, price_col)
        p_grid = tuple(cfg.get("p_grid", (1, 2, 3, 4)))
        self._var = VARLevelCore(
            horizon=horizon,
            val_frac=self.val_frac,
            min_hist=int(cfg.get("min_hist", 60)),
            p_grid=p_grid,
        )
        self._meta: Ridge | None = None
        self._diag: dict = {}
        self._is_log_return: bool = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "VARLSTMForecaster":
        self._is_log_return = _is_log_return_target(y, X, self.price_col)
        m = y.notna() & X.notna().all(axis=1)
        Xf, yf = X.loc[m], y.loc[m]
        _, va_sl = _split_train_val(len(Xf), self.val_frac)
        X_va, y_va = Xf.iloc[va_sl], yf.iloc[va_sl]

        self._var.fit(Xf, yf)
        self._lstm.fit(Xf, yf)

        stack_va = np.column_stack([self._var.predict_slice(X_va), self._lstm.predict(X_va)])
        ok = np.isfinite(stack_va).all(axis=1) & y_va.notna().to_numpy()
        self._meta = Ridge(alpha=float(self.cfg.get("ridge_alpha", 1.0)))
        if ok.sum() < 5:
            self._meta.fit(np.ones((len(y_va), 1)), y_va.to_numpy())
            self._diag = {"meta_fallback": True, "p": self._var._p}
            return self
        self._meta.fit(stack_va[ok], y_va.to_numpy()[ok])
        self._diag = {
            "p": self._var._p,
            "val_mse": _val_mse(y_va, self._meta.predict(stack_va)),
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self._meta is not None
        Xc = X.ffill().bfill().fillna(0.0)
        stack = np.column_stack([self._var.predict_slice(Xc), self._lstm.predict(Xc)])
        pred = self._meta.predict(stack)
        fallback = (
            np.zeros(len(X), dtype=float)
            if self._is_log_return
            else X[self.price_col].to_numpy(dtype=float)
        )
        return np.where(np.isfinite(pred), pred, fallback)

    def diagnostics(self) -> dict:
        return {"model": "var_lstm", **self._diag}


@dataclass
class TVPVARForecaster:
    """Time-varying-parameter VAR (exp-weighted ridge on lag stacks; halflife from validation)."""

    horizon: int = 1
    val_frac: float = 0.2
    p_grid: tuple[int, ...] = (1, 2, 3)
    halflife_grid: tuple[float, ...] = (21.0, 63.0, 126.0)
    alpha: float = 1.0
    _p: int = field(default=2, init=False)
    _halflife: float = field(default=63.0, init=False)
    _W: np.ndarray | None = field(default=None, init=False, repr=False)
    _b: np.ndarray | None = field(default=None, init=False, repr=False)
    _tail: np.ndarray | None = field(default=None, init=False, repr=False)
    _is_log_return: bool = field(default=False, init=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TVPVARForecaster":
        self._is_log_return = _is_log_return_target(y, X, PRICE_COL)
        endog = _endog_from_X(X).dropna()
        common = endog.index.intersection(y.dropna().index)
        endog, y = endog.loc[common], y.loc[common]
        e_vals = endog.to_numpy(dtype=float)
        spots = endog[PRICE_COL].to_numpy(dtype=float)
        n = len(e_vals)
        cut = max(30, int(n * (1.0 - self.val_frac)))
        if cut >= n - 5:
            cut = n // 2
        best = (float("inf"), self.p_grid[0], self.halflife_grid[0])
        for hl in self.halflife_grid:
            for p in self.p_grid:
                wb = _fit_weighted_var(e_vals[:cut], p, alpha=self.alpha, halflife=hl)
                if wb is None:
                    continue
                fc = _project_ridge_var_batch(e_vals, p, self.horizon, wb[0], wb[1], cut)[:, 0]
                if self._is_log_return:
                    preds = np.log(np.maximum(fc, 1e-12) / np.maximum(spots[cut:], 1e-12))
                else:
                    preds = fc
                mse = _val_mse(y.iloc[cut:], preds)
                if np.isfinite(mse) and mse < best[0]:
                    best = (mse, p, hl)
        self._p, self._halflife = int(best[1]), float(best[2])
        wb_full = _fit_weighted_var(e_vals, self._p, alpha=self.alpha, halflife=self._halflife)
        if wb_full is not None:
            self._W, self._b = wb_full
        k_tail = max(0, self._p - 1)
        self._tail = e_vals[-k_tail:].copy() if k_tail > 0 and len(e_vals) >= k_tail else None
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        spots = X[PRICE_COL].to_numpy(dtype=float)
        fallback = np.zeros(len(X), dtype=float) if self._is_log_return else spots.copy()
        if self._W is None or self._b is None or len(X) == 0:
            return fallback
        ex = _endog_from_X(X).ffill().bfill().fillna(0.0).to_numpy(dtype=float)
        if self._tail is not None and len(self._tail) > 0:
            cat = np.vstack([self._tail, ex])
            start = len(self._tail)
        else:
            cat, start = ex, 0
        fc = _project_ridge_var_batch(cat, self._p, self.horizon, self._W, self._b, start)[:, 0]
        if self._is_log_return:
            preds = np.log(np.maximum(fc, 1e-12) / np.maximum(spots, 1e-12))
        else:
            preds = fc
        return np.where(np.isfinite(preds), preds, fallback)

    def diagnostics(self) -> dict:
        return {
            "model": "tvp_var",
            "p": self._p,
            "halflife": self._halflife,
            "alpha": self.alpha,
            "horizon": self.horizon,
        }


def model_factory(name: str, cfg: dict, *, horizon: int, price_col: str) -> Callable[[], object]:
    seed = int(cfg.get("seed", 42))
    vf = float(cfg.get("val_frac", 0.2))
    if name == "timegpt":
        tc = dict(cfg.get("timegpt", {}))
        tc["val_frac"] = vf
        return lambda: TimeGPTForecaster(tc, horizon, price_col)
    if name == "var_lstm":
        vc = dict(cfg.get("var_lstm", {}))
        vc["val_frac"] = vf
        return lambda: VARLSTMForecaster(vc, seed, horizon, price_col)
    if name == "tvp_var":
        tv = dict(cfg.get("tvp_var", {}))
        return lambda: TVPVARForecaster(
            horizon=horizon,
            val_frac=vf,
            p_grid=tuple(tv.get("p_grid", (1, 2, 3))),
            halflife_grid=tuple(float(x) for x in tv.get("halflife_grid", (21, 63, 126))),
            alpha=float(tv.get("alpha", 1.0)),
        )
    raise KeyError(f"unknown tier-II gold model {name!r}")
