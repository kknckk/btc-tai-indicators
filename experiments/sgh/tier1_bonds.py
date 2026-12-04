"""Tier-I PL bond yield forecasters: Nelson–Siegel, Svensson, Diebold–Li (TRD-34)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from experiments.sgh.bonds_panel import BOND_COLS, MATURITIES, MATURITY_YEARS


def _split_train_val(n: int, val_frac: float) -> tuple[slice, slice]:
    cut = max(30, int(n * (1.0 - val_frac)))
    if cut >= n - 10:
        cut = n // 2
    return slice(0, cut), slice(cut, n)


def _ns_loadings(tau: np.ndarray, lam: float) -> np.ndarray:
    # Diebold & Li (2006) parameterize lambda per month (0.0609 mo^-1), whereas
    # MATURITIES in bonds_panel are in years (2, 5, 7, 10). Convert to months when lam < 0.25.
    scale = 12.0 if lam < 0.25 else 1.0
    lt = (lam * scale) * np.asarray(tau, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = np.where(lt > 1e-8, (1.0 - np.exp(-lt)) / lt, 1.0)
        f3 = f2 - np.exp(-lt)
    return np.column_stack([np.ones_like(lt), f2, f3])


def _svensson_loadings(tau: np.ndarray, lam1: float, lam2: float) -> np.ndarray:
    base = _ns_loadings(tau, lam1)
    scale2 = 12.0 if lam2 < 0.25 else 1.0
    lt2 = (lam2 * scale2) * np.asarray(tau, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f4 = np.where(lt2 > 1e-8, (1.0 - np.exp(-lt2)) / lt2 - np.exp(-lt2), 0.0)
    return np.column_stack([base, f4])


def _yield_matrix(X: pd.DataFrame) -> np.ndarray:
    return X[list(BOND_COLS)].to_numpy(dtype=float)


def _extract_factors(yields: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    # Annaert et al. (2013, JBF) ridge-stabilized cross-sectional factor extraction:
    # zero penalty on level factor beta_1, light ridge on slope/curvature to prevent
    # collinear blow-up across sparse (2/5/7/10Y) maturities.
    k = loadings.shape[1]
    reg = np.zeros(k, dtype=float)
    if k > 1:
        reg[1:] = 1e-2
    proj = np.linalg.solve(loadings.T @ loadings + np.diag(reg), loadings.T)
    return yields @ proj.T


def _level_mse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    m = y_true.notna().to_numpy() & np.isfinite(y_pred)
    if not m.any():
        return float("inf")
    return float(np.mean((y_true.to_numpy()[m] - y_pred[m]) ** 2))


@dataclass
class _FactorAR:
    intercept: np.ndarray
    phi: np.ndarray

    @classmethod
    def fit(cls, factors: np.ndarray, max_window: int = 1260) -> _FactorAR:
        w = factors[-max_window:] if len(factors) > max_window else factors
        if len(w) < 3:
            k = factors.shape[1]
            return cls(np.zeros(k), np.ones(k))
        x, y = w[:-1], w[1:]
        phi = np.zeros(w.shape[1])
        intercept = np.zeros(w.shape[1])
        for j in range(w.shape[1]):
            xm = x[:, j] - float(np.mean(x[:, j]))
            ym = y[:, j] - float(np.mean(y[:, j]))
            denom = float(np.dot(xm, xm)) + 1e-12
            phi[j] = float(np.clip(np.dot(xm, ym) / denom, -0.9995, 0.9995))
            intercept[j] = float(np.mean(y[:, j]) - phi[j] * np.mean(x[:, j]))
        return cls(intercept, phi)

    def steps(self, start: np.ndarray, h: int) -> np.ndarray:
        state = start.copy()
        for _ in range(max(1, h)):
            state = self.intercept + self.phi * state
        return state

    def steps_batch(self, starts: np.ndarray, h: int) -> np.ndarray:
        state = starts.copy()
        for _ in range(max(1, h)):
            state = self.intercept[None, :] + state * self.phi[None, :]
        return state


def _predict_curve_row(
    factors: np.ndarray,
    ar: _FactorAR,
    horizon: int,
    maturity: float,
    load_fn,
) -> float:
    fac_h = ar.steps(factors, horizon)
    row = load_fn(np.array([maturity]))[0]
    return float(fac_h @ row)


@dataclass
class NelsonSiegelForecaster:
    horizon: int
    target_col: str = "bond_pl_10y"
    val_frac: float = 0.2
    lambda_grid: tuple[float, ...] = (0.04, 0.06, 0.08, 0.10, 0.12)
    _lam: float = field(default=0.07, init=False)
    _ar: _FactorAR = field(default_factory=lambda: _FactorAR(np.zeros(3), np.ones(3)), init=False)

    def _maturity(self) -> float:
        return float(MATURITY_YEARS[self.target_col])

    def _load_row(self, tau: np.ndarray) -> np.ndarray:
        return _ns_loadings(tau, self._lam)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> NelsonSiegelForecaster:
        Y = _yield_matrix(X)
        n = len(Y)
        tr, va = _split_train_val(n, self.val_frac)
        mat = self._maturity()
        best = (float("inf"), self.lambda_grid[0])
        for lam in self.lambda_grid:
            L = _ns_loadings(MATURITIES, lam)
            factors = _extract_factors(Y, L)
            ar = _FactorAR.fit(factors[tr])
            row = _ns_loadings(np.array([mat]), lam)[0]
            preds = ar.steps_batch(factors[va], self.horizon) @ row
            mse = _level_mse(y.iloc[va], preds)
            if mse < best[0]:
                best = (mse, lam)
        self._lam = best[1]
        factors_all = _extract_factors(Y, _ns_loadings(MATURITIES, self._lam))
        self._ar = _FactorAR.fit(factors_all)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Y = _yield_matrix(X)
        factors = _extract_factors(Y, _ns_loadings(MATURITIES, self._lam))
        row = _ns_loadings(np.array([self._maturity()]), self._lam)[0]
        return self._ar.steps_batch(factors, self.horizon) @ row

    def diagnostics(self) -> dict:
        return {"lambda": self._lam, "target": self.target_col, "horizon": self.horizon}


@dataclass
class SvenssonForecaster:
    horizon: int
    target_col: str = "bond_pl_10y"
    val_frac: float = 0.2
    lambda1_grid: tuple[float, ...] = (0.05, 0.07, 0.09)
    lambda2_grid: tuple[float, ...] = (0.02, 0.04, 0.06)
    _lam1: float = field(default=0.07, init=False)
    _lam2: float = field(default=0.04, init=False)
    _ar: _FactorAR = field(default_factory=lambda: _FactorAR(np.zeros(4), np.ones(4)), init=False)

    def _maturity(self) -> float:
        return float(MATURITY_YEARS[self.target_col])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SvenssonForecaster:
        Y = _yield_matrix(X)
        n = len(Y)
        tr, va = _split_train_val(n, self.val_frac)
        mat = self._maturity()
        best = (float("inf"), self.lambda1_grid[0], self.lambda2_grid[0])
        for lam1 in self.lambda1_grid:
            for lam2 in self.lambda2_grid:
                L = _svensson_loadings(MATURITIES, lam1, lam2)
                factors = _extract_factors(Y, L)
                ar = _FactorAR.fit(factors[tr])
                row = _svensson_loadings(np.array([mat]), lam1, lam2)[0]
                preds = ar.steps_batch(factors[va], self.horizon) @ row
                mse = _level_mse(y.iloc[va], preds)
                if mse < best[0]:
                    best = (mse, lam1, lam2)
        self._lam1, self._lam2 = best[1], best[2]
        factors_all = _extract_factors(Y, _svensson_loadings(MATURITIES, self._lam1, self._lam2))
        self._ar = _FactorAR.fit(factors_all)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Y = _yield_matrix(X)
        factors = _extract_factors(Y, _svensson_loadings(MATURITIES, self._lam1, self._lam2))
        row = _svensson_loadings(np.array([self._maturity()]), self._lam1, self._lam2)[0]
        return self._ar.steps_batch(factors, self.horizon) @ row

    def diagnostics(self) -> dict:
        return {
            "lambda1": self._lam1,
            "lambda2": self._lam2,
            "target": self.target_col,
            "horizon": self.horizon,
        }


@dataclass
class DieboldLiForecaster:
    horizon: int
    target_col: str = "bond_pl_10y"
    val_frac: float = 0.2
    lambda_grid: tuple[float, ...] = (0.0609, 0.07, 0.08)
    _inner: NelsonSiegelForecaster = field(init=False)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> DieboldLiForecaster:
        self._inner = NelsonSiegelForecaster(
            horizon=self.horizon,
            target_col=self.target_col,
            val_frac=self.val_frac,
            lambda_grid=self.lambda_grid,
        )
        self._inner.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._inner.predict(X)

    def diagnostics(self) -> dict:
        d = self._inner.diagnostics()
        d["model"] = "diebold_li"
        return d


def model_factory(name: str, cfg: dict, *, horizon: int, target_col: str):
    val_frac = float(cfg.get("val_frac", 0.2))
    ns_cfg = cfg.get("nelson_siegel", {})
    sv_cfg = cfg.get("svensson", {})
    dl_cfg = cfg.get("diebold_li", {})
    if name == "nelson_siegel":
        return lambda: NelsonSiegelForecaster(
            horizon=horizon,
            target_col=target_col,
            val_frac=val_frac,
            lambda_grid=tuple(ns_cfg.get("lambda", (0.04, 0.06, 0.08, 0.10, 0.12))),
        )
    if name == "svensson":
        return lambda: SvenssonForecaster(
            horizon=horizon,
            target_col=target_col,
            val_frac=val_frac,
            lambda1_grid=tuple(sv_cfg.get("lambda1", (0.05, 0.07, 0.09))),
            lambda2_grid=tuple(sv_cfg.get("lambda2", (0.02, 0.04, 0.06))),
        )
    if name == "diebold_li":
        return lambda: DieboldLiForecaster(
            horizon=horizon,
            target_col=target_col,
            val_frac=val_frac,
            lambda_grid=tuple(dl_cfg.get("lambda", (0.0609, 0.07, 0.08))),
        )
    raise KeyError(f"unknown tier-I bond model {name!r}")
