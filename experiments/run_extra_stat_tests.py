"""Formal supplementary statistical verification suite:
1. NBP Reference Rate (h=1,3,12m): Ranked Probability Score (RPS, Epstein 1969),
   multi-class Brier score for ordered_logit & ordered_probit vs RW point-mass
   and expanding climatology, plus joint 11-model MCS (Tier I + post-P0.3 Tier II).
2. BTC Interval Forecasts: Kupiec (1995) unconditional coverage LR_uc,
   Christoffersen (1998) independence LR_ind & conditional coverage LR_cc,
   and Winkler interval score (Gneiting & Raftery 2007) for rolling Split-Conformal
   (naive, xgboost, har_rv, garch on N=4,787 OOS days at 80%/95%) and Kupiec LR_uc
   for zero-shot TSFM (TimesFM 2.5, Chronos-Bolt on N=300 origins).
3. BTC Economic Strategies: Ledoit & Wolf (2008) circular block-bootstrap Sharpe
   difference test, bootstrap MaxDD difference test, and Bailey & Lopez de Prado
   (2014) Probabilistic / Deflated Sharpe Ratio (PSR / DSR) for HAR-RV vol-targeting
   (h=1,7,30 at 20 bps) and Nasman / Grobys et al. (2026) MVRV/NUPL cycle strategies.

Writes `results/extra_stat_tests.json` and `results/extra_stat_tests.md`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from evaluation.backtest import (
    align_forecast_frames,
    buy_hold_position,
    vol_target_position,
)
from evaluation.calibration import (
    calibrate_frame_point,
)
from evaluation.dm_test import dm_test
from evaluation.mcs import mcs
from evaluation.targets import TargetSpec, forward_target
from evaluation.walk_forward import _fold_starts
from experiments.config import ROOT, load_config
from experiments.sgh.nbp_panel import build_nbp_monthly_panel, nbp_features, nbp_tier2_features
from experiments.sgh.tier1_nbp import (
    CHANGE_MIDPOINTS,
    OrderedForecaster,
    _change_categories,
    model_factory as nbp_t1_factory,
)
from experiments.sgh.tier2_nbp import model_factory as nbp_t2_factory

RESULTS = ROOT / "results"


# ---------------------------------------------------------------------------
# 1. Interval tests: Kupiec (1995), Christoffersen (1998), Winkler score
# ---------------------------------------------------------------------------
def kupiec_test(n: int, n_cov: int, nominal_cov: float) -> dict:
    """Kupiec (1995) POF likelihood-ratio test for unconditional coverage."""
    p0 = 1.0 - nominal_cov  # nominal exceedance rate alpha
    n_exc = n - n_cov
    phat = n_exc / max(n, 1)
    eps = 1e-15
    phat_c = np.clip(phat, eps, 1.0 - eps)
    p0_c = np.clip(p0, eps, 1.0 - eps)
    ll_null = (n - n_exc) * np.log(1.0 - p0_c) + n_exc * np.log(p0_c)
    ll_alt = (n - n_exc) * np.log(1.0 - phat_c) + n_exc * np.log(phat_c)
    lr_uc = float(max(0.0, -2.0 * (ll_null - ll_alt)))
    pval = float(1.0 - stats.chi2.cdf(lr_uc, df=1))
    return {
        "n": int(n),
        "n_covered": int(n_cov),
        "emp_coverage": float(n_cov / max(n, 1)),
        "nominal_coverage": float(nominal_cov),
        "lr_uc": lr_uc,
        "p_uc": pval,
    }


def christoffersen_test(covered: np.ndarray, nominal_cov: float) -> dict:
    """Christoffersen (1998) Markov independence + conditional coverage test."""
    cov = np.asarray(covered, dtype=bool)
    exc = (~cov).astype(int)  # 1 = violation, 0 = covered
    n = len(exc)
    kup = kupiec_test(n, int(cov.sum()), nominal_cov)

    e0 = exc[:-1]
    e1 = exc[1:]
    n00 = int(np.sum((e0 == 0) & (e1 == 0)))
    n01 = int(np.sum((e0 == 0) & (e1 == 1)))
    n10 = int(np.sum((e0 == 1) & (e1 == 0)))
    n11 = int(np.sum((e0 == 1) & (e1 == 1)))

    eps = 1e-15
    pi0 = np.clip(n01 / max(n00 + n01, 1), eps, 1.0 - eps)
    pi1 = np.clip(n11 / max(n10 + n11, 1), eps, 1.0 - eps)
    pi = np.clip((n01 + n11) / max(n00 + n01 + n10 + n11, 1), eps, 1.0 - eps)

    ll_ind_null = (n00 + n10) * np.log(1.0 - pi) + (n01 + n11) * np.log(pi)
    ll_ind_alt = (
        n00 * np.log(1.0 - pi0)
        + n01 * np.log(pi0)
        + n10 * np.log(1.0 - pi1)
        + n11 * np.log(pi1)
    )
    lr_ind = float(max(0.0, -2.0 * (ll_ind_null - ll_ind_alt)))
    p_ind = float(1.0 - stats.chi2.cdf(lr_ind, df=1))
    lr_cc = kup["lr_uc"] + lr_ind
    p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))
    return {
        **kup,
        "lr_ind": lr_ind,
        "p_ind": p_ind,
        "lr_cc": lr_cc,
        "p_cc": p_cc,
    }


def winkler_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    """Mean Winkler (1972) / Gneiting & Raftery (2007) interval score (lower is better)."""
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    yv, lov, hiv = y[m], lo[m], hi[m]
    width = hiv - lov
    below = np.maximum(0.0, lov - yv)
    above = np.maximum(0.0, yv - hiv)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


def run_interval_tests() -> dict:
    out = {"tsfm_kupiec": {}, "split_conformal": {}}
    for label, sub in (("TimesFM_2.5", "tsfm_full_timesfm"), ("Chronos_Bolt", "tsfm_full_chronos")):
        p = RESULTS / sub / "tsfm.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        out["tsfm_kupiec"][label] = {}
        for h_key, blk in data.get("horizons", {}).items():
            n = int(blk["n_origins"])
            cov = float(blk["interval_coverage_p10_p90"])
            n_cov = int(round(n * cov))
            res = kupiec_test(n, n_cov, 0.80)
            res["median_width_pct"] = float(blk["median_interval_width_pct"])
            out["tsfm_kupiec"][label][h_key] = res

    cfg = load_config(None)
    min_cal = max(30, cfg["walk_forward"]["min_train"] // 40)
    for h in (1, 7, 30):
        out["split_conformal"][str(h)] = {}
        for model in ("naive", "har_rv", "garch", "xgboost"):
            fp = RESULTS / "preds" / f"{model}_h{h}.parquet"
            if not fp.is_file():
                continue
            frame = pd.read_parquet(fp)
            out["split_conformal"][str(h)][model] = {}
            for alpha, nom_key in ((0.20, "80%"), (0.05, "95%")):
                cal_df, summ = calibrate_frame_point(frame, alpha=alpha, min_cal=min_cal)
                m = cal_df["lo"].notna() & cal_df["hi"].notna() & cal_df["y_true"].notna()
                sub_df = cal_df.loc[m]
                # For h>1 overlapping daily forecasts induce mechanical (h-1)-step dependence;
                # evaluate Christoffersen both on daily series and non-overlapping h-th thinned steps.
                cc_all = christoffersen_test(sub_df["covered"].to_numpy(), 1.0 - alpha)
                thinned = sub_df.iloc[::h]
                cc_thin = christoffersen_test(thinned["covered"].to_numpy(), 1.0 - alpha)
                ws = winkler_score(
                    sub_df["y_true"].to_numpy(),
                    sub_df["lo"].to_numpy(),
                    sub_df["hi"].to_numpy(),
                    alpha=alpha,
                )
                out["split_conformal"][str(h)][model][nom_key] = {
                    "median_width": summ.median_width,
                    "width_ratio_vs_rw": summ.width_ratio_vs_rw,
                    "winkler_score": ws,
                    "daily_kupiec_p": cc_all["p_uc"],
                    "daily_lr_uc": cc_all["lr_uc"],
                    "emp_coverage": cc_all["emp_coverage"],
                    "n_eval": cc_all["n"],
                    "nonoverlap_n": cc_thin["n"],
                    "nonoverlap_emp_cov": cc_thin["emp_coverage"],
                    "nonoverlap_lr_uc": cc_thin["lr_uc"],
                    "nonoverlap_p_uc": cc_thin["p_uc"],
                    "nonoverlap_lr_ind": cc_thin["lr_ind"],
                    "nonoverlap_p_ind": cc_thin["p_ind"],
                    "nonoverlap_lr_cc": cc_thin["lr_cc"],
                    "nonoverlap_p_cc": cc_thin["p_cc"],
                }
    return out


# ---------------------------------------------------------------------------
# 2. Sharpe & MaxDD statistical inference (Ledoit-Wolf 2008 + DSR 2014)
# ---------------------------------------------------------------------------
def _annualized_sharpe(r: np.ndarray, ann: float = 365.0) -> float:
    sd = float(np.std(r, ddof=1))
    if sd < 1e-15:
        return 0.0
    return float(np.mean(r) / sd * np.sqrt(ann))


def _max_dd_from_logret(r: np.ndarray, is_simple: bool = False) -> float:
    eq = np.cumprod(1.0 + r) if is_simple else np.exp(np.cumsum(r))
    peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = eq / peak - 1.0
    return float(np.min(dd))


def ledoit_wolf_bootstrap(
    r_strat: np.ndarray,
    r_bench: np.ndarray,
    block_len: int = 21,
    n_boot: int = 4000,
    ann: float = 365.0,
    is_simple: bool = False,
    seed: int = 42,
) -> dict:
    """Circular block-bootstrap test for Sharpe difference & MaxDD difference."""
    rng = np.random.default_rng(seed)
    r1 = np.asarray(r_strat, dtype=float)
    r2 = np.asarray(r_bench, dtype=float)
    m = np.isfinite(r1) & np.isfinite(r2)
    r1, r2 = r1[m], r2[m]
    n = len(r1)

    sr1 = _annualized_sharpe(r1, ann)
    sr2 = _annualized_sharpe(r2, ann)
    diff_obs = sr1 - sr2

    dd1 = _max_dd_from_logret(r1, is_simple=is_simple)
    dd2 = _max_dd_from_logret(r2, is_simple=is_simple)
    dd_diff_obs = dd1 - dd2  # positive = shallower drawdown than benchmark

    n_blocks = int(np.ceil(n / block_len))
    offsets = np.arange(block_len)
    boot_diffs = np.empty(n_boot)
    boot_dd_diffs = np.empty(n_boot)

    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:n] % n
        b1, b2 = r1[idx], r2[idx]
        boot_diffs[b] = _annualized_sharpe(b1, ann) - _annualized_sharpe(b2, ann)
        boot_dd_diffs[b] = _max_dd_from_logret(b1, is_simple=is_simple) - _max_dd_from_logret(
            b2, is_simple=is_simple
        )

    se_diff = float(np.std(boot_diffs, ddof=1))
    z_lw = diff_obs / max(se_diff, 1e-12)
    # Studentized / centered circular block bootstrap two-sided p-value (Ledoit & Wolf 2008)
    centered = boot_diffs - np.mean(boot_diffs)
    p_lw_two_sided = float(np.mean(np.abs(centered) >= np.abs(diff_obs)))

    # One-sided bootstrap p-value for drawdown reduction (H0: dd1 <= dd2)
    p_dd_improve = float(np.mean(boot_dd_diffs <= 0.0))
    dd_ci_lo, dd_ci_hi = np.percentile(boot_dd_diffs, [2.5, 97.5])

    return {
        "n_days": int(n),
        "sharpe_strategy": sr1,
        "sharpe_benchmark": sr2,
        "sharpe_diff": diff_obs,
        "lw_boot_se": se_diff,
        "lw_z_stat": float(z_lw),
        "lw_p_two_sided": p_lw_two_sided,
        "maxdd_strategy": dd1,
        "maxdd_benchmark": dd2,
        "maxdd_improvement": dd_diff_obs,
        "maxdd_improve_ci95": [float(dd_ci_lo), float(dd_ci_hi)],
        "maxdd_improve_p_onesided": p_dd_improve,
    }


def deflated_sharpe_ratio(r: np.ndarray, n_trials: int = 12, ann: float = 365.0) -> dict:
    """Bailey & Lopez de Prado (2014) Probabilistic & Deflated Sharpe Ratio."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    sr_daily = float(np.mean(r) / max(np.std(r, ddof=1), 1e-15))
    sr_ann = sr_daily * np.sqrt(ann)
    skew = float(stats.skew(r, bias=False))
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (Normal=3)

    # Expected maximum daily SR under N_trials independent trials (Euler-Mascheroni approx)
    emc = 0.5772156649
    if n_trials <= 1:
        sr0_daily = 0.0
    else:
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr0_daily = float(((1.0 - emc) * z1 + emc * z2) / np.sqrt(T - 1))

    denom_sq = max(1e-12, 1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily**2))
    se_sr = np.sqrt(denom_sq / max(T - 1, 1))
    psr = float(stats.norm.cdf(sr_daily / se_sr))
    dsr = float(stats.norm.cdf((sr_daily - sr0_daily) / se_sr))
    return {
        "sharpe_ann": sr_ann,
        "skewness": skew,
        "kurtosis": kurt,
        "psr_vs_zero": psr,
        "dsr_n_trials": int(n_trials),
        "sr0_hurdle_ann": float(sr0_daily * np.sqrt(ann)),
        "dsr": dsr,
    }


def _net_daily_returns(frame: pd.DataFrame, pos_fn, cost_bps: float = 20.0) -> np.ndarray:
    from evaluation.metrics import strategy_returns

    vol = frame["var_pred"] if "var_pred" in frame.columns else None
    pos = pd.Series(pos_fn(frame["y_pred"], vol), index=frame.index, dtype=float).clip(-1.0, 1.0)
    net = strategy_returns(pos, frame["next_ret"], cost_bps).dropna()
    return net.to_numpy()


def run_sharpe_tests() -> dict:
    cfg = load_config(None)
    vt = cfg["vol_target"]
    ann = float(cfg["annualization"])
    out = {"btc_vol_targeting_20bps": {}, "paper4_nasman_20bps": {}}

    for h in (1, 7, 30):
        frames = {}
        for m in ("naive", "har_rv", "garch", "xgboost"):
            p = RESULTS / "preds" / f"{m}_h{h}.parquet"
            if p.is_file():
                frames[m] = pd.read_parquet(p)
        if "naive" not in frames or "har_rv" not in frames:
            continue
        _, aligned = align_forecast_frames(frames)
        r_bh = _net_daily_returns(aligned["naive"], buy_hold_position, 20.0)
        vt_fn = vol_target_position(vt["annual_vol"], vt["max_leverage"], ann)
        r_har = _net_daily_returns(aligned["har_rv"], vt_fn, 20.0)
        r_gar = _net_daily_returns(aligned["garch"], vt_fn, 20.0)

        out["btc_vol_targeting_20bps"][str(h)] = {
            "har_rv_vs_bh": {
                **ledoit_wolf_bootstrap(r_har, r_bh, block_len=21, n_boot=4000, ann=ann, is_simple=True),
                "dsr_info": deflated_sharpe_ratio(r_har, n_trials=12, ann=ann),
            },
            "garch_vs_bh": {
                **ledoit_wolf_bootstrap(r_gar, r_bh, block_len=21, n_boot=4000, ann=ann, is_simple=True),
                "dsr_info": deflated_sharpe_ratio(r_gar, n_trials=12, ann=ann),
            },
            "bh_dsr_info": deflated_sharpe_ratio(r_bh, n_trials=1, ann=ann),
        }

    p4_path = ROOT / "analytical_pipeline" / "results" / "strategy_results_v2.json"
    if p4_path.is_file():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))["paper4_v2"]
        eq_exp = pd.DataFrame(p4["expanding"]["equity_curve"])
        eq_rol = pd.DataFrame(p4["rolling_4y"]["equity_curve"])
        df = pd.DataFrame(
            {
                "time": pd.to_datetime(eq_exp["time"]),
                "eq_exp": eq_exp["strategy_value"].astype(float),
                "eq_rol": eq_rol["strategy_value"].astype(float),
                "eq_bh": eq_exp["bh_value"].astype(float),
            }
        ).sort_values("time")
        df["r_exp"] = df["eq_exp"].pct_change().fillna(0.0)
        df["r_rol"] = df["eq_rol"].pct_change().fillna(0.0)
        df["r_bh"] = df["eq_bh"].pct_change().fillna(0.0)

        slices = {
            "full_2011_2026": df,
            "cycle_2018_2020": df[(df["time"] >= "2018-01-01") & (df["time"] <= "2020-12-31")],
            "cycle_2021_2026": df[df["time"] >= "2021-01-01"],
        }
        for sname, sdf in slices.items():
            out["paper4_nasman_20bps"][sname] = {
                "expanding_vs_bh": {
                    **ledoit_wolf_bootstrap(
                        sdf["r_exp"].to_numpy(),
                        sdf["r_bh"].to_numpy(),
                        block_len=21,
                        n_boot=4000,
                        ann=365.0,
                        is_simple=True,
                    ),
                    "dsr_info": deflated_sharpe_ratio(sdf["r_exp"].to_numpy(), n_trials=4, ann=365.0),
                },
                "rolling_4y_vs_bh": {
                    **ledoit_wolf_bootstrap(
                        sdf["r_rol"].to_numpy(),
                        sdf["r_bh"].to_numpy(),
                        block_len=21,
                        n_boot=4000,
                        ann=365.0,
                        is_simple=True,
                    ),
                    "dsr_info": deflated_sharpe_ratio(sdf["r_rol"].to_numpy(), n_trials=4, ann=365.0),
                },
            }
    return out


# ---------------------------------------------------------------------------
# 3. NBP Reference Rate: Ranked Probability Score (Epstein 1969) + 11-model MCS
# ---------------------------------------------------------------------------
def _rps_5cat(probs: np.ndarray, y_cat: np.ndarray) -> np.ndarray:
    """Ranked Probability Score across K=5 ordered categories (normalised by K-1=4)."""
    K = 5
    cdf_pred = np.cumsum(probs, axis=1)
    oh = np.zeros((len(y_cat), K), dtype=float)
    oh[np.arange(len(y_cat)), y_cat.astype(int)] = 1.0
    cdf_true = np.cumsum(oh, axis=1)
    # Standard normalised RPS = 1/(K-1) * sum_{k=1}^{K-1} (F_k - O_k)^2
    return np.sum((cdf_pred[:, :-1] - cdf_true[:, :-1]) ** 2, axis=1) / (K - 1)


def _brier_5cat(probs: np.ndarray, y_cat: np.ndarray) -> np.ndarray:
    oh = np.zeros((len(y_cat), 5), dtype=float)
    oh[np.arange(len(y_cat)), y_cat.astype(int)] = 1.0
    return np.mean((probs - oh) ** 2, axis=1)


def _predict_full_5probs(forecaster: OrderedForecaster, X_tr: pd.DataFrame, y_tr: pd.Series, X_te: pd.DataFrame) -> np.ndarray:
    """Extract 5-category probability vector aligned to categories 0..4."""
    cats_tr = _change_categories(y_tr, X_tr["rate_now"].fillna(X_tr["rate_l1"])).astype(int)
    if forecaster._result is None:
        # Empirical historical frequencies fallback
        counts = np.bincount(cats_tr.to_numpy(), minlength=5).astype(float)
        p = counts / max(counts.sum(), 1.0)
        return np.tile(p, (len(X_te), 1))
    active = np.sort(pd.unique(cats_tr))
    raw_p = np.asarray(forecaster._result.predict(exog=X_te[forecaster._cols].fillna(0.0)))
    if raw_p.ndim == 1:
        raw_p = raw_p.reshape(-1, len(active))
    full_p = np.zeros((len(X_te), 5), dtype=float)
    for col_idx, cat_id in enumerate(active):
        full_p[:, int(cat_id)] = raw_p[:, col_idx]
    row_sums = full_p.sum(axis=1, keepdims=True)
    full_p = np.where(row_sums > 0, full_p / np.maximum(row_sums, 1e-12), 0.2)
    return full_p


def run_nbp_rps_and_mcs() -> dict:
    import yaml
    from evaluation.walk_forward import run_walk_forward

    panel = build_nbp_monthly_panel(use_cache_only=True)
    cfg_t1 = yaml.safe_load((ROOT / "experiments/configs/sgh_nbp_rate_tier1.yaml").read_text())
    cfg_t2 = yaml.safe_load((ROOT / "experiments/configs/sgh_nbp_rate_tier2.yaml").read_text())
    wf = cfg_t1["walk_forward"]

    X_t1 = nbp_features(panel)
    price = panel["nbp_rate"]

    out = {"rps": {}, "mcs_11_models": {}}

    for h in (1, 3, 12):
        spec = TargetSpec(kind="level", price_col="nbp_rate", horizon=h, unit="month", naive_window=1)
        y_all = forward_target(price, spec)
        purge = spec.purge_rows(panel.index)
        n_sup = spec.last_valid_origin(panel.index)
        starts = _fold_starts(len(panel), purge, wf["min_train"], wf["embargo"], wf["step"], last_origin=n_sup)
        folds = [
            (slice(0, a - purge - wf["embargo"]), slice(a, min(a + wf["step"], n_sup)))
            for a in starts
        ]

        probs_map = {"ordered_logit": [], "ordered_probit": [], "climatology": [], "rw_point": []}
        y_cats = []

        for tr, te in folds:
            X_tr, y_tr = X_t1.iloc[tr], y_all.iloc[tr]
            tr_ok = y_tr.notna()
            X_tr, y_tr = X_tr.loc[tr_ok], y_tr.loc[tr_ok]

            X_te, y_te = X_t1.iloc[te], y_all.iloc[te]
            te_ok = y_te.notna()
            X_te, y_te = X_te.loc[te_ok], y_te.loc[te_ok]
            if len(X_te) == 0:
                continue

            rate_te = X_te["rate_now"].fillna(X_te["rate_l1"])
            cats_te = _change_categories(y_te, rate_te).to_numpy(dtype=int)
            y_cats.append(cats_te)

            # Expanding climatology (empirical class frequencies in training set)
            cats_tr = _change_categories(y_tr, X_tr["rate_now"].fillna(X_tr["rate_l1"])).to_numpy(dtype=int)
            clim = np.bincount(cats_tr, minlength=5).astype(float)
            clim = clim / max(clim.sum(), 1.0)
            probs_map["climatology"].append(np.tile(clim, (len(X_te), 1)))

            # Random-walk point mass at category 2 (no rate change)
            rw_p = np.zeros((len(X_te), 5), dtype=float)
            rw_p[:, 2] = 1.0
            probs_map["rw_point"].append(rw_p)

            for link_name, link in (("ordered_logit", "logit"), ("ordered_probit", "probit")):
                m = OrderedForecaster(link=link, val_frac=float(cfg_t1.get("val_frac", 0.2)))
                m.fit(X_tr, y_tr)
                probs_map[link_name].append(_predict_full_5probs(m, X_tr, y_tr, X_te))

        yc = np.concatenate(y_cats)
        rps_series = {k: _rps_5cat(np.vstack(v), yc) for k, v in probs_map.items()}
        brier_series = {k: _brier_5cat(np.vstack(v), yc) for k, v in probs_map.items()}

        h_rps = {"n_oos": int(len(yc))}
        mean_rps_rw = float(np.mean(rps_series["rw_point"]))
        mean_rps_clim = float(np.mean(rps_series["climatology"]))
        h_rps["rw_point_mean_rps"] = mean_rps_rw
        h_rps["climatology_mean_rps"] = mean_rps_clim

        for mname in ("ordered_logit", "ordered_probit"):
            mr = float(np.mean(rps_series[mname]))
            mb = float(np.mean(brier_series[mname]))
            stat_rw, p_rw = dm_test(rps_series[mname], rps_series["rw_point"], h=h)
            stat_cl, p_cl = dm_test(rps_series[mname], rps_series["climatology"], h=h)
            h_rps[mname] = {
                "mean_rps": mr,
                "mean_brier": mb,
                "rps_skill_vs_rw_point": float(1.0 - mr / max(mean_rps_rw, 1e-12)),
                "rps_skill_vs_climatology": float(1.0 - mr / max(mean_rps_clim, 1e-12)),
                "dm_rps_vs_rw_stat": float(stat_rw),
                "dm_rps_vs_rw_p": float(p_rw),
                "dm_rps_vs_clim_stat": float(stat_cl),
                "dm_rps_vs_clim_p": float(p_cl),
            }
        out["rps"][str(h)] = h_rps

        # Joint MCS across RW + 4 Tier-I + 7 Tier-II models (12 total candidates)
        losses_dict: dict[str, pd.Series] = {}
        for name in ("taylor_rule", "forward_linear", "ordered_logit", "ordered_probit"):
            r = run_walk_forward(
                panel,
                h,
                nbp_features,
                nbp_t1_factory(name, cfg_t1),
                min_train=wf["min_train"],
                embargo=wf["embargo"],
                step=wf["step"],
                seed=cfg_t1["seed"],
                model_name=name,
                target=spec,
                series_id="nbp_rate",
                causal_check=False,
            )
            f = r["frame"]
            losses_dict[name] = (f["y_true"] - f["y_pred"]) ** 2
            if "random_walk" not in losses_dict:
                losses_dict["random_walk"] = (f["y_true"] - f["price"]) ** 2

        for name in ("var", "bvar", "svar", "expectations_comm", "random_forest", "gradient_boosting", "rpp_nlp"):
            r = run_walk_forward(
                panel,
                h,
                nbp_tier2_features,
                nbp_t2_factory(name, cfg_t2, horizon=h),
                min_train=wf["min_train"],
                embargo=wf["embargo"],
                step=wf["step"],
                seed=cfg_t2["seed"],
                model_name=name,
                target=spec,
                series_id="nbp_rate",
                causal_check=False,
            )
            f = r["frame"]
            losses_dict[name] = (f["y_true"] - f["y_pred"]) ** 2

        common_idx = None
        for s in losses_dict.values():
            s_ok = s.dropna().index
            common_idx = s_ok if common_idx is None else common_idx.intersection(s_ok)
        aligned_losses = {k: v.reindex(common_idx).to_numpy() for k, v in losses_dict.items()}
        mcs_res = mcs(aligned_losses, alpha=0.10, n_bootstrap=2000, h=h, seed=42)
        out["mcs_11_models"][str(h)] = {
            "n_common_months": int(len(common_idx)),
            "confidence_set_alpha_0_10": mcs_res["confidence_set"],
            "eliminated": [k for k in aligned_losses if k not in mcs_res["confidence_set"]],
            "elimination_p": mcs_res["elimination_p"],
            "mean_mse": mcs_res["mean_loss"],
        }

    return out


def main() -> None:
    print("Running interval tests (Kupiec / Christoffersen / Winkler)...")
    interval_res = run_interval_tests()
    print("Running Sharpe & MaxDD bootstrap / DSR tests...")
    sharpe_res = run_sharpe_tests()
    print("Running NBP RPS & 11-model joint MCS...")
    nbp_res = run_nbp_rps_and_mcs()

    payload = {
        "interval_tests": interval_res,
        "sharpe_and_drawdown_tests": sharpe_res,
        "nbp_probabilistic_and_mcs": nbp_res,
    }
    json_path = RESULTS / "extra_stat_tests.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary Markdown
    lines = ["# Formal Supplementary Statistical Verification Results", ""]
    lines.append("## 1. TSFM Raw p10-p90 Kupiec (1995) Unconditional Coverage Tests (N=300)")
    lines.append("| Model | h | Emp. Coverage | Width (% price) | LR_uc | p_uc |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for m, hm in interval_res["tsfm_kupiec"].items():
        for h, d in hm.items():
            lines.append(
                f"| {m} | {h} | {100*d['emp_coverage']:.1f}% | {d['median_width_pct']:.2f}% | "
                f"{d['lr_uc']:.2f} | {d['p_uc']:.4g} |"
            )

    lines += ["", "## 2. Split-Conformal (80% & 95%) Kupiec, Christoffersen (non-overlapping) & Winkler"]
    lines.append("| h | Model | Nom. | Emp. Cov (all) | Winkler | Non-ov. Cov | LR_uc (p) | LR_ind (p) | LR_cc (p) |")
    lines.append("|---:|---|---|---:|---:|---:|---|---|---|")
    for h, mm in interval_res["split_conformal"].items():
        for m, nm in mm.items():
            for nom, d in nm.items():
                lines.append(
                    f"| {h} | {m} | {nom} | {100*d['emp_coverage']:.2f}% | {d['winkler_score']:.4f} | "
                    f"{100*d['nonoverlap_emp_cov']:.1f}% | {d['nonoverlap_lr_uc']:.2f} ({d['nonoverlap_p_uc']:.3f}) | "
                    f"{d['nonoverlap_lr_ind']:.2f} ({d['nonoverlap_p_ind']:.3f}) | "
                    f"{d['nonoverlap_lr_cc']:.2f} ({d['nonoverlap_p_cc']:.3f}) |"
                )

    lines += ["", "## 3. Sharpe Ratio (Ledoit-Wolf 2008, DSR 2014) & MaxDD Bootstrap Tests"]
    lines.append("| Stream / Period | Pair | SR Strat | SR Bench | LW p (2-sided) | DSR | MaxDD Strat | MaxDD Bench | MaxDD Improve p |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for h, pairs in sharpe_res["btc_vol_targeting_20bps"].items():
        for pname in ("har_rv_vs_bh", "garch_vs_bh"):
            d = pairs[pname]
            lines.append(
                f"| BTC main h={h} | {pname} | {d['sharpe_strategy']:.3f} | {d['sharpe_benchmark']:.3f} | "
                f"{d['lw_p_two_sided']:.4f} | {d['dsr_info']['dsr']:.4f} | "
                f"{100*d['maxdd_strategy']:.1f}% | {100*d['maxdd_benchmark']:.1f}% | {d['maxdd_improve_p_onesided']:.4f} |"
            )
    for per, pairs in sharpe_res["paper4_nasman_20bps"].items():
        for pname, d in pairs.items():
            lines.append(
                f"| Paper 4 ({per}) | {pname} | {d['sharpe_strategy']:.3f} | {d['sharpe_benchmark']:.3f} | "
                f"{d['lw_p_two_sided']:.4f} | {d['dsr_info']['dsr']:.4f} | "
                f"{100*d['maxdd_strategy']:.1f}% | {100*d['maxdd_benchmark']:.1f}% | {d['maxdd_improve_p_onesided']:.4f} |"
            )

    lines += ["", "## 4. NBP Reference Rate Ranked Probability Score (Epstein 1969) & 11-Model MCS"]
    lines.append("| h (m) | Model | Mean RPS | RPS Skill vs RW | DM-p vs RW | RPS Skill vs Clim. | DM-p vs Clim. |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for h, d in nbp_res["rps"].items():
        for m in ("ordered_logit", "ordered_probit"):
            md = d[m]
            lines.append(
                f"| {h} | {m} | {md['mean_rps']:.5f} | {100*md['rps_skill_vs_rw_point']:+.2f}% | "
                f"{md['dm_rps_vs_rw_p']:.4f} | {100*md['rps_skill_vs_climatology']:+.2f}% | {md['dm_rps_vs_clim_p']:.4f} |"
            )
    lines.append("")
    for h, d in nbp_res["mcs_11_models"].items():
        lines.append(
            f"- **NBP MCS (h={h}m, N={d['n_common_months']}):** in MCS(0.10) = `{d['confidence_set_alpha_0_10']}`; "
            f"eliminated = `{d['eliminated']}`"
        )

    md_path = RESULTS / "extra_stat_tests.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
