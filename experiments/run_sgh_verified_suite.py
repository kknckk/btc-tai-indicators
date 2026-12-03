"""Unified, unit-consistent verification suite for:
- 6 public market series on log-returns (WIG20 Tier I & II, Gold Tier I,
  Wheat Tier I, WTI Oil Tier I with 2020-04-20 fix, EUR/PLN Tier I, USD/PLN Tier I)
- SGH Bitcoin Tier I & II on log-returns (BiLSTM, XGBoost, LSTM, TFT, SVM, HellFormer)

Supports parallel shard execution via `--only wig20,gold` and final aggregation via `--merge`.
Writes `results/sgh_verified_suite.json` and `results/sgh_verified_suite.md`.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from evaluation.dm_test import dm_test
from evaluation.mcs import mcs
from evaluation.preds_io import save_pred_frames
from evaluation.targets import TargetSpec
from evaluation.walk_forward import run_walk_forward, sign_position
from experiments.config import ROOT
from experiments.sgh.bitcoin_panel import (
    PRICE_COL as BTC_COL,
    bitcoin_features,
    build_bitcoin_daily_panel,
)
from experiments.sgh.eurpln_panel import (
    PRICE_COL as EUR_COL,
    build_eurpln_daily_panel,
    eurpln_features,
)
from experiments.sgh.gold_panel import (
    PRICE_COL as GOLD_COL,
    build_gold_daily_panel,
    gold_features,
)
from experiments.sgh.oil_panel import (
    PRICE_COL as OIL_COL,
    build_oil_daily_panel,
    oil_features,
)
from experiments.sgh.tier1_bitcoin import model_factory as btc_t1_factory
from experiments.sgh.tier1_eurpln import model_factory as fx_t1_factory
from experiments.sgh.tier1_gold import model_factory as gold_t1_factory
from experiments.sgh.tier1_oil import model_factory as oil_t1_factory
from experiments.sgh.tier1_wheat import model_factory as wheat_t1_factory
from experiments.sgh.tier1_wig20 import model_factory as wig20_t1_factory
from experiments.sgh.tier2_bitcoin import model_factory as btc_t2_factory
from experiments.sgh.usdpln_panel import (
    PRICE_COL as USD_COL,
    build_usdpln_daily_panel,
    usdpln_features,
)
from experiments.sgh.wheat_panel import (
    PRICE_COL as WHEAT_COL,
    build_wheat_daily_panel,
    wheat_features,
)
from experiments.sgh.wig20_panel import (
    PRICE_COL as WIG_COL,
    build_wig20_daily_panel,
    wig20_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sgh_verified_suite")

RESULTS = ROOT / "results"
RAW_PREDS = RESULTS / "preds_sgh"
CLEAN_PREDS = RESULTS / "preds_sgh_clean"
HORIZONS = (1, 7, 30)
ALL_SERIES = ("wig20", "gold", "wheat", "oil", "eurpln", "usdpln", "bitcoin_sgh_logret")


def clark_west_vs_rw(y_true: np.ndarray, y_pred: np.ndarray, h: int = 1) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=float)
    yh = np.asarray(y_pred, dtype=float)
    m = np.isfinite(y) & np.isfinite(yh)
    y, yh = y[m], yh[m]
    n = len(y)
    if n < 15:
        return float("nan"), float("nan")
    f = 2.0 * y * yh
    f_bar = float(np.mean(f))
    u = f - f_bar
    if np.allclose(u, 0.0):
        return 0.0, 0.5
    q = max(0, int(h) - 1)
    gamma0 = float(np.dot(u, u) / n)
    lrv = gamma0
    for k in range(1, min(q + 1, n)):
        w = 1.0 - k / (q + 1.0)
        cov_k = float(np.dot(u[k:], u[:-k]) / n)
        lrv += 2.0 * w * cov_k
    if lrv <= 1e-20:
        lrv = gamma0
    se = np.sqrt(max(lrv, 1e-20) / n)
    t_cw = float(f_bar / se)
    p_one_sided = float(1.0 - stats.norm.cdf(t_cw))
    return t_cw, p_one_sided


def evaluate_frame_logret(frame: pd.DataFrame, h: int) -> dict:
    f = frame.dropna(subset=["y_true", "y_pred"])
    y = f["y_true"].to_numpy(dtype=float)
    yh = f["y_pred"].to_numpy(dtype=float)
    err = y - yh
    mse_m = float(np.mean(err**2))
    mse_rw = float(np.mean(y**2))
    rmse = float(np.sqrt(mse_m))
    mae = float(np.mean(np.abs(err)))
    r2_oos = float(1.0 - mse_m / mse_rw) if mse_rw > 0 else float("nan")
    dir_acc = float(np.mean(np.sign(yh) == np.sign(y)))
    dm_stat, dm_p = dm_test(err**2, y**2, h=h)
    cw_t, cw_p = clark_west_vs_rw(y, yh, h=h)

    sharpe_20 = None
    maxdd_20 = None
    if "next_ret" in f.columns:
        nr = f["next_ret"].fillna(0.0).to_numpy(dtype=float)
        pos = np.sign(yh)
        dpos = np.abs(np.diff(pos, prepend=0.0))
        net_r = pos * nr - dpos * 0.0020
        sd = float(np.std(net_r, ddof=1))
        sharpe_20 = float(np.mean(net_r) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0
        eq = np.exp(np.cumsum(net_r))
        pk = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
        maxdd_20 = float(np.min(eq / pk - 1.0))

    return {
        "n_obs": int(len(f)),
        "rmse": rmse,
        "mae": mae,
        "skill_vs_rw": r2_oos,
        "dir_acc": dir_acc,
        "dm_vs_rw_stat": float(dm_stat) if np.isfinite(dm_stat) else None,
        "dm_vs_rw_p": float(dm_p) if np.isfinite(dm_p) else None,
        "cw_stat": float(cw_t) if np.isfinite(cw_t) else None,
        "cw_p_onesided": float(cw_p) if np.isfinite(cw_p) else None,
        "sharpe_20bps": sharpe_20,
        "maxdd_20bps": maxdd_20,
    }


def _recover_or_convert_level(fp: Path, convert_level: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(fp).copy()
    if convert_level:
        df["y_pred"] = np.log(
            np.maximum(df["y_pred"].astype(float), 1e-12) / np.maximum(df["price"].astype(float), 1e-12)
        )
    return df


def _run_wf_model(panel: pd.DataFrame, price_col: str, h: int, feat_fn, factory, min_train: int, step: int, series_id: str, model_name: str) -> pd.DataFrame:
    spec = TargetSpec(kind="log_return", price_col=price_col, horizon=h, unit="day", naive_window=21)
    r = run_walk_forward(
        panel,
        h,
        feat_fn,
        factory,
        min_train=min_train,
        embargo=0,
        step=step,
        position_fn=sign_position,
        costs_bps=(10, 20),
        seed=42,
        target=spec,
        series_id=series_id,
        model_name=model_name,
        causal_check=False,
    )
    return r["frame"]


def compute_series_mcs(frames_by_h: dict[int, dict[str, pd.DataFrame]]) -> dict[str, dict]:
    out = {}
    for h, fmap in frames_by_h.items():
        common = None
        for df in fmap.values():
            ok = df.dropna(subset=["y_true", "y_pred"]).index
            common = ok if common is None else common.intersection(ok)
        if common is None or len(common) < 20:
            continue
        ref_y = next(iter(fmap.values())).loc[common, "y_true"].to_numpy(dtype=float)
        losses = {"random_walk": ref_y**2}
        for m, df in fmap.items():
            yh = df.loc[common, "y_pred"].to_numpy(dtype=float)
            losses[m] = (ref_y - yh) ** 2
        res = mcs(losses, alpha=0.10, n_bootstrap=1500, h=h, seed=42)
        out[str(h)] = {
            "n_common_days": int(len(common)),
            "mcs_set": res["confidence_set"],
            "eliminated": [k for k in losses if k not in res["confidence_set"]],
            "elimination_p": res["elimination_p"],
        }
    return out


def save_part(sid: str, obj: dict) -> None:
    (RESULTS / f"sgh_part_{sid}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved part results/sgh_part_%s.json", sid)


def run_series(sid: str) -> None:
    CLEAN_PREDS.mkdir(parents=True, exist_ok=True)
    if sid == "wig20":
        # Check if already computed in partial checkpoint
        partial_p = RESULTS / "sgh_verified_suite.partial.json"
        if partial_p.exists():
            d = json.loads(partial_p.read_text())
            if "wig20" in d.get("series", {}):
                save_part("wig20", d["series"]["wig20"])
                return
        wig_panel = build_wig20_daily_panel(use_cache_only=True)
        wig_cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "garch": {"mean_lags_grid": [0, 1], "dist_grid": ["normal", "t"]},
            "egarch": {"mean_lags_grid": [0, 1], "dist_grid": ["normal", "t"]},
            "gjr_garch": {"mean_lags_grid": [0, 1], "dist_grid": ["normal", "t"]},
            "event_study": {"quantile_grid": [0.85, 0.90, 0.95]},
        }
        wig_frames = {h: {} for h in HORIZONS}
        wig_states: dict[str, dict] = {}
        for h in HORIZONS:
            for m in ("har_rv", "realized_vol", "external_factors", "stochastic_vol", "sentiment", "random_forest", "gradient_boosting"):
                fp = RAW_PREDS / f"sgh_wig20_tier2_ret_cpu__{m}_h{h}.parquet"
                if fp.is_file():
                    wig_frames[h][m] = _recover_or_convert_level(fp, convert_level=(m == "stochastic_vol"))
            for m in ("garch", "egarch", "gjr_garch", "event_study"):
                fac = wig20_t1_factory(m, wig_cfg, horizon=h, price_col=WIG_COL, returns=wig_panel["logret_1"], states=wig_states)
                wig_frames[h][m] = _run_wf_model(wig_panel, WIG_COL, h, wig20_features, fac, 504, 63, "wig20", m)
            save_pred_frames(wig_frames[h], CLEAN_PREDS, "sgh_wig20_all", h)
        save_part(
            "wig20",
            {
                "n_panel": int(len(wig_panel)),
                "span": f"{wig_panel.index[0].date()} -> {wig_panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in wig_frames[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(wig_frames),
            },
        )
        return

    if sid == "gold":
        gold_panel = build_gold_daily_panel(use_cache_only=True)
        gold_cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "garch": {"mean_lags_grid": [0, 1], "dist_grid": ["normal", "t"]},
            "lstm": {"window_grid": [21], "hidden_grid": [24], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
        }
        gold_frames = {h: {} for h in HORIZONS}
        gold_states: dict[str, dict] = {}
        for h in HORIZONS:
            fp_xgb = RAW_PREDS / f"sgh_gold_tier1_ret_cpu__xgboost_h{h}.parquet"
            if fp_xgb.is_file():
                gold_frames[h]["xgboost"] = _recover_or_convert_level(fp_xgb, convert_level=False)
            # Re-run garch cleanly with log-return validation target (fast vectorized!)
            fac_g = gold_t1_factory("garch", gold_cfg, horizon=h, price_col=GOLD_COL, returns=gold_panel["logret_1"], states=gold_states)
            gold_frames[h]["garch"] = _run_wf_model(gold_panel, GOLD_COL, h, gold_features, fac_g, 504, 84, "gold", "garch")
            # Reuse clean LSTM parquet if already computed in earlier checkpoint!
            fp_lstm = CLEAN_PREDS / f"sgh_gold_tier1__lstm_h{h}.parquet"
            if fp_lstm.is_file():
                gold_frames[h]["lstm"] = pd.read_parquet(fp_lstm)
            else:
                fac_l = gold_t1_factory("lstm", gold_cfg, horizon=h, price_col=GOLD_COL, returns=gold_panel["logret_1"], states=gold_states)
                gold_frames[h]["lstm"] = _run_wf_model(gold_panel, GOLD_COL, h, gold_features, fac_l, 504, 126, "gold", "lstm")
            save_pred_frames(gold_frames[h], CLEAN_PREDS, "sgh_gold_tier1", h)
        save_part(
            "gold",
            {
                "n_panel": int(len(gold_panel)),
                "span": f"{gold_panel.index[0].date()} -> {gold_panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in gold_frames[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(gold_frames),
            },
        )
        return

    if sid == "wheat":
        wheat_panel = build_wheat_daily_panel(use_cache_only=True)
        wheat_cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "arima": {"order_grid": [[1, 0, 1], [1, 0, 0]]},
            "lstm": {"window_grid": [21], "hidden_grid": [24], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
        }
        wheat_frames = {h: {} for h in HORIZONS}
        for h in HORIZONS:
            fp_xgb = RAW_PREDS / f"sgh_wheat_tier1_ret_cpu__xgboost_h{h}.parquet"
            if fp_xgb.is_file():
                wheat_frames[h]["xgboost"] = _recover_or_convert_level(fp_xgb, convert_level=False)
            for m in ("arima", "lstm"):
                fac = wheat_t1_factory(m, wheat_cfg, horizon=h, price_col=WHEAT_COL)
                wheat_frames[h][m] = _run_wf_model(wheat_panel, WHEAT_COL, h, wheat_features, fac, 504, 126, "wheat", m)
            save_pred_frames(wheat_frames[h], CLEAN_PREDS, "sgh_wheat_tier1", h)
        save_part(
            "wheat",
            {
                "n_panel": int(len(wheat_panel)),
                "span": f"{wheat_panel.index[0].date()} -> {wheat_panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in wheat_frames[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(wheat_frames),
            },
        )
        return

    if sid == "oil":
        oil_panel = build_oil_daily_panel(use_cache_only=True)
        oil_cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "lstm_svr": {
                "window_grid": [21],
                "hidden_grid": [24],
                "lr_grid": [0.001],
                "svr_c_grid": [1.0],
                "svr_gamma_grid": ["scale"],
                "max_epochs": 25,
                "patience": 5,
            },
            "xgboost": {"n_estimators": 200, "max_depth_grid": [3, 5], "learning_rate_grid": [0.05], "early_stopping_rounds": 20, "n_jobs": 1},
            "garch_midas": {"k_grid": [3, 6], "theta1_grid": [1.0], "theta2_grid": [5.0], "mean_lags_grid": [0, 1], "dist_grid": ["normal", "t"]},
        }
        oil_frames = {h: {} for h in HORIZONS}
        oil_states: dict[str, dict] = {}
        for h in HORIZONS:
            for m in ("lstm_svr", "xgboost", "garch_midas"):
                fac = oil_t1_factory(m, oil_cfg, horizon=h, price_col=OIL_COL, returns=oil_panel["logret_1"], states=oil_states)
                oil_frames[h][m] = _run_wf_model(oil_panel, OIL_COL, h, oil_features, fac, 504, 126, "oil", m)
            save_pred_frames(oil_frames[h], CLEAN_PREDS, "sgh_oil_tier1", h)
        save_part(
            "oil",
            {
                "n_panel": int(len(oil_panel)),
                "span": f"{oil_panel.index[0].date()} -> {oil_panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in oil_frames[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(oil_frames),
            },
        )
        return

    if sid in ("eurpln", "usdpln"):
        fx_cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "patchtst": {"window": 64, "patch_len": 16, "stride": 16, "d_model": 32, "nhead": 4, "num_layers": 2, "dim_feedforward": 64, "max_epochs": 25, "patience": 5},
            "stacking": {"ridge_alpha": 1.0, "xgb": {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05}, "gru": {"window": 32, "hidden": 24, "max_epochs": 20, "patience": 5}},
            "pso_lstm": {"n_particles": 2, "n_iters": 2, "gru": {"max_epochs": 20, "patience": 5}},
        }
        p_builder, f_fn, p_col = (
            (build_eurpln_daily_panel, eurpln_features, EUR_COL)
            if sid == "eurpln"
            else (build_usdpln_daily_panel, usdpln_features, USD_COL)
        )
        fx_panel = p_builder(use_cache_only=True)
        fx_frames = {h: {} for h in HORIZONS}
        for h in HORIZONS:
            for m in ("patchtst", "stacking", "pso_lstm"):
                cached_fp = CLEAN_PREDS / f"sgh_{sid}_tier1__{m}_h{h}.parquet"
                if m in ("stacking", "pso_lstm") and cached_fp.is_file():
                    fx_frames[h][m] = pd.read_parquet(cached_fp)
                else:
                    fac = fx_t1_factory(m, fx_cfg, horizon=h, price_col=p_col)
                    fx_frames[h][m] = _run_wf_model(fx_panel, p_col, h, f_fn, fac, 504, 180, sid, m)
            save_pred_frames(fx_frames[h], CLEAN_PREDS, f"sgh_{sid}_tier1", h)
        save_part(
            sid,
            {
                "n_panel": int(len(fx_panel)),
                "span": f"{fx_panel.index[0].date()} -> {fx_panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in fx_frames[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(fx_frames),
            },
        )
        return

    if sid == "bitcoin_sgh_logret":
        btc_panel = build_bitcoin_daily_panel()
        btc_cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "bilstm": {"window_grid": [30], "hidden_grid": [32], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
            "xgboost": {"n_estimators": 250, "max_depth_grid": [3, 5], "learning_rate_grid": [0.05], "early_stopping_rounds": 20, "n_jobs": 1},
            "lstm": {"window_grid": [30], "hidden_grid": [32], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
            "tft": {"window": 63, "hidden": 32, "nhead": 2, "dropout": 0.1, "lr": 0.001, "max_epochs": 25, "patience": 5},
            "svm": {"c_grid": [0.1, 1.0, 10.0], "epsilon": 0.01},
            "hellformer": {"window_grid": [30], "d_model": 32, "nhead": 2, "num_layers": 1, "kernel_sizes": [3, 7, 15], "lr": 0.001, "max_epochs": 25, "patience": 5},
        }
        btc_frames = {h: {} for h in HORIZONS}
        for h in HORIZONS:
            for m in ("bilstm", "xgboost"):
                fac = btc_t1_factory(m, btc_cfg, horizon=h, price_col=BTC_COL)
                btc_frames[h][m] = _run_wf_model(btc_panel, BTC_COL, h, bitcoin_features, fac, 1000, 180, "bitcoin_sgh", m)
            for m in ("lstm", "tft", "svm", "hellformer"):
                fac = btc_t2_factory(m, btc_cfg, horizon=h, price_col=BTC_COL)
                btc_frames[h][m] = _run_wf_model(btc_panel, BTC_COL, h, bitcoin_features, fac, 1000, 180, "bitcoin_sgh", m)
            save_pred_frames(btc_frames[h], CLEAN_PREDS, "sgh_bitcoin_logret", h)
        save_part(
            "bitcoin_sgh_logret",
            {
                "n_panel": int(len(btc_panel)),
                "span": f"{btc_panel.index[0].date()} -> {btc_panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in btc_frames[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(btc_frames),
            },
        )
        return

    raise ValueError(f"Unknown series: {sid}")


def merge_parts() -> None:
    suite_out: dict = {"series": {}}
    for sid in ALL_SERIES:
        fp = RESULTS / f"sgh_part_{sid}.json"
        if fp.exists():
            suite_out["series"][sid] = json.loads(fp.read_text(encoding="utf-8"))

    json_path = RESULTS / "sgh_verified_suite.json"
    json_path.write_text(json.dumps(suite_out, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Verified Log-Return Evaluation: 6 Public Market Series + SGH Bitcoin (TRD-46..59)", ""]
    for sid, sdata in suite_out["series"].items():
        lines.append(f"## {sid.upper()} ({sdata['span']}, N_panel={sdata['n_panel']})")
        lines.append("")
        lines.append("| h | Model | N_OOS | RMSE | R2_OOS vs RW | Dir. Acc. | DM-p vs RW | CW t (1s p) | Sharpe (20bp) | In MCS(0.10)? |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---|---:|---|")
        mcs_map = sdata.get("mcs", {})
        for h_str, mdict in sdata["horizons"].items():
            mset = set(mcs_map.get(h_str, {}).get("mcs_set", []))
            for m, st in mdict.items():
                in_m = "TAK" if m in mset else "**NIE**"
                cws = f"{st['cw_stat']:.2f} ({st['cw_p_onesided']:.3f})" if st["cw_stat"] is not None else "n/a"
                dmp = f"{st['dm_vs_rw_p']:.3f}" if st["dm_vs_rw_p"] is not None else "n/a"
                sr = f"{st['sharpe_20bps']:.2f}" if st["sharpe_20bps"] is not None else "n/a"
                lines.append(
                    f"| {h_str} | {m} | {st['n_obs']} | {st['rmse']:.5f} | {st['skill_vs_rw']:+.4f} | "
                    f"{100*st['dir_acc']:.1f}% | {dmp} | {cws} | {sr} | {in_m} |"
                )
        lines.append("")
        for h_str, hmcs in mcs_map.items():
            lines.append(
                f"- **MCS (h={h_str}, N={hmcs['n_common_days']}):** w zbiorze = `{hmcs['mcs_set']}`; "
                f"wyeliminowane = `{hmcs['eliminated']}`"
            )
        lines.append("")

    md_path = RESULTS / "sgh_verified_suite.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Merged %d series -> %s and %s", len(suite_out["series"]), json_path, md_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="Comma-separated subset of series")
    ap.add_argument("--merge", action="store_true", help="Merge saved sgh_part_*.json files")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.merge:
        merge_parts()
        return

    targets = [x.strip() for x in args.only.split(",")] if args.only else list(ALL_SERIES)
    for sid in targets:
        logger.info("=== Running series: %s ===", sid)
        run_series(sid)
    merge_parts()


if __name__ == "__main__":
    main()
