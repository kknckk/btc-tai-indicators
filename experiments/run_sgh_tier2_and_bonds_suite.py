"""Unified runner for:
1. Tier-II log-return verification on the 5 remaining public markets (`gold`, `wheat`, `oil`,
   `eurpln`, `usdpln`), merged with cached Tier-I predictions into joint (Tier I + Tier II + RW)
   Model Confidence Sets `MCS(0.10)`, Clark-West (2007) nested tests, DM-HLN, and 20 bps Sharpe.
2. Polish SPW Sovereign Yield Curve (`2Y, 5Y, 7Y, 10Y`, official Ministry of Finance `dane.gov.pl`
   dataset 1434, `2001-2026`): full 11-model Tier-I + Tier-II evaluation + joint 12-candidate
   `MCS(0.10)` on the canonical Diebold & Li (2006) monthly horizon grid (`h = 1, 3, 12` months),
   complementing the daily `sgh_bonds_pl_tier{1,2}.{json,md}` runs.

Supports parallel shards via `--only gold,wheat,oil` / `--only eurpln,usdpln` / `--only bonds_monthly`
and final aggregation via `--merge`.
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd
import torch

from evaluation.dm_test import dm_test
from evaluation.mcs import mcs
from evaluation.preds_io import save_pred_frames
from evaluation.targets import TargetSpec
from evaluation.walk_forward import run_walk_forward
from experiments.config import ROOT
from experiments.run_sgh_verified_suite import (
    CLEAN_PREDS,
    HORIZONS,
    RESULTS,
    _run_wf_model,
    clark_west_vs_rw,
    compute_series_mcs,
    evaluate_frame_logret,
    merge_parts as merge_v1_parts,
    save_part as save_v1_part,
)
from experiments.sgh.bonds_panel import (
    BOND_COLS,
    bonds_features,
    bonds_tier2_features,
    build_bonds_tier2_daily_panel,
)
from experiments.sgh.eurpln_panel import (
    PRICE_COL as EUR_COL,
    build_eurpln_daily_panel,
    eurpln_tier2_features,
)
from experiments.sgh.gold_panel import (
    PRICE_COL as GOLD_COL,
    build_gold_daily_panel,
    gold_tier2_features,
)
from experiments.sgh.oil_panel import (
    PRICE_COL as OIL_COL,
    build_oil_daily_panel,
    oil_tier2_features,
)
from experiments.sgh.tier1_bonds import model_factory as bonds_t1_factory
from experiments.sgh.tier2_bonds import model_factory as bonds_t2_factory
from experiments.sgh.tier2_eurpln import model_factory as fx_t2_factory
from experiments.sgh.tier2_gold import model_factory as gold_t2_factory
from experiments.sgh.tier2_oil import model_factory as oil_t2_factory
from experiments.sgh.tier2_wheat import model_factory as wheat_t2_factory
from experiments.sgh.usdpln_panel import (
    PRICE_COL as USD_COL,
    build_usdpln_daily_panel,
    usdpln_tier2_features,
)
from experiments.sgh.wheat_panel import (
    PRICE_COL as WHEAT_COL,
    build_wheat_daily_panel,
    wheat_tier2_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sgh_tier2_and_bonds")

T2_TARGETS = ("gold", "wheat", "oil", "eurpln", "usdpln", "bonds_monthly")


def _load_cached_tier1(sid: str, h: int, t1_models: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for m in t1_models:
        fp = CLEAN_PREDS / f"sgh_{sid}_tier1__{m}_h{h}.parquet"
        if fp.is_file():
            out[m] = pd.read_parquet(fp)
    return out


def run_target(sid: str) -> None:
    CLEAN_PREDS.mkdir(parents=True, exist_ok=True)

    if sid == "gold":
        panel = build_gold_daily_panel(use_cache_only=True)
        cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "timegpt": {"prefer_nixtla": False, "ets_trend_grid": ["add", None], "min_hist": 80},
            "var_lstm": {
                "p_grid": [1, 2, 3],
                "ridge_alpha": 1.0,
                "lstm": {"window_grid": [21], "hidden_grid": [24], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
            },
            "tvp_var": {"p_grid": [1, 2, 3], "halflife_grid": [21, 63, 126], "alpha": 1.0},
        }
        frames_all = {h: _load_cached_tier1("gold", h, ("garch", "xgboost", "lstm")) for h in HORIZONS}
        for h in HORIZONS:
            t2_h: dict[str, pd.DataFrame] = {}
            for m in ("timegpt", "var_lstm", "tvp_var"):
                fac = gold_t2_factory(m, cfg, horizon=h, price_col=GOLD_COL)
                df = _run_wf_model(panel, GOLD_COL, h, gold_tier2_features, fac, 504, 126, "gold_t2", m)
                t2_h[m] = df
                frames_all[h][m] = df
            save_pred_frames(t2_h, CLEAN_PREDS, "sgh_gold_tier2", h)
        save_v1_part(
            "gold",
            {
                "n_panel": int(len(panel)),
                "span": f"{panel.index[0].date()} -> {panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in frames_all[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(frames_all),
            },
        )
        return

    if sid == "wheat":
        panel = build_wheat_daily_panel(use_cache_only=True)
        cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "sarima_lstm": {
                "order_grid": [[1, 0, 1], [1, 0, 0]],
                "ridge_alpha": 1.0,
                "lstm": {"window_grid": [21], "hidden_grid": [24], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
            },
            "fedformer": {"window": 42, "d_model": 32, "nhead": 2, "num_layers": 1, "n_freq": 4, "max_epochs": 25, "patience": 5},
            "gwrfr": {"bandwidth_grid": [21.0, 63.0], "n_estimators_grid": [100], "max_depth_grid": [4, 8]},
        }
        frames_all = {h: _load_cached_tier1("wheat", h, ("arima", "xgboost", "lstm")) for h in HORIZONS}
        for h in HORIZONS:
            t2_h = {}
            for m in ("sarima_lstm", "fedformer", "gwrfr"):
                fac = wheat_t2_factory(m, cfg, horizon=h, price_col=WHEAT_COL)
                df = _run_wf_model(panel, WHEAT_COL, h, wheat_tier2_features, fac, 504, 126, "wheat_t2", m)
                t2_h[m] = df
                frames_all[h][m] = df
            save_pred_frames(t2_h, CLEAN_PREDS, "sgh_wheat_tier2", h)
        save_v1_part(
            "wheat",
            {
                "n_panel": int(len(panel)),
                "span": f"{panel.index[0].date()} -> {panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in frames_all[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(frames_all),
            },
        )
        return

    if sid == "oil":
        panel = build_oil_daily_panel(use_cache_only=True)
        cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "emd": {"ridge_alpha_grid": [0.1, 1.0, 10.0]},
            "lstm_svr": {"window_grid": [21], "hidden_grid": [24], "lr_grid": [0.001], "svr_c_grid": [1.0], "svr_gamma_grid": ["scale"], "max_epochs": 25, "patience": 5},
            "xgboost": {"n_estimators": 200, "max_depth_grid": [3, 5], "learning_rate_grid": [0.05], "early_stopping_rounds": 20, "n_jobs": 1},
            "garch_midas": {"k_grid": [3, 6], "theta1_grid": [1.0], "theta2_grid": [5.0], "mean_lags_grid": [0, 1], "dist_grid": ["normal", "t"]},
            "stacking": {"ridge_alpha": 1.0},
            "sparse_ae": {"window": 42, "hidden": 32, "latent": 8, "lr": 0.001, "max_epochs": 25, "patience": 5, "sparsity_weight": 0.01},
        }
        frames_all = {h: _load_cached_tier1("oil", h, ("garch_midas", "xgboost", "lstm_svr")) for h in HORIZONS}
        for h in HORIZONS:
            t2_h = {}
            for m in ("emd", "stacking", "sparse_ae"):
                fac = oil_t2_factory(m, cfg, horizon=h, price_col=OIL_COL, returns=panel["logret_1"])
                df = _run_wf_model(panel, OIL_COL, h, oil_tier2_features, fac, 504, 126, "oil_t2", m)
                t2_h[m] = df
                frames_all[h][m] = df
            save_pred_frames(t2_h, CLEAN_PREDS, "sgh_oil_tier2", h)
        save_v1_part(
            "oil",
            {
                "n_panel": int(len(panel)),
                "span": f"{panel.index[0].date()} -> {panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in frames_all[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(frames_all),
            },
        )
        return

    if sid in ("eurpln", "usdpln"):
        panel_fn, feat_fn, p_col = (
            (build_eurpln_daily_panel, eurpln_tier2_features, EUR_COL)
            if sid == "eurpln"
            else (build_usdpln_daily_panel, usdpln_tier2_features, USD_COL)
        )
        panel = panel_fn(use_cache_only=True)
        cfg = {
            "seed": 42,
            "val_frac": 0.2,
            "vmd_cnn_bilstm": {"window": 42, "hidden": 24, "conv_channels": 16, "kernel": 3, "lr": 0.001, "max_epochs": 25, "patience": 5},
            "anomaly_transformer": {"window": 42, "d_model": 24, "nhead": 2, "num_layers": 1, "dropout": 0.1, "lr": 0.001, "max_epochs": 25, "patience": 5, "if_estimators": 80},
            "tft": {"window": 42, "hidden": 24, "nhead": 2, "dropout": 0.1, "lr": 0.001, "max_epochs": 25, "patience": 5},
        }
        frames_all = {h: _load_cached_tier1(sid, h, ("patchtst", "stacking", "pso_lstm")) for h in HORIZONS}
        for h in HORIZONS:
            t2_h = {}
            for m in ("vmd_cnn_bilstm", "anomaly_transformer", "tft"):
                fac = fx_t2_factory(m, cfg, horizon=h, price_col=p_col)
                df = _run_wf_model(panel, p_col, h, feat_fn, fac, 504, 180, f"{sid}_t2", m)
                t2_h[m] = df
                frames_all[h][m] = df
            save_pred_frames(t2_h, CLEAN_PREDS, f"sgh_{sid}_tier2", h)
        save_v1_part(
            sid,
            {
                "n_panel": int(len(panel)),
                "span": f"{panel.index[0].date()} -> {panel.index[-1].date()}",
                "horizons": {str(h): {m: evaluate_frame_logret(df, h) for m, df in frames_all[h].items()} for h in HORIZONS},
                "mcs": compute_series_mcs(frames_all),
            },
        )
        return

    if sid == "bonds_monthly":
        # Resample causal daily SPW curve + macro to month-end (`ME`) matching Diebold & Li (2006)
        dpanel = build_bonds_tier2_daily_panel(use_cache_only=True)
        mpanel = dpanel.resample("ME").last().dropna(subset=list(BOND_COLS))
        mpanel["logret_1"] = mpanel["bond_pl_10y"].diff() / 100.0

        cfg_m = {
            "seed": 42,
            "val_frac": 0.2,
            "ns_lambda": 0.07,
            "var": {"p": [1, 2, 3], "p_bvar": [1, 2, 3], "p_varx": [1, 2, 3], "alpha": [0.1, 1.0, 10.0, 100.0]},
            "ridge": {"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
            "pca": {"n_components": 3},
            "afns": {"lambda": [0.04, 0.06, 0.08, 0.10], "p": [1, 2]},
            "pca_lstm": {"window_grid": [6, 12], "hidden_grid": [8, 16], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
            "lstm": {"window_grid": [6, 12], "hidden_grid": [16], "lr_grid": [0.001], "max_epochs": 25, "patience": 5},
        }
        t1_models = ("nelson_siegel", "svensson", "diebold_li")
        t2_models = ("pca_curve", "var", "bvar", "varx", "macro_finance", "afns", "pca_lstm", "lstm")
        m_horizons = (1, 3, 12)

        def feat_t2(p: pd.DataFrame) -> pd.DataFrame:
            return bonds_tier2_features(p, ns_lambda=0.07)

        bonds_out: dict = {
            "span": f"{mpanel.index[0].date()} -> {mpanel.index[-1].date()}",
            "n_months": int(len(mpanel)),
            "tenors": {},
        }
        for tenor in BOND_COLS:
            bonds_out["tenors"][tenor] = {"horizons": {}, "mcs": {}}
            for h in m_horizons:
                spec = TargetSpec(kind="level", price_col=tenor, horizon=h, unit="month", naive_window=1)
                fmap: dict[str, pd.DataFrame] = {}
                h_metrics: dict[str, dict] = {}
                for m in t1_models:
                    r = run_walk_forward(
                        mpanel, h, bonds_features, bonds_t1_factory(m, cfg_m, horizon=h, target_col=tenor),
                        min_train=72, embargo=0, step=6, seed=42, target=spec, series_id=f"bonds_m/{tenor}", model_name=m, causal_check=False
                    )
                    fmap[m] = r["frame"]
                for m in t2_models:
                    r = run_walk_forward(
                        mpanel, h, feat_t2, bonds_t2_factory(m, cfg_m, horizon=h, target_col=tenor),
                        min_train=72, embargo=0, step=6, seed=42, target=spec, series_id=f"bonds_m/{tenor}", model_name=m, causal_check=False
                    )
                    fmap[m] = r["frame"]

                common = None
                for df in fmap.values():
                    ok = df.dropna(subset=["y_true", "y_pred", "price"]).index
                    common = ok if common is None else common.intersection(ok)
                assert common is not None and len(common) >= 20
                y_ref = fmap["diebold_li"].loc[common, "y_true"].to_numpy(dtype=float)
                p_ref = fmap["diebold_li"].loc[common, "price"].to_numpy(dtype=float)
                dy_true = y_ref - p_ref
                rw_loss = dy_true**2
                losses = {"random_walk": rw_loss}
                for m, df in fmap.items():
                    yh = df.loc[common, "y_pred"].to_numpy(dtype=float)
                    dy_hat = yh - p_ref
                    se = (y_ref - yh) ** 2
                    losses[m] = se
                    rmse = float((se.mean()) ** 0.5)
                    skill_rw = float(1.0 - se.mean() / rw_loss.mean()) if rw_loss.mean() > 0 else 0.0
                    _, dmp = dm_test(se, rw_loss, h=h)
                    cwt, cwp = clark_west_vs_rw(dy_true, dy_hat, h=h)
                    da = float(((dy_hat > 0) == (dy_true > 0)).mean())
                    h_metrics[m] = {
                        "n_obs": int(len(common)),
                        "rmse_pp": rmse,
                        "skill_vs_rw": skill_rw,
                        "dir_acc_chg": da,
                        "dm_p_vs_rw": float(dmp),
                        "cw_t": float(cwt),
                        "cw_p": float(cwp),
                    }
                mcs_res = mcs(losses, alpha=0.10, n_bootstrap=1500, h=h, seed=42)
                bonds_out["tenors"][tenor]["horizons"][str(h)] = h_metrics
                bonds_out["tenors"][tenor]["mcs"][str(h)] = {
                    "n_common": int(len(common)),
                    "mcs_set": mcs_res["confidence_set"],
                    "eliminated": [k for k in losses if k not in mcs_res["confidence_set"]],
                }

        (RESULTS / "sgh_bonds_pl_monthly_mcs.json").write_text(
            json.dumps(bonds_out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        lines = [
            f"# Polish SPW Sovereign Yield Curve (2/5/7/10Y) — 11-Model Diebold-Li Monthly Verification ({bonds_out['span']}, N={bonds_out['n_months']}m)",
            "",
            "| Tenor | h (m) | Model | RMSE (pp) | Skill vs RW | Dir. Acc. (Δy) | DM-p vs RW | CW t (p) | In MCS(0.10)? |",
            "|---|---:|---|---:|---:|---:|---:|---|---|",
        ]
        for tenor, tblk in bonds_out["tenors"].items():
            short = tenor.replace("bond_pl_", "").upper()
            for hs, mdict in tblk["horizons"].items():
                mset = set(tblk["mcs"][hs]["mcs_set"])
                for m, st in mdict.items():
                    in_m = "TAK" if m in mset else "**NIE**"
                    lines.append(
                        f"| {short} | {hs} | {m} | {st['rmse_pp']:.4f} | {st['skill_vs_rw']:+.4f} | "
                        f"{100*st['dir_acc_chg']:.1f}% | {st['dm_p_vs_rw']:.3f} | "
                        f"{st['cw_t']:.2f} ({st['cw_p']:.3f}) | {in_m} |"
                    )
            lines.append("")
            for hs, mblk in tblk["mcs"].items():
                lines.append(
                    f"- **{short} MCS (h={hs}m, N={mblk['n_common']}):** w zbiorze = `{mblk['mcs_set']}`; wyeliminowane = `{mblk['eliminated']}`"
                )
            lines.append("")
        (RESULTS / "sgh_bonds_pl_monthly_mcs.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Saved results/sgh_bonds_pl_monthly_mcs.{json,md}")
        return

    raise ValueError(f"Unknown target: {sid}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.merge:
        merge_v1_parts()
        return

    targets = [x.strip() for x in args.only.split(",")] if args.only else list(T2_TARGETS)
    for sid in targets:
        logger.info("=== Running Tier-II / Bonds target: %s ===", sid)
        run_target(sid)
    merge_v1_parts()


if __name__ == "__main__":
    main()
