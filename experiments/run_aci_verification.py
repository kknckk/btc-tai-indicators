"""Formal verification of Adaptive Conformal Inference (ACI, Gibbs & Candes 2021)
and Volatility-Scaled ACI (HAR-RV / GJR-GARCH normalized + ACI) vs unweighted
expanding Split-Conformal on BTC/USD walk-forward OOS forecasts (N=4,787 days).

Evaluates Kupiec (1995) LR_uc, Christoffersen (1998) LR_ind & LR_cc (on non-overlapping
h-step subsamples), median width, and Winkler (1972) interval score.
Writes `results/aci_verification.json` and `results/aci_verification.md`.
"""
from __future__ import annotations

import json
import pandas as pd

from evaluation.calibration import calibrate_frame_aci, calibrate_frame_point
from experiments.config import ROOT
from experiments.run_extra_stat_tests import christoffersen_test, winkler_score

RESULTS = ROOT / "results"


def _eval_cal(cal_df: pd.DataFrame, alpha: float, h: int, summ) -> dict:
    m = cal_df["lo"].notna() & cal_df["hi"].notna() & cal_df["y_true"].notna()
    sub = cal_df.loc[m]
    cc_all = christoffersen_test(sub["covered"].to_numpy(), 1.0 - alpha)
    thin = sub.iloc[::h]
    cc_thin = christoffersen_test(thin["covered"].to_numpy(), 1.0 - alpha)
    ws = winkler_score(
        sub["y_true"].to_numpy(),
        sub["lo"].to_numpy(),
        sub["hi"].to_numpy(),
        alpha=alpha,
    )
    return {
        "n_eval": int(cc_all["n"]),
        "emp_cov_all": float(cc_all["emp_coverage"]),
        "median_width": float(summ.median_width),
        "winkler": float(ws),
        "nonov_n": int(cc_thin["n"]),
        "nonov_cov": float(cc_thin["emp_coverage"]),
        "lr_uc": float(cc_thin["lr_uc"]),
        "p_uc": float(cc_thin["p_uc"]),
        "lr_ind": float(cc_thin["lr_ind"]),
        "p_ind": float(cc_thin["p_ind"]),
        "lr_cc": float(cc_thin["lr_cc"]),
        "p_cc": float(cc_thin["p_cc"]),
    }


def main() -> None:
    out: dict = {"horizons": {}}
    lines = [
        "# Adaptive Conformal Inference (ACI) & Volatility-Scaled ACI — BTC OOS Verification",
        "",
        "| h | Model | Method | Nom. | Emp. Cov | Med. Width | Winkler | Non-ov Cov | LR_uc (p) | LR_ind (p) | LR_cc (p) |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]

    for h in (1, 7, 30):
        out["horizons"][str(h)] = {}
        # Load GJR-GARCH var_pred so XGBoost can also use GJR-GARCH volatility scaling
        garch_df = pd.read_parquet(RESULTS / "preds" / f"garch_h{h}.parquet")
        har_df = pd.read_parquet(RESULTS / "preds" / f"har_rv_h{h}.parquet")
        xgb_df = pd.read_parquet(RESULTS / "preds" / f"xgboost_h{h}.parquet")
        xgb_garch = xgb_df.copy()
        xgb_garch["var_pred"] = garch_df["var_pred"].reindex(xgb_garch.index)

        gamma = 0.02 if h == 1 else (0.025 if h == 7 else 0.03)
        for mname, df in (("har_rv", har_df), ("garch", garch_df), ("xgboost", xgb_garch)):
            out["horizons"][str(h)][mname] = {}
            for alpha, nom_lbl in ((0.20, "80%"), (0.05, "95%")):
                c_split, s_split = calibrate_frame_point(df, alpha=alpha, min_cal=30)
                c_aci, s_aci = calibrate_frame_aci(
                    df, alpha=alpha, gamma=gamma, h=h, cal_window=252, min_cal=30, vol_scaled=False
                )
                c_vaci, s_vaci = calibrate_frame_aci(
                    df, alpha=alpha, gamma=gamma, h=h, cal_window=252, min_cal=30, vol_scaled=True
                )
                methods = {
                    "split_expanding": _eval_cal(c_split, alpha, h, s_split),
                    "aci_unweighted": _eval_cal(c_aci, alpha, h, s_aci),
                    "aci_vol_scaled": _eval_cal(c_vaci, alpha, h, s_vaci),
                }
                out["horizons"][str(h)][mname][nom_lbl] = methods
                for meth_k, st in methods.items():
                    lines.append(
                        f"| {h} | {mname} | {meth_k} | {nom_lbl} | {100*st['emp_cov_all']:.2f}% | "
                        f"{st['median_width']:.4f} | {st['winkler']:.4f} | {100*st['nonov_cov']:.1f}% | "
                        f"{st['lr_uc']:.2f} ({st['p_uc']:.3f}) | {st['lr_ind']:.2f} ({st['p_ind']:.3f}) | "
                        f"{st['lr_cc']:.2f} ({st['p_cc']:.3f}) |"
                    )

    (RESULTS / "aci_verification.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (RESULTS / "aci_verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote results/aci_verification.{json,md}")


if __name__ == "__main__":
    main()
