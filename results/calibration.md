# Conformal calibration — BTC OOS intervals

Panel 2009-01-03 → 2026-06-12. Calibration scores use only OOS rows **before** each forecast origin (expanding window, min_cal=30). Commit `4ef1004`.

Methods: **split-conformal** (symmetric residual bands on point forecasts) for walk-forward baselines; **CQR** on nominal p10–p90 TSFM intervals.

Acceptance band for nominal 80%: empirical coverage **78–82%** per horizon.

## TSFM — nominal p10–p90 before conformal (committed runs)

| model | h | emp. coverage | median width (% of price) |
|---|---|---|---|
| TimesFM | 1 | 59.0% | 4.78% |
| TimesFM | 7 | 54.3% | 10.95% |
| TimesFM | 30 | 48.7% | 24.75% |
| Chronos-Bolt | 1 | 86.7% | 8.12% |
| Chronos-Bolt | 7 | 79.7% | 17.84% |
| Chronos-Bolt | 30 | 77.0% | 38.13% |

TimesFM bands are too narrow (under ~80%); Chronos h=7 can be too wide (~100% on small origin counts). Rolling **CQR** below retargets the same quantiles to a chosen nominal level.

## Horizon h=1 (log-return targets)

| model | level | emp. coverage | median width | RW width | width / RW | n_eval |
|---|---|---|---|---|---|---|
| naive | 80% | 84.1% | 0.08476 | 0.08476 | 1.00× | 4757 |
| naive | 95% | 97.1% | 0.18820 | 0.18820 | 1.00× | 4757 |
| xgboost | 80% | 84.5% | 0.08519 | 0.08476 | 1.01× | 4757 |
| xgboost | 95% | 97.2% | 0.18429 | 0.18820 | 0.98× | 4757 |

*XGBoost coverage–width near 80% nominal:* cov=84.5%, width=0.08519

## Horizon h=7 (log-return targets)

| model | level | emp. coverage | median width | RW width | width / RW | n_eval |
|---|---|---|---|---|---|---|
| naive | 80% | 85.6% | 0.26453 | 0.26453 | 1.00× | 4745 |
| naive | 95% | 97.2% | 0.47563 | 0.47563 | 1.00× | 4745 |
| xgboost | 80% | 85.7% | 0.25814 | 0.26453 | 0.98× | 4745 |
| xgboost | 95% | 97.3% | 0.46202 | 0.47563 | 0.97× | 4745 |

*XGBoost coverage–width near 80% nominal:* cov=85.7%, width=0.25814

## Horizon h=30 (log-return targets)

| model | level | emp. coverage | median width | RW width | width / RW | n_eval |
|---|---|---|---|---|---|---|
| naive | 80% | 84.2% | 0.57632 | 0.57632 | 1.00× | 4699 |
| naive | 95% | 97.0% | 1.02214 | 1.02214 | 1.00× | 4699 |
| xgboost | 80% | 89.0% | 0.70558 | 0.57632 | 1.22× | 4699 |
| xgboost | 95% | 97.2% | 1.21063 | 1.02214 | 1.18× | 4699 |

*XGBoost coverage–width near 80% nominal:* cov=89.0%, width=0.70558

## Notes

- Walk-forward frames from `results/preds/` when present; otherwise a fresh `run_walk_forward` (use `--max-folds` for a quick smoke run).
- TSFM block uses `--tsfm-stub` by default (fast, tests pipeline); pass `--tsfm-real` to load TimesFM when installed.
- RW width benchmark: symmetric conformal interval around a **zero** log-return (or |y| score on past OOS) at the same nominal level.
