# TRD-34 — rentowności obligacji PL 2/5/7/10Y, tier I

Seria: `bonds_pl` · panel 2001-01-17 → 2026-10-28 (6726 dni)

Modele: Nelson–Siegel, Svensson, Diebold–Li (AR(1) na czynnikach, λ w siatce na walidacji w foldzie). Harness: `evaluation/walk_forward.py` (sgh-2); dane: `experiments/macro_pl.py` (krzywa MF / SPW do weryfikacji).

| tenor | h (dni) | model | RMSE | skill vs RW | skill vs naive | DM-p vs naive | DM-p vs RW |
|---|---:|---|---:|---:|---:|---:|---:|
| 2y | 1 | nelson_siegel | 0.0891 | -0.3891 | 0.3053 | 0.0003 | 0.0000 |
| 2y | 1 | svensson | 0.0850 | -0.2628 | 0.3684 | 0.0000 | 0.0000 |
| 2y | 1 | diebold_li | 0.0897 | -0.4083 | 0.2956 | 0.0005 | 0.0000 |
| 2y | 7 | nelson_siegel | 0.2072 | -0.0762 | 0.0623 | 0.1482 | 0.0184 |
| 2y | 7 | svensson | 0.2043 | -0.0469 | 0.0878 | 0.0176 | 0.0561 |
| 2y | 7 | diebold_li | 0.2089 | -0.0945 | 0.0463 | 0.2927 | 0.0054 |
| 2y | 30 | nelson_siegel | 0.4741 | -0.1659 | -0.1229 | 0.0538 | 0.0147 |
| 2y | 30 | svensson | 0.4794 | -0.1926 | -0.1486 | 0.0093 | 0.0018 |
| 2y | 30 | diebold_li | 0.4861 | -0.2261 | -0.1808 | 0.0150 | 0.0040 |
| 5y | 1 | nelson_siegel | 0.1224 | -1.8399 | -0.4203 | 0.0000 | 0.0000 |
| 5y | 1 | svensson | 0.1146 | -1.4902 | -0.2454 | 0.0010 | 0.0000 |
| 5y | 1 | diebold_li | 0.1281 | -2.1070 | -0.5538 | 0.0000 | 0.0000 |
| 5y | 7 | nelson_siegel | 0.2288 | -0.4108 | -0.2287 | 0.0000 | 0.0000 |
| 5y | 7 | svensson | 0.2283 | -0.4050 | -0.2237 | 0.0000 | 0.0000 |
| 5y | 7 | diebold_li | 0.2282 | -0.4028 | -0.2218 | 0.0000 | 0.0000 |
| 5y | 30 | nelson_siegel | 0.4839 | -0.2230 | -0.1806 | 0.0057 | 0.0017 |
| 5y | 30 | svensson | 0.4937 | -0.2731 | -0.2290 | 0.0015 | 0.0004 |
| 5y | 30 | diebold_li | 0.4826 | -0.2164 | -0.1741 | 0.0099 | 0.0032 |
| 7y | 1 | nelson_siegel | 0.0961 | -1.2669 | -0.1335 | 0.1760 | 0.0000 |
| 7y | 1 | svensson | 0.0963 | -1.2765 | -0.1383 | 0.1609 | 0.0000 |
| 7y | 1 | diebold_li | 0.0981 | -1.3654 | -0.1827 | 0.0644 | 0.0000 |
| 7y | 7 | nelson_siegel | 0.1777 | -0.0978 | 0.0472 | 0.3325 | 0.0239 |
| 7y | 7 | svensson | 0.1832 | -0.1663 | -0.0122 | 0.8145 | 0.0006 |
| 7y | 7 | diebold_li | 0.1814 | -0.1441 | 0.0071 | 0.8869 | 0.0013 |
| 7y | 30 | nelson_siegel | 0.4191 | -0.1117 | -0.0711 | 0.1593 | 0.0456 |
| 7y | 30 | svensson | 0.4326 | -0.1843 | -0.1410 | 0.0226 | 0.0053 |
| 7y | 30 | diebold_li | 0.4257 | -0.1469 | -0.1050 | 0.0593 | 0.0159 |
| 10y | 1 | nelson_siegel | 0.1126 | -1.7415 | -0.3708 | 0.0000 | 0.0000 |
| 10y | 1 | svensson | 0.1053 | -1.3973 | -0.1987 | 0.0148 | 0.0000 |
| 10y | 1 | diebold_li | 0.1326 | -2.7999 | -0.9001 | 0.0000 | 0.0000 |
| 10y | 7 | nelson_siegel | 0.1913 | -0.1316 | 0.0143 | 0.7243 | 0.0002 |
| 10y | 7 | svensson | 0.1897 | -0.1131 | 0.0305 | 0.4197 | 0.0004 |
| 10y | 7 | diebold_li | 0.1964 | -0.1937 | -0.0397 | 0.3937 | 0.0000 |
| 10y | 30 | nelson_siegel | 0.4190 | -0.0755 | -0.0357 | 0.4475 | 0.1083 |
| 10y | 30 | svensson | 0.4251 | -0.1069 | -0.0659 | 0.1746 | 0.0273 |
| 10y | 30 | diebold_li | 0.4168 | -0.0641 | -0.0247 | 0.5415 | 0.1138 |

Skill = 1 − MSE_model/MSE_benchmark (wyżej = lepiej). DM: Diebold–Mariano na kwadratach błędu poziomu.

Uruchomienie produkcyjne:
```bash
python -m experiments.macro_pl --check --series bond_pl_2y --series bond_pl_10y
python -m scripts.macro_pl.fetch_bonds_pl_yields  # lub ręczny raw/mf_yield_curve.csv
python -m experiments.run_sgh_bonds_tier1 --cache-only
```
