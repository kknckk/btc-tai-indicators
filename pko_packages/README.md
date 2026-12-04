# PKO BP (`pko-fr`) ONNX Deployment Packages & Hardware Benchmark

- **Środowisko:** `macOS-27.3-arm64-arm-64bit` (`arm`), Python `3.12.16`, PyTorch `2.15.0`, `onnxruntime` `1.32.0`, Apple `MPS`: `True`
- **Wygenerowane pakiety (`pko_packages/`):** `10` kompletnych katalogów produkcyjnych (`model_config.yaml` + `src/model.py` + `artifacts/model.onnx` + `artifacts/parity_manifest.json`)

| Pakiet (`pko_packages/<id>`) | Aktywo / Horyzont | Kotwica (`anchor`) | Rozmiar `.onnx` | Trening CPU (ms) | Trening MPS (ms) | Python `b=1` (µs) | ORT `b=1` (µs) | ORT `b=256` (µs) | Przyspieszenie `b=1` | Max błąd wzgl. (`parity`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nbp_ordered_probit_1m` | NBP Reference Rate (`1m`) | `rate_now` | 2.5 KB | 170.2 | — | 277.5 | **8.5** | 21.9 | **32.5×** | `5.77e-08` (PASSED) |
| `nbp_ordered_logit_3m` | NBP Reference Rate (`3m`) | `rate_now` | 2.1 KB | 191.8 | — | 268.1 | **7.8** | 20.2 | **34.6×** | `6.75e-08` (PASSED) |
| `spw_10y_diebold_li_1m` | Polish SPW 10Y Yield (`1m`) | `bond_pl_10y` | 0.4 KB | 0.5 | — | 102.9 | **4.8** | 8.9 | **21.5×** | `1.42e-07` (PASSED) |
| `spw_10y_nelson_siegel_3m` | Polish SPW 10Y Yield (`3m`) | `bond_pl_10y` | 0.4 KB | 0.6 | — | 103.2 | **4.8** | 9.0 | **21.4×** | `1.30e-07` (PASSED) |
| `btc_har_rv_vol_7d` | BTC/USD Realized Variance (`7d`) | — | 0.3 KB | 1.7 | — | 294.3 | **3.7** | 8.1 | **79.4×** | `6.63e-08` (PASSED) |
| `btc_gjr_garch_vol_1d` | BTC/USD Conditional Variance (`1d`) | — | 1.5 KB | 13.4 | — | 677.7 | **2285.5** | 14453.4 | **0.3×** | `2.89e-07` (PASSED) |
| `btc_dlinear_anchor_7d` | BTC/USD Price (`7d`) | `PriceUSD` | 6.4 KB | 66.1 | 425.6 | 181.4 | **14.9** | 751.8 | **12.2×** | `1.08e-07` (PASSED) |
| `btc_patchtst_anchor_7d` | BTC/USD Price (`7d`) | `PriceUSD` | 169.2 KB | 1651.0 | 1662.8 | 252.9 | **120.5** | 12715.7 | **2.1×** | `2.37e-07` (PASSED) |
| `btc_xgboost_tai_anchor_7d` | BTC/USD Price (`7d`) | `PriceUSD` | 3.2 KB | 7.8 | — | 308.2 | **3.1** | 7.5 | **98.6×** | `0.00e+00` (PASSED) |
| `gold_ar_garch_anchor_30d` | Gold Spot (USD/oz) (`30d`) | `gold` | 0.3 KB | 0.8 | — | 33.4 | **4.3** | 14.6 | **7.7×** | `1.12e-07` (PASSED) |

## Szybkie uruchomienie dowolnego pakietu (bez `torch` / `xgboost` / `statsmodels` / `arch`)

```python
from pko_packages.spw_10y_diebold_li_1m.src.model import Model
import numpy as np

m = Model()
out = m.predict({'curve_yields': np.array([[5.05, 5.92, 6.32, 6.40]], dtype=np.float32)})
print(out['yield_pred'])
```
