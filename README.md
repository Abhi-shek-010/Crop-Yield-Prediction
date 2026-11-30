# Crop Yield Prediction — End-to-End MLOps & In-Browser ONNX App

[![Train, Validate & Deploy to GitHub Pages](https://github.com/abhi-shek-010/crop-yield-prediction/actions/workflows/train-and-deploy.yml/badge.svg)](https://github.com/abhi-shek-010/crop-yield-prediction/actions/workflows/train-and-deploy.yml)

**Live Interactive Dashboard:** [https://abhi-shek-010.github.io/crop-yield-prediction/](https://abhi-shek-010.github.io/crop-yield-prediction/)

A zero-backend, production-grade machine learning system that predicts Indian agricultural crop yield (`tonnes / hectare`) across **55 crops**, **30 states**, and **6 seasons** (`1997–2020`). All model training, temporal validation, ONNX export, and numerical parity checks run automatically in **GitHub Actions**, and live inference executes **100% client-side in WebAssembly** via `onnxruntime-web`.

---

## System Architecture

```mermaid
flowchart LR
    CSV["data/raw/crop_yield.csv\n(19,689 rows x 10 cols)"] --> CI["GitHub Actions CI/CD\n(.github/workflows/train-and-deploy.yml)"]
    CI -->|"1. python -m src.eda"| EDA["eda_summary.json"]
    CI -->|"2. python -m src.train\n(5-Fold CV + Temporal Split)"| MODEL["XGBRegressor\n(log1p target)"]
    CI -->|"3. python -m src.evaluate"| EVAL["metrics.json +\ntest_records.json"]
    MODEL -->|"4. python -m src.export_onnx"| ONNX["model.onnx (1.25 MB) +\nfeature_schema.json"]
    CI -->|"5. pytest tests/ -v\n(16/16 Parity & Pipeline Tests)"| GATE{"Quality Gate"}
    GATE -->|"Pass"| PAGES["GitHub Pages\n(Static ./web Bundle)"]
    PAGES -->|"Browser Fetch (./artifacts/*)"| WASM["ONNX Runtime Web (WASM)\n1-to-1 JS Preprocessing + Inference"]
```

---

## Key Engineering Highlights

- **Zero Data Leakage:** Programmatic audit (`src/eda.py`) detected that `Production` is mathematically tied to `Yield × Area` (`r = 0.9965`). `Production` is dropped in `src/data_loader.py` and explicitly rejected by `src/features.py` and `tests/test_data_pipeline.py`.
- **Chronological Validation:** Strict temporal holdout split (`Train: 1997–2016, n = 16,440` | `Test: 2017–2020, n = 3,249`) with `PortablePreprocessor` fit exclusively on training folds.
- **Target Skewness Handling:** `Yield` ranges from `0.0` to `21,105.0` (`skewness = 12.79`). Models train on `log1p(Yield)` and invert via `max(expm1(pred), 0.0)`, preserving legitimate high-tonnage crops such as Coconut.
- **Python-to-Browser Numerical Parity:** `PortablePreprocessor.export_schema()` exports exact imputation medians, `ddof=0` standardization stats, and one-hot vocabularies to `web/artifacts/feature_schema.json`, mirrored 1-to-1 in `web/js/inference.js` (`0.00e+00` feature vector diff; `≤ 2.16e-4` yield diff).
- **Zero-Backend Static Hosting:** Runs completely inside GitHub Pages using relative paths (`./artifacts/...`) and `onnxruntime-web@1.20.1` (`numThreads = 1`).

---

## Model Benchmark Leaderboard (Temporal Holdout: 2017–2020)

| Model | CV RMSLE (5-Fold) | Holdout RMSLE | Holdout R² | Holdout MAE | Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`XGBRegressor` (Winner)** | `0.2563 ± 0.0311` | **`0.2861`** | **`0.9389`** | `13.93` | `9.42s` |
| `LGBMRegressor` | `0.3131 ± 0.0377` | `0.3092` | `0.8418` | `22.80` | `10.74s` |
| `HistGradientBoostingRegressor` | `0.3148 ± 0.0352` | `0.3227` | `-1.0671` | `51.24` | `28.77s` |
| `RandomForestRegressor` | `0.3731 ± 0.0232` | `0.4159` | `0.9670` | `10.87` | `50.08s` |
| `Ridge` (Baseline) | `0.4263 ± 0.0409` | `0.4272` | `0.7917` | `28.42` | `1.50s` |

---

## Repository Layout

```text
├── .github/workflows/train-and-deploy.yml   # CI/CD: EDA -> Train -> Eval -> ONNX -> Pytest -> Pages
├── data/raw/crop_yield.csv                  # Immutable raw dataset (19,689 rows x 10 cols)
├── docs/phases/                             # Phase 1-6 walkthroughs & testing logs
├── notebooks/01_eda_and_prototyping.ipynb   # Exploratory analysis notebook
├── src/                                     # Modular Python ML pipeline
│   ├── config.py                            # Central paths, schema, split year & seed (42)
│   ├── eda.py                               # Data audit & eda_summary.json generator
│   ├── data_loader.py                       # Cleaning, whitespace normalization & temporal split
│   ├── features.py                          # Engineered ratios & PortablePreprocessor
│   ├── train.py                             # Multi-model 5-fold CV & holdout benchmarking
│   ├── evaluate.py                          # metrics.json & test_records.json builder
│   └── export_onnx.py                       # ONNX converter & feature_schema.json generator
├── tests/                                   # Pytest suites (pipeline, training, ONNX parity)
└── web/                                     # Static GitHub Pages SPA + WASM artifacts
    ├── artifacts/                           # Tracked for instant local preview; rebuilt fresh in CI
    ├── css/styles.css
    ├── js/                                  # app.js, inference.js, charts.js, records.js
    └── index.html
```

---

## Running Locally

### 1. Preview the Web Dashboard Immediately
Lightweight pre-built artifacts in `web/artifacts/` (`~1.6 MB` total) are tracked in Git so you can preview the dashboard immediately without waiting for training:
```bash
python -m http.server 8000 --directory web
```
Open `http://localhost:8000` in your browser.

### 2. Re-Run the Full ML & ONNX Pipeline
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.eda
python -m src.train
python -m src.evaluate
python -m src.export_onnx
pytest tests/ -v
```

---

## Enabling GitHub Pages Deployment

1. Push this repository to `main` on GitHub (`abhi-shek-010/crop-yield-prediction`).
2. Open **Settings → Pages** in the GitHub repository.
3. Under **Build and deployment → Source**, select **GitHub Actions**.
4. The `.github/workflows/train-and-deploy.yml` workflow will automatically train, validate (`pytest`), export ONNX, and deploy `./web` to `https://abhi-shek-010.github.io/crop-yield-prediction/`.
