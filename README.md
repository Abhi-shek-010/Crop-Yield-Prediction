<div align="center">

# 🌾 Crop Yield Prediction
### End-to-End MLOps Pipeline & Zero-Backend In-Browser ONNX Dashboard

[![Train, Validate & Deploy to GitHub Pages](https://github.com/abhi-shek-010/crop-yield-prediction/actions/workflows/train-and-deploy.yml/badge.svg)](https://github.com/abhi-shek-010/crop-yield-prediction/actions/workflows/train-and-deploy.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime_Web-WASM_1.20.1-005CED?logo=onnx&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBRegressor-059669)
![Architecture](https://img.shields.io/badge/Deployment-Static_GitHub_Pages-181717?logo=github)

**[🚀 Launch Live Interactive Dashboard](https://abhi-shek-010.github.io/Crop-Yield-Prediction/)**

</div>

---

## Overview


A production-grade, zero-backend machine learning system that forecasts Indian agricultural crop yield (`tonnes / hectare`) across **55 crops**, **30 states**, and **6 seasons** (`1997–2020`).

Every stage—from raw data auditing and leak-free temporal training to ONNX graph export and numerical parity verification—runs automatically in **GitHub Actions**, while live predictions execute **100% client-side in WebAssembly** via `onnxruntime-web`.

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Dataset Coverage** | `19,689` records (`1997–2020`) | `55` crops, `30` states, `6` seasons |
| **Temporal Holdout Split** | Train `< 2017` (`16,440`) · Test `≥ 2017` (`3,249`) | Strict chronological evaluation |
| **Winning Model** | `XGBRegressor` (`log1p` target) | **R² = `0.9389`** · **RMSLE = `0.2861`** |
| **Browser Model Footprint** | `1.25 MB` (`model.onnx`) | `101` `float32` features, single WASM tensor |
| **Python ↔ JS Parity** | `0.00e+00` feature vector diff | `16/16` automated `pytest` checks passing |

---

## Interactive Dashboard Capabilities

1. **Predict & What-If Simulator:** Real-time WASM inference with one-click agronomic presets, historical `(Crop, State)` baseline comparisons, and interactive `±30%` Rainfall/Fertilizer/Pesticide sensitivity curves.
2. **Model Performance:** Multi-model leaderboard, Actual vs. Predicted scatter plot (Log10/Linear toggle), log-error residual distribution, grouped/detailed feature importances, and searchable 55-crop error metrics.
3. **Testing Records:** Filterable, sortable explorer over `600` held-out temporal test records with one-click **Load into Predictor**, plus a `localStorage`-backed **My Test Log** with **CSV Export**.
4. **Data Explorer:** Interactive visualizations of 24-year yield trends, top cultivated crops, seasonal distributions, and state-level rainfall vs. yield patterns.
5. **Model Card:** Transparent documentation of preprocessing contracts, data quality flags, ONNX tensor specs, and deployed commit metadata.

---

## System Architecture

```mermaid
flowchart LR
    CSV["data/raw/crop_yield.csv (19,689 x 10)"] --> CI["GitHub Actions CI/CD"]
    CI -->|"1. src.eda"| EDA["eda_summary.json"]
    CI -->|"2. src.train (5-Fold CV + Temporal Split)"| MODEL["XGBRegressor (log1p)"]
    CI -->|"3. src.evaluate"| EVAL["metrics.json + test_records.json"]
    MODEL -->|"4. src.export_onnx"| ONNX["model.onnx (1.25 MB) + feature_schema.json"]
    CI -->|"5. pytest tests/ -v (16/16)"| GATE{"Quality Gate"}
    GATE -->|"Pass"| PAGES["GitHub Pages (Static ./web)"]
    PAGES -->|"Relative Fetch (./artifacts/*)"| WASM["ONNX Runtime Web (WASM)"]
```

---

## Engineering Rigor & Design Decisions

- **Zero Data Leakage:** Automated auditing (`src/eda.py`) flagged `Production` (`r = 0.9965` with `Yield × Area`). It is dropped in `src/data_loader.py` and explicitly rejected by `src/features.py` and `tests/test_data_pipeline.py`.
- **Skew-Safe Target Modeling:** Raw `Yield` spans `0.0` to `21,105.0` (`skewness = 12.79`). Training on `log1p(Yield)` and inverting via `max(expm1(pred), 0.0)` stabilizes optimization without clipping legitimate high-tonnage crops like Coconut.
- **Deterministic Browser Portability:** `PortablePreprocessor.export_schema()` serializes exact medians, `ddof=0` standardization stats, engineered ratio formulas, and one-hot vocabularies to `web/artifacts/feature_schema.json`, mirrored 1-to-1 in `web/js/inference.js`.
- **Static Hosting Compatibility:** Uses relative paths (`./artifacts/...`) and single-threaded WASM (`ort.env.wasm.numThreads = 1`) for reliable execution on GitHub Pages subpaths.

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

## Repository Structure

```text
├── .github/workflows/train-and-deploy.yml   # CI/CD: EDA -> Train -> Eval -> ONNX -> Pytest -> Pages
├── data/raw/crop_yield.csv                  # Immutable raw dataset (19,689 rows x 10 cols)
├── docs/phases/                             # Phase 1-6 architectural walkthroughs & test logs
├── notebooks/01_eda_and_prototyping.ipynb   # Exploratory analysis notebook
├── src/                                     # Modular Python ML pipeline
│   ├── config.py                            # Paths, schema, temporal split year & seed (42)
│   ├── eda.py                               # Data audit & eda_summary.json generator
│   ├── data_loader.py                       # Cleaning, whitespace normalization & temporal split
│   ├── features.py                          # Engineered ratios & PortablePreprocessor
│   ├── train.py                             # Multi-model 5-fold CV & holdout benchmarking
│   ├── evaluate.py                          # metrics.json & test_records.json builder
│   └── export_onnx.py                       # ONNX converter & feature_schema.json generator
├── tests/                                   # Pytest suites (pipeline, training, ONNX parity)
└── web/                                     # Static GitHub Pages SPA + WASM artifacts
    ├── artifacts/                           # Pre-built artifacts (~1.6 MB) rebuilt fresh in CI
    ├── css/styles.css
    ├── js/                                  # app.js, inference.js, charts.js, records.js
    └── index.html
```

---

## Quick Start Guide (Local)

### Preview the Web Dashboard Immediately
```bash
python -m http.server 8000 --directory web
```
Open `http://localhost:8000` in your browser.

### Re-Run the Full ML & ONNX Pipeline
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
