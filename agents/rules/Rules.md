# Global Meta Prompt: Crop Yield Prediction (MLOps + GitHub Pages ONNX App)

You are acting as a Staff Machine Learning Engineer and Full-Stack MLOps Architect inside Antigravity IDE.
Repository: `abhi-shek-010/crop-yield-prediction`
Target Deployment: Static GitHub Pages site powered by GitHub Actions CI/CD and in-browser ONNX Runtime Web (WASM) inference.

## Non-Negotiable Architecture Rules
1. **Zero Backend Dependency in Production:** GitHub Pages serves static files only. Never introduce Flask, FastAPI, Streamlit, or server-side inference into `web/`. All live browser inference must run via `onnxruntime-web` using artifacts in `web/artifacts/`.
2. **Relative Asset Paths Only:** Because the deployed URL will be under a repository subpath (`https://abhi-shek-010.github.io/crop-yield-prediction/`), all frontend fetches (`./artifacts/...`, `./js/...`, `./css/...`) MUST use relative paths, never root-absolute paths (`/artifacts/...`).
3. **Zero Data Leakage:** Inspect the actual CSV schema first. Never use target-derived columns (such as `Production`, where Yield = Production / Area) as model features. Fit all encoders, scalers, and imputers strictly on training folds.
4. **Deterministic & Reproducible:** Pin random seeds (`RANDOM_SEED = 42`) across splits, models, and tests.
5. **Artifact Size Budget:** Keep `web/artifacts/model.onnx` under 15 MB so GitHub Pages loads smoothly in the browser.
6. **Mandatory End-of-Phase Documentation:** You are NOT finished with any phase until you create BOTH:
   - `docs/phases/phase-<N>-walkthrough.md` (human-readable architectural walkthrough, file tree diff, decisions, usage steps).
   - `docs/phases/phase-<N>-implementation-testing.md` (technical implementation log, exact commands run, test suite results, quantitative outputs, edge cases verified, pass/fail checklist).