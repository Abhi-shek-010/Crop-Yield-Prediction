"""Strict ONNX parity and pure-JSON-schema contract tests (Phase 4)."""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, DATA_RAW_PATH, MODELS_DIR, TEMPORAL_SPLIT_YEAR
from src.data_loader import clean_data, get_temporal_split, load_raw_data
from src.features import engineer_features, inverse_transform_target

MAX_ONNX_BYTES = 15 * 1024 * 1024


def _normalize_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    return re.sub(r"\s+", " ", str(val).strip())


def preprocess_from_json_schema(raw_dict: dict[str, Any], schema: dict[str, Any]) -> np.ndarray:
    """Pure-schema preprocessor mirroring web/js/inference.js 1-to-1 (zero sklearn)."""
    prep = schema["preprocessing"]
    n_features = int(schema["n_features"])
    vec = np.zeros((1, n_features), dtype=np.float32)

    area = float(raw_dict.get("Area", 0.0))
    fert = float(raw_dict.get("Fertilizer", 0.0))
    pest = float(raw_dict.get("Pesticide", 0.0))

    safe_area = max(area, 1e-6) if math.isfinite(area) else 1e-6
    safe_fert = max(fert, 0.0) if math.isfinite(fert) else 0.0
    safe_pest = max(pest, 0.0) if math.isfinite(pest) else 0.0

    values: dict[str, float] = {
        "Crop_Year": float(raw_dict.get("Crop_Year", 0.0)),
        "Area": area,
        "Annual_Rainfall": float(raw_dict.get("Annual_Rainfall", 0.0)),
        "Fertilizer": fert,
        "Pesticide": pest,
        "Fertilizer_per_Ha": safe_fert / safe_area,
        "Pesticide_per_Ha": safe_pest / safe_area,
        "Log_Area": math.log1p(max(area, 0.0)) if math.isfinite(area) else float("nan"),
        "Log_Fertilizer": math.log1p(safe_fert) if math.isfinite(fert) else float("nan"),
        "Log_Pesticide": math.log1p(safe_pest) if math.isfinite(pest) else float("nan"),
    }

    offset = 0
    scale_numeric = bool(prep["scale_numeric"])
    numeric_stats = prep["numeric_stats"]
    for col in prep["numeric_cols"]:
        stats = numeric_stats[col]
        val = values[col]
        if not math.isfinite(val):
            val = float(stats["median"])
        if scale_numeric:
            val = (val - float(stats["mean"])) / float(stats["std"])
        vec[0, offset] = np.float32(val)
        offset += 1

    categories = prep["categories"]
    for col in prep["categorical_cols"]:
        cats = categories[col]
        norm_val = _normalize_str(raw_dict.get(col, ""))
        try:
            idx = cats.index(norm_val)
            vec[0, offset + idx] = np.float32(1.0)
        except ValueError:
            pass  # Unseen category -> all zeros
        offset += len(cats)

    assert offset == n_features
    return vec


@pytest.fixture(scope="module")
def parity_context() -> dict[str, Any]:
    onnx_path = ARTIFACTS_DIR / "model.onnx"
    schema_path = ARTIFACTS_DIR / "feature_schema.json"
    with schema_path.open("r", encoding="utf-8") as f:
        schema = json.load(f)

    model = joblib.load(MODELS_DIR / "best_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    return {
        "onnx_path": onnx_path,
        "schema": schema,
        "model": model,
        "preprocessor": preprocessor,
        "session": session,
    }


def _predict_both(rows: list[dict[str, Any]], ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    schema = ctx["schema"]
    input_name = schema["model_input_name"]
    output_name = schema["model_output_name"]

    df = pd.DataFrame(rows)
    df_feat = engineer_features(df)
    X_py = ctx["preprocessor"].transform(df_feat)
    py_log = ctx["model"].predict(X_py).astype(np.float64)
    py_yield = inverse_transform_target(py_log, use_log=True)

    X_schema = np.vstack([preprocess_from_json_schema(r, schema) for r in rows])
    onnx_out = ctx["session"].run([output_name], {input_name: X_schema})[0]
    onnx_log = np.asarray(onnx_out, dtype=np.float64).ravel()
    onnx_yield = inverse_transform_target(onnx_log, use_log=True)

    return py_log, onnx_log, py_yield, onnx_yield


def test_onnx_file_size_and_graph_contract(parity_context: dict[str, Any]) -> None:
    onnx_path: Path = parity_context["onnx_path"]
    assert onnx_path.exists()
    assert onnx_path.stat().st_size < MAX_ONNX_BYTES

    session: ort.InferenceSession = parity_context["session"]
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    assert len(inputs) == 1
    assert inputs[0].name == "float_input"
    assert inputs[0].type == "tensor(float)"
    assert inputs[0].shape[1] == parity_context["schema"]["n_features"]
    assert len(outputs) == 1
    assert outputs[0].name == parity_context["schema"]["model_output_name"]


def test_parity_on_60_heldout_test_records(parity_context: dict[str, Any]) -> None:
    raw_df = load_raw_data(DATA_RAW_PATH)
    clean_df = clean_data(raw_df)
    _, test_df = get_temporal_split(clean_df, TEMPORAL_SPLIT_YEAR)

    sample_df = test_df.sample(n=60, random_state=42)
    rows = sample_df.drop(columns=["Yield"]).to_dict(orient="records")

    py_log, onnx_log, py_yield, onnx_yield = _predict_both(rows, parity_context)

    assert np.allclose(py_log, onnx_log, rtol=1e-4, atol=1e-4)
    assert np.allclose(py_yield, onnx_yield, rtol=1e-3, atol=1e-3)


def test_parity_on_sample_presets(parity_context: dict[str, Any]) -> None:
    presets = parity_context["schema"]["ui_metadata"]["sample_presets"]
    assert len(presets) >= 4
    rows = [p["inputs"] for p in presets]

    py_log, onnx_log, py_yield, onnx_yield = _predict_both(rows, parity_context)
    assert np.allclose(py_log, onnx_log, rtol=1e-4, atol=1e-4)
    assert np.allclose(py_yield, onnx_yield, rtol=1e-3, atol=1e-3)
    assert np.all(onnx_yield >= 0.0)


def test_parity_on_edge_cases(parity_context: dict[str, Any]) -> None:
    edge_rows = [
        {
            "Crop": "Dragonfruit_Unseen",
            "Crop_Year": 2020,
            "Season": "Monsoon_Unseen",
            "State": "Atlantis_Unseen",
            "Area": 0.01,
            "Annual_Rainfall": 1200.0,
            "Fertilizer": 10.0,
            "Pesticide": 1.0,
        },
        {
            "Crop": "Rice",
            "Crop_Year": 2019,
            "Season": "Kharif   ",
            "State": "Punjab",
            "Area": 0.5,
            "Annual_Rainfall": 10000.0,
            "Fertilizer": 0.0,
            "Pesticide": 0.0,
        },
        {
            "Crop": "Coconut",
            "Crop_Year": 2018,
            "Season": "Whole Year",
            "State": "Kerala",
            "Area": 750000.0,
            "Annual_Rainfall": 3200.0,
            "Fertilizer": 120000000.0,
            "Pesticide": 250000.0,
        },
    ]

    py_log, onnx_log, py_yield, onnx_yield = _predict_both(edge_rows, parity_context)
    assert np.isfinite(onnx_yield).all()
    assert np.all(onnx_yield >= 0.0)
    assert np.allclose(py_log, onnx_log, rtol=1e-4, atol=1e-4)
    assert np.allclose(py_yield, onnx_yield, rtol=1e-3, atol=1e-3)


def test_single_row_inference_latency_under_50ms(parity_context: dict[str, Any]) -> None:
    schema = parity_context["schema"]
    sample_input = schema["ui_metadata"]["sample_presets"][0]["inputs"]
    vec = preprocess_from_json_schema(sample_input, schema)
    session = parity_context["session"]
    inp_name = schema["model_input_name"]
    out_name = schema["model_output_name"]

    for _ in range(5):
        session.run([out_name], {inp_name: vec})

    latencies_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        session.run([out_name], {inp_name: vec})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(latencies_ms))
    assert median_ms < 50.0, f"Median single-row latency {median_ms:.2f} ms >= 50 ms"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
