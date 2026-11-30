"""Export winning model to ONNX and generate browser-ready feature_schema.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnx
import onnxmltools
import pandas as pd
import skl2onnx
from lightgbm import LGBMRegressor
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxMLFloatTensorType
from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType
from xgboost import XGBRegressor

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    DATA_RAW_PATH,
    MODELS_DIR,
    NUMERIC_COLS,
    TARGET_COL,
    TEMPORAL_SPLIT_YEAR,
)
from src.data_loader import clean_data, get_temporal_split, load_raw_data

MAX_ONNX_SIZE_BYTES = 15 * 1024 * 1024

NUMERIC_UNITS: dict[str, str] = {
    "Crop_Year": "year",
    "Area": "hectares",
    "Annual_Rainfall": "mm",
    "Fertilizer": "kg",
    "Pesticide": "kg",
}

PRESET_TARGETS: list[tuple[str, str, str, str]] = [
    ("Rice — Punjab (Kharif)", "Rice", "Punjab", "Kharif"),
    ("Wheat — Uttar Pradesh (Rabi)", "Wheat", "Uttar Pradesh", "Rabi"),
    ("Sugarcane — Maharashtra (Whole Year)", "Sugarcane", "Maharashtra", "Whole Year"),
    ("Cotton(lint) — Gujarat (Kharif)", "Cotton(lint)", "Gujarat", "Kharif"),
    ("Maize — Karnataka (Kharif)", "Maize", "Karnataka", "Kharif"),
]


def convert_model_to_onnx(model: Any, n_features: int) -> onnx.ModelProto:
    """Convert trained regressor to ONNX with a single float32 'float_input' tensor."""
    if isinstance(model, XGBRegressor):
        initial_types = [("float_input", OnnxMLFloatTensorType([None, n_features]))]
        onnx_model = onnxmltools.convert_xgboost(
            model,
            initial_types=initial_types,
            target_opset=15,
        )
    elif isinstance(model, LGBMRegressor):
        initial_types = [("float_input", OnnxMLFloatTensorType([None, n_features]))]
        onnx_model = onnxmltools.convert_lightgbm(
            model,
            initial_types=initial_types,
            target_opset=15,
        )
    else:
        initial_types = [("float_input", SklFloatTensorType([None, n_features]))]
        onnx_model = skl2onnx.convert_sklearn(
            model,
            initial_types=initial_types,
            target_opset=15,
        )

    onnx.checker.check_model(onnx_model)
    return onnx_model


def _build_ui_metadata(train_df: pd.DataFrame, all_clean_df: pd.DataFrame) -> dict[str, Any]:
    """Build dropdown options, numeric hints, real sample presets, and baselines."""
    dropdown_options = {
        col: sorted(all_clean_df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_COLS
    }

    numeric_feature_stats: dict[str, dict[str, Any]] = {}
    for col in NUMERIC_COLS:
        s = all_clean_df[col].dropna().astype(float)
        numeric_feature_stats[col] = {
            "min": round(float(s.min()), 4),
            "p05": round(float(s.quantile(0.05)), 4),
            "median": round(float(s.median()), 4),
            "p95": round(float(s.quantile(0.95)), 4),
            "max": round(float(s.max()), 4),
            "unit": NUMERIC_UNITS.get(col, ""),
        }

    # Source realistic presets from real dataset rows (preferring latest years)
    sample_presets: list[dict[str, Any]] = []
    for label, crop, state, season in PRESET_TARGETS:
        sub = all_clean_df[
            (all_clean_df["Crop"] == crop)
            & (all_clean_df["State"] == state)
            & (all_clean_df["Season"] == season)
        ].sort_values("Crop_Year", ascending=False)
        if not sub.empty:
            row = sub.iloc[0]
            sample_presets.append(
                {
                    "label": label,
                    "inputs": {
                        "Crop": str(row["Crop"]),
                        "Crop_Year": int(row["Crop_Year"]),
                        "Season": str(row["Season"]),
                        "State": str(row["State"]),
                        "Area": round(float(row["Area"]), 2),
                        "Annual_Rainfall": round(float(row["Annual_Rainfall"]), 2),
                        "Fertilizer": round(float(row["Fertilizer"]), 2),
                        "Pesticide": round(float(row["Pesticide"]), 2),
                    },
                    "actual_yield": round(float(row[TARGET_COL]), 4),
                }
            )

    # Historical baselines computed from training split to prevent leakage
    by_crop = {
        str(crop): round(float(val), 4)
        for crop, val in train_df.groupby("Crop")[TARGET_COL].median().items()
    }
    by_crop_state = {
        f"{crop}||{state}": round(float(val), 4)
        for (crop, state), val in train_df.groupby(["Crop", "State"])[TARGET_COL].median().items()
    }

    return {
        "dropdown_options": dropdown_options,
        "numeric_feature_stats": numeric_feature_stats,
        "sample_presets": sample_presets,
        "historical_baselines": {
            "by_crop": by_crop,
            "by_crop_state": by_crop_state,
        },
    }


def run_export(
    data_path: Path = DATA_RAW_PATH,
    models_dir: Path = MODELS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    split_year: int = TEMPORAL_SPLIT_YEAR,
) -> tuple[Path, Path]:
    """Export ONNX model and feature_schema.json to ``web/artifacts/``."""
    model = joblib.load(models_dir / "best_model.joblib")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    prep_schema = preprocessor.export_schema()
    n_features = int(prep_schema["num_features"])

    onnx_model = convert_model_to_onnx(model, n_features=n_features)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = artifacts_dir / "model.onnx"
    onnx.save(onnx_model, onnx_path)

    size_bytes = onnx_path.stat().st_size
    size_kb = size_bytes / 1024.0
    size_mb = size_bytes / (1024.0 * 1024.0)
    assert size_bytes < MAX_ONNX_SIZE_BYTES, (
        f"ONNX model size {size_mb:.2f} MB exceeds 15 MB budget!"
    )

    graph_inputs = [
        {
            "name": inp.name,
            "elem_type": int(inp.type.tensor_type.elem_type),
            "shape": [
                d.dim_value if d.dim_value > 0 else None
                for d in inp.type.tensor_type.shape.dim
            ],
        }
        for inp in onnx_model.graph.input
    ]
    graph_outputs = [
        {
            "name": out.name,
            "elem_type": int(out.type.tensor_type.elem_type),
            "shape": [
                d.dim_value if d.dim_value > 0 else None
                for d in out.type.tensor_type.shape.dim
            ],
        }
        for out in onnx_model.graph.output
    ]
    opsets = [
        {"domain": op.domain or "ai.onnx", "version": int(op.version)}
        for op in onnx_model.opset_import
    ]

    assert len(graph_inputs) == 1 and graph_inputs[0]["name"] == "float_input", (
        f"Unexpected ONNX graph inputs: {graph_inputs}"
    )
    assert len(graph_outputs) == 1, f"Unexpected ONNX graph outputs: {graph_outputs}"

    raw_df = load_raw_data(data_path)
    clean_df = clean_data(raw_df)
    train_df, _ = get_temporal_split(clean_df, split_year=split_year)

    feature_schema = {
        "model_input_name": graph_inputs[0]["name"],
        "model_output_name": graph_outputs[0]["name"],
        "n_features": n_features,
        "ordered_feature_names": prep_schema["feature_names"],
        "onnx_graph_spec": {
            "model_class": type(model).__name__,
            "file_size_bytes": int(size_bytes),
            "file_size_kb": round(size_kb, 2),
            "file_size_mb": round(size_mb, 4),
            "inputs": graph_inputs,
            "outputs": graph_outputs,
            "opsets": opsets,
        },
        "preprocessing": prep_schema,
        "target_transform": "log1p",
        "clip_min": 0.0,
        "ui_metadata": _build_ui_metadata(train_df, clean_df),
    }

    schema_path = artifacts_dir / "feature_schema.json"
    with schema_path.open("w", encoding="utf-8") as f:
        json.dump(feature_schema, f, indent=2)

    print("=" * 72)
    print("PHASE 4: ONNX EXPORT & FEATURE SCHEMA GENERATION")
    print("=" * 72)
    print(f"Model class:   {type(model).__name__}")
    print(f"ONNX path:     {onnx_path}")
    print(f"ONNX size:     {size_kb:.2f} KB ({size_mb:.4f} MB) [budget < 15 MB]")
    print(f"Graph inputs:  {graph_inputs}")
    print(f"Graph outputs: {graph_outputs}")
    print(f"Opsets:        {opsets}")
    print(f"Schema path:   {schema_path} ({schema_path.stat().st_size / 1024:.2f} KB)")
    print("=" * 72)
    return onnx_path, schema_path


if __name__ == "__main__":
    run_export()
