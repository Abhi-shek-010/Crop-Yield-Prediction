"""Automated tests for Phase 3 training, evaluation, and frontend artifacts."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, MODELS_DIR


def test_metrics_json_exists_and_schema_valid() -> None:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    assert metrics_path.exists(), f"Missing {metrics_path}"

    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    required_keys = [
        "model_metadata",
        "best_model_metrics",
        "leaderboard",
        "feature_importances",
        "actual_vs_predicted_sample",
        "residual_histogram",
        "per_crop_performance",
    ]
    for key in required_keys:
        assert key in metrics and len(metrics[key]) > 0, f"Missing or empty key: {key}"

    best = metrics["best_model_metrics"]
    for metric_name in ("r2", "rmse", "mae", "rmsle", "mape_clipped"):
        assert metric_name in best
        assert math.isfinite(best[metric_name])


def test_winning_model_beats_ridge_baseline() -> None:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    with metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    leaderboard = metrics["leaderboard"]
    by_name = {row["model_name"]: row for row in leaderboard}
    assert "Ridge" in by_name
    assert len(leaderboard) >= 4

    winner_name = metrics["model_metadata"]["winning_model"]
    winner = by_name[winner_name]
    ridge = by_name["Ridge"]

    assert winner["holdout_rmsle"] < ridge["holdout_rmsle"]
    assert winner["holdout_r2"] > ridge["holdout_r2"]
    assert winner["holdout_r2"] > 0.70


def test_test_records_json_valid_and_compact() -> None:
    records_path = ARTIFACTS_DIR / "test_records.json"
    assert records_path.exists(), f"Missing {records_path}"
    assert records_path.stat().st_size < 500 * 1024, "test_records.json exceeds 500 KB budget"

    with records_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    assert isinstance(records, list)
    assert 400 <= len(records) <= 1000

    required_fields = {
        "id",
        "Crop",
        "Crop_Year",
        "Season",
        "State",
        "Area",
        "Annual_Rainfall",
        "Fertilizer",
        "Pesticide",
        "actual_yield",
        "predicted_yield",
        "abs_error",
        "pct_error",
        "log_error",
    }
    for row in records:
        assert required_fields.issubset(row.keys())
        assert math.isfinite(row["predicted_yield"])
        assert row["predicted_yield"] >= 0.0
        assert math.isfinite(row["actual_yield"])
        assert row["abs_error"] >= 0.0


def test_saved_model_artifacts_present() -> None:
    assert (MODELS_DIR / "best_model.joblib").exists()
    assert (MODELS_DIR / "preprocessor.joblib").exists()
    assert (MODELS_DIR / "leaderboard.json").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
