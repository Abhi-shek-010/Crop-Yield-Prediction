"""Evaluation analytics and frontend JSON artifact builder.

Loads the trained winning model and preprocessor from ``models/``, evaluates
on the temporal holdout set, and exports ``web/artifacts/metrics.json`` and
``web/artifacts/test_records.json``.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    DATA_RAW_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    TARGET_COL,
    TEMPORAL_SPLIT_YEAR,
    USE_LOG_TARGET,
)
from src.data_loader import clean_data, get_temporal_split, load_raw_data
from src.features import engineer_features, inverse_transform_target
from src.train import compute_regression_metrics


def _get_git_commit_sha() -> str:
    """Return short git commit SHA from GITHUB_SHA env or local git, else 'unknown'."""
    gh_sha = os.environ.get("GITHUB_SHA", "").strip()
    if gh_sha:
        return gh_sha[:7]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _compute_feature_importances(
    model: Any,
    feature_names: list[str],
    X_test: np.ndarray,
    y_test_log: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute grouped (by parent feature) and detailed top-15 feature importances."""
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=np.float64)
    elif hasattr(model, "coef_"):
        raw_imp = np.abs(np.asarray(model.coef_, dtype=np.float64)).ravel()
    else:
        perm = permutation_importance(
            model,
            X_test,
            y_test_log,
            n_repeats=5,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        raw_imp = np.maximum(perm.importances_mean, 0.0)

    total = float(np.sum(raw_imp))
    if total <= 0.0:
        norm_imp = np.zeros_like(raw_imp)
    else:
        norm_imp = raw_imp / total

    # Detailed top 15
    detailed_pairs = sorted(
        zip(feature_names, norm_imp.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )[:15]
    detailed_list = [
        {"feature": name, "importance": round(float(score), 6)}
        for name, score in detailed_pairs
    ]

    # Grouped (collapse One-Hot columns back to parent categorical feature name)
    grouped: dict[str, float] = {}
    for name, score in zip(feature_names, norm_imp.tolist()):
        parent = name
        for cat_col in CATEGORICAL_COLS:
            prefix = f"{cat_col}__"
            if name.startswith(prefix):
                parent = cat_col
                break
        grouped[parent] = grouped.get(parent, 0.0) + float(score)

    grouped_pairs = sorted(grouped.items(), key=lambda x: x[1], reverse=True)[:15]
    grouped_list = [
        {"feature": name, "importance": round(float(score), 6)}
        for name, score in grouped_pairs
    ]
    return grouped_list, detailed_list


def _stratified_sample_indices(
    df: pd.DataFrame,
    group_col: str,
    target_n: int,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Sample up to target_n indices proportionally across groups."""
    n_total = len(df)
    if n_total <= target_n:
        return np.arange(n_total)

    rng = np.random.default_rng(seed)
    groups = df.groupby(group_col).indices
    chosen: list[int] = []

    # First guarantee at least 1 sample per group (up to target_n)
    for _, idxs in sorted(groups.items()):
        chosen.append(int(rng.choice(idxs)))

    if len(chosen) > target_n:
        return np.sort(rng.choice(chosen, size=target_n, replace=False))

    remaining_needed = target_n - len(chosen)
    chosen_set = set(chosen)
    remaining_pool = np.array([i for i in range(n_total) if i not in chosen_set])
    if remaining_needed > 0 and len(remaining_pool) > 0:
        extra = rng.choice(
            remaining_pool,
            size=min(remaining_needed, len(remaining_pool)),
            replace=False,
        )
        chosen.extend(extra.tolist())

    return np.sort(np.array(chosen, dtype=int))


def run_evaluation(
    data_path: Path = DATA_RAW_PATH,
    models_dir: Path = MODELS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    split_year: int = TEMPORAL_SPLIT_YEAR,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate winning model on temporal holdout set and write frontend JSONs."""
    model = joblib.load(models_dir / "best_model.joblib")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    with (models_dir / "leaderboard.json").open("r", encoding="utf-8") as f:
        lb_data = json.load(f)

    raw_df = load_raw_data(data_path)
    cleaned_df = clean_data(raw_df)
    _, test_df = get_temporal_split(cleaned_df, split_year=split_year)
    test_feat = engineer_features(test_df)

    X_test = preprocessor.transform(test_feat)
    y_test_raw = np.maximum(test_feat[TARGET_COL].to_numpy(dtype=np.float64), 0.0)
    y_test_log = np.log1p(y_test_raw)

    y_pred_log = model.predict(X_test)
    y_pred_raw = np.maximum(
        inverse_transform_target(y_pred_log, use_log=USE_LOG_TARGET),
        0.0,
    )

    if not np.isfinite(y_pred_raw).all():
        raise ValueError("Model produced non-finite predictions on temporal test set.")

    best_metrics = compute_regression_metrics(y_test_raw, y_pred_log)

    grouped_imp, detailed_imp = _compute_feature_importances(
        model, preprocessor.feature_names_, X_test, y_test_log
    )

    # Stratified sample (~400 points) for scatter plot
    scatter_idx = _stratified_sample_indices(test_df, "Crop", target_n=400, seed=RANDOM_SEED)
    actual_vs_predicted_sample = [
        {
            "actual_yield": round(float(y_test_raw[i]), 4),
            "predicted_yield": round(float(y_pred_raw[i]), 4),
            "crop": str(test_df.iloc[i]["Crop"]),
            "year": int(test_df.iloc[i]["Crop_Year"]),
        }
        for i in scatter_idx
    ]

    # Residual histogram on log error: log1p(actual) - log1p(predicted)
    log_errors = np.log1p(y_test_raw) - np.log1p(y_pred_raw)
    counts, bin_edges = np.histogram(log_errors, bins=25)
    residual_histogram = {
        "counts": [int(c) for c in counts.tolist()],
        "bin_edges": [round(float(e), 4) for e in bin_edges.tolist()],
    }

    # Per-crop performance (all crops sorted by test_count descending)
    eval_df = test_df.copy()
    eval_df["actual_yield"] = y_test_raw
    eval_df["predicted_yield"] = y_pred_raw
    eval_df["abs_error"] = np.abs(y_test_raw - y_pred_raw)
    eval_df["log_error"] = np.log1p(y_test_raw) - np.log1p(y_pred_raw)

    per_crop_performance: list[dict[str, Any]] = []
    for crop, grp in eval_df.groupby("Crop"):
        crop_rmsle = float(
            np.sqrt(mean_squared_error(np.log1p(grp["actual_yield"]), np.log1p(grp["predicted_yield"])))
        )
        crop_mae = float(mean_absolute_error(grp["actual_yield"], grp["predicted_yield"]))
        per_crop_performance.append(
            {
                "crop": str(crop),
                "test_count": int(len(grp)),
                "median_actual_yield": round(float(grp["actual_yield"].median()), 4),
                "rmsle": round(crop_rmsle, 6),
                "mae": round(crop_mae, 4),
            }
        )
    per_crop_performance.sort(key=lambda r: r["test_count"], reverse=True)

    metrics_payload = {
        "model_metadata": {
            "winning_model": lb_data["winning_model"],
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit_sha": _get_git_commit_sha(),
            "train_rows": lb_data["train_rows"],
            "test_rows": lb_data["test_rows"],
            "split_year": split_year,
            "target_transform": lb_data["target_transform"],
            "num_features": lb_data["num_features"],
        },
        "best_model_metrics": {
            "r2": best_metrics["r2"],
            "rmse": best_metrics["rmse"],
            "mae": best_metrics["mae"],
            "rmsle": best_metrics["rmsle"],
            "mape_clipped": best_metrics["mape_clipped"],
            "median_ape": best_metrics["median_ape"],
        },
        "leaderboard": lb_data["leaderboard"],
        "feature_importances": grouped_imp,
        "feature_importances_detailed": detailed_imp,
        "actual_vs_predicted_sample": actual_vs_predicted_sample,
        "residual_histogram": residual_histogram,
        "per_crop_performance": per_crop_performance,
    }

    # Representative held-out test records (~600 rows, <500 KB)
    record_idx = _stratified_sample_indices(test_df, "Crop", target_n=600, seed=RANDOM_SEED)
    test_records: list[dict[str, Any]] = []
    for idx_pos, i in enumerate(record_idx, start=1):
        row = eval_df.iloc[i]
        actual = float(row["actual_yield"])
        pred = float(row["predicted_yield"])
        abs_err = float(row["abs_error"])
        pct_err = (abs_err / actual * 100.0) if actual > 0.0 else 0.0
        test_records.append(
            {
                "id": int(idx_pos),
                "Crop": str(row["Crop"]),
                "Crop_Year": int(row["Crop_Year"]),
                "Season": str(row["Season"]),
                "State": str(row["State"]),
                "Area": round(float(row["Area"]), 2),
                "Annual_Rainfall": round(float(row["Annual_Rainfall"]), 2),
                "Fertilizer": round(float(row["Fertilizer"]), 2),
                "Pesticide": round(float(row["Pesticide"]), 2),
                "actual_yield": round(actual, 4),
                "predicted_yield": round(pred, 4),
                "abs_error": round(abs_err, 4),
                "pct_error": round(pct_err, 2),
                "log_error": round(float(row["log_error"]), 6),
            }
        )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = artifacts_dir / "metrics.json"
    records_path = artifacts_dir / "test_records.json"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    with records_path.open("w", encoding="utf-8") as f:
        json.dump(test_records, f, indent=2)

    print(f"Exported evaluation metrics to: {metrics_path} ({metrics_path.stat().st_size / 1024:.1f} KB)")
    print(f"Exported {len(test_records)} test records to: {records_path} ({records_path.stat().st_size / 1024:.1f} KB)")
    return metrics_payload, test_records


if __name__ == "__main__":
    run_evaluation()
