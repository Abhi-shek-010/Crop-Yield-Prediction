"""Multi-model training, 5-fold CV, and temporal holdout benchmarking pipeline.

Trains Ridge, RandomForestRegressor, HistGradientBoostingRegressor,
LGBMRegressor, and XGBRegressor on log1p(Yield), evaluates all metrics back
on the original Yield scale (expm1) and log scale (RMSLE), selects the
winning model by lowest temporal holdout RMSLE, and persists artifacts to
``models/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from src.config import (
    DATA_RAW_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    TARGET_COL,
    TEMPORAL_SPLIT_YEAR,
    USE_LOG_TARGET,
)
from src.data_loader import clean_data, get_temporal_split, load_raw_data
from src.features import (
    PortablePreprocessor,
    engineer_features,
    inverse_transform_target,
    transform_target,
)


def compute_regression_metrics(
    y_true_raw: np.ndarray,
    y_pred_log: np.ndarray,
    use_log_target: bool = USE_LOG_TARGET,
) -> dict[str, float]:
    """Compute original-scale and log-scale regression metrics safely."""
    y_true = np.maximum(np.asarray(y_true_raw, dtype=np.float64), 0.0)
    y_pred = inverse_transform_target(y_pred_log, use_log=use_log_target)
    y_pred = np.maximum(y_pred, 0.0)

    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))))

    pos_mask = y_true > 0.0
    if np.any(pos_mask):
        ape = np.abs(y_true[pos_mask] - y_pred[pos_mask]) / y_true[pos_mask] * 100.0
        median_ape = float(np.median(ape))
        mape_clipped = float(np.mean(np.minimum(ape, 500.0)))
    else:
        median_ape = 0.0
        mape_clipped = 0.0

    return {
        "r2": round(r2, 6),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "rmsle": round(rmsle, 6),
        "median_ape": round(median_ape, 4),
        "mape_clipped": round(mape_clipped, 4),
    }


def get_candidate_models(random_seed: int = RANDOM_SEED) -> dict[str, Callable[[], Any]]:
    """Return compact, deterministic candidate regressors for benchmarking."""
    return {
        "Ridge": lambda: Ridge(alpha=1.0, random_state=random_seed),
        "RandomForestRegressor": lambda: RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=random_seed,
        ),
        "HistGradientBoostingRegressor": lambda: HistGradientBoostingRegressor(
            max_iter=300,
            max_depth=8,
            learning_rate=0.06,
            min_samples_leaf=20,
            random_state=random_seed,
        ),
        "LGBMRegressor": lambda: LGBMRegressor(
            n_estimators=350,
            max_depth=8,
            num_leaves=45,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_seed,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBRegressor": lambda: XGBRegressor(
            n_estimators=350,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_seed,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def run_training_pipeline(
    data_path: Path = DATA_RAW_PATH,
    models_dir: Path = MODELS_DIR,
    split_year: int = TEMPORAL_SPLIT_YEAR,
    random_seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Run leak-free CV + temporal holdout benchmarking and save the best model."""
    total_start = time.perf_counter()

    raw_df = load_raw_data(data_path)
    cleaned_df = clean_data(raw_df)
    train_df, test_df = get_temporal_split(cleaned_df, split_year=split_year)

    train_feat = engineer_features(train_df)
    test_feat = engineer_features(test_df)

    y_train_raw = train_feat[TARGET_COL].to_numpy(dtype=np.float64)
    y_test_raw = test_feat[TARGET_COL].to_numpy(dtype=np.float64)
    y_train_log = transform_target(y_train_raw, use_log=USE_LOG_TARGET)

    # Precompute leak-free 5-fold CV splits (preprocessor fit inside each fold)
    kf = KFold(n_splits=5, shuffle=True, random_state=random_seed)
    cv_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, val_idx in kf.split(train_feat):
        fold_prep = PortablePreprocessor().fit(train_feat.iloc[tr_idx])
        X_tr_fold = fold_prep.transform(train_feat.iloc[tr_idx])
        X_val_fold = fold_prep.transform(train_feat.iloc[val_idx])
        cv_folds.append((X_tr_fold, y_train_log[tr_idx], X_val_fold, y_train_raw[val_idx]))

    # Fit final preprocessor strictly on full training split
    full_prep = PortablePreprocessor().fit(train_feat)
    X_train = full_prep.transform(train_feat)
    X_test = full_prep.transform(test_feat)

    candidates = get_candidate_models(random_seed=random_seed)
    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    print("=" * 78)
    print("PHASE 3: MULTI-MODEL TRAINING & TEMPORAL HOLDOUT BENCHMARKING")
    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)} | Features: {X_train.shape[1]}")
    print("=" * 78)

    for name, builder in candidates.items():
        model_start = time.perf_counter()

        # 5-fold CV
        cv_rmsle_scores: list[float] = []
        cv_r2_scores: list[float] = []
        base_est = builder()
        for X_tr_f, y_tr_f, X_val_f, y_val_raw_f in cv_folds:
            est = clone(base_est)
            est.fit(X_tr_f, y_tr_f)
            val_pred_log = est.predict(X_val_f)
            fold_metrics = compute_regression_metrics(y_val_raw_f, val_pred_log)
            cv_rmsle_scores.append(fold_metrics["rmsle"])
            cv_r2_scores.append(fold_metrics["r2"])

        # Full train fit & temporal holdout evaluation
        fit_start = time.perf_counter()
        final_model = builder()
        final_model.fit(X_train, y_train_log)
        fit_time_sec = time.perf_counter() - fit_start

        test_pred_log = final_model.predict(X_test)
        holdout_metrics = compute_regression_metrics(y_test_raw, test_pred_log)
        total_model_sec = time.perf_counter() - model_start

        entry = {
            "model_name": name,
            "cv_rmsle_mean": round(float(np.mean(cv_rmsle_scores)), 6),
            "cv_rmsle_std": round(float(np.std(cv_rmsle_scores)), 6),
            "cv_r2_mean": round(float(np.mean(cv_r2_scores)), 6),
            "cv_r2_std": round(float(np.std(cv_r2_scores)), 6),
            "holdout_r2": holdout_metrics["r2"],
            "holdout_rmse": holdout_metrics["rmse"],
            "holdout_mae": holdout_metrics["mae"],
            "holdout_rmsle": holdout_metrics["rmsle"],
            "holdout_median_ape": holdout_metrics["median_ape"],
            "holdout_mape_clipped": holdout_metrics["mape_clipped"],
            "fit_time_sec": round(fit_time_sec, 3),
            "runtime_sec": round(total_model_sec, 3),
        }
        leaderboard.append(entry)
        fitted_models[name] = final_model

        print(
            f"{name:30s} | CV RMSLE: {entry['cv_rmsle_mean']:.4f}±{entry['cv_rmsle_std']:.4f} "
            f"| Holdout RMSLE: {entry['holdout_rmsle']:.4f} | R2: {entry['holdout_r2']:.4f} "
            f"| MAE: {entry['holdout_mae']:.2f} | Time: {entry['runtime_sec']:.2f}s"
        )

    # Sort by lowest holdout_rmsle, tie-break by highest holdout_r2
    leaderboard.sort(key=lambda row: (row["holdout_rmsle"], -row["holdout_r2"]))
    winner_name = leaderboard[0]["model_name"]
    winner_model = fitted_models[winner_name]

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_model, models_dir / "best_model.joblib")
    joblib.dump(full_prep, models_dir / "preprocessor.joblib")

    summary = {
        "winning_model": winner_name,
        "selection_criterion": "lowest temporal holdout rmsle (tie-breaker: highest r2)",
        "random_seed": random_seed,
        "split_year": split_year,
        "target_transform": "log1p" if USE_LOG_TARGET else "identity",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "num_features": int(X_train.shape[1]),
        "total_pipeline_runtime_sec": round(time.perf_counter() - total_start, 3),
        "leaderboard": leaderboard,
    }
    with (models_dir / "leaderboard.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("-" * 78)
    print(f"WINNER: {winner_name} (Holdout RMSLE={leaderboard[0]['holdout_rmsle']:.6f}, R2={leaderboard[0]['holdout_r2']:.6f})")
    print(f"Total pipeline runtime: {summary['total_pipeline_runtime_sec']:.2f}s")
    print(f"Saved model & artifacts to: {models_dir}")
    print("=" * 78)
    return summary


if __name__ == "__main__":
    run_training_pipeline()
