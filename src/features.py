"""Browser-portable feature engineering and preprocessing utilities.

All numeric transformations, imputations, scalings, and one-hot encodings
implemented here are deterministic and explicitly exported via
``PortablePreprocessor.export_schema()`` so ``web/js/inference.js`` can
reproduce the exact ``Float32Array`` feature vector in the browser.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_COLS, LEAKAGE_COLS, NUMERIC_COLS, USE_LOG_TARGET
from src.data_loader import normalize_string_series

ENGINEERED_NUMERIC_COLS: list[str] = [
    "Fertilizer_per_Ha",
    "Pesticide_per_Ha",
    "Log_Area",
    "Log_Fertilizer",
    "Log_Pesticide",
]

ALL_NUMERIC_COLS: list[str] = NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

ENGINEERED_FEATURE_SPECS: list[dict[str, str]] = [
    {"name": "Fertilizer_per_Ha", "formula": "Fertilizer / max(Area, 1e-6)"},
    {"name": "Pesticide_per_Ha", "formula": "Pesticide / max(Area, 1e-6)"},
    {"name": "Log_Area", "formula": "log1p(max(Area, 0))"},
    {"name": "Log_Fertilizer", "formula": "log1p(max(Fertilizer, 0))"},
    {"name": "Log_Pesticide", "formula": "log1p(max(Pesticide, 0))"},
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-grounded, browser-portable features from cleaned inputs."""
    out = df.copy()
    for leak_col in LEAKAGE_COLS:
        if leak_col in out.columns:
            raise ValueError(
                f"Leakage column '{leak_col}' detected in engineer_features input. "
                "Run clean_data() before feature engineering."
            )

    safe_area = np.maximum(out["Area"].astype(np.float64), 1e-6)
    safe_fert = np.maximum(out["Fertilizer"].astype(np.float64), 0.0)
    safe_pest = np.maximum(out["Pesticide"].astype(np.float64), 0.0)

    out["Fertilizer_per_Ha"] = safe_fert / safe_area
    out["Pesticide_per_Ha"] = safe_pest / safe_area
    out["Log_Area"] = np.log1p(np.maximum(out["Area"].astype(np.float64), 0.0))
    out["Log_Fertilizer"] = np.log1p(safe_fert)
    out["Log_Pesticide"] = np.log1p(safe_pest)
    return out


def transform_target(y: pd.Series | np.ndarray, use_log: bool = USE_LOG_TARGET) -> np.ndarray:
    """Transform raw target values for model training."""
    arr = np.asarray(y, dtype=np.float64)
    if use_log:
        return np.log1p(np.maximum(arr, 0.0))
    return arr


def inverse_transform_target(
    y_pred: pd.Series | np.ndarray,
    use_log: bool = USE_LOG_TARGET,
) -> np.ndarray:
    """Invert target transformation back to original Yield units."""
    arr = np.asarray(y_pred, dtype=np.float64)
    if use_log:
        return np.maximum(np.expm1(arr), 0.0)
    return np.maximum(arr, 0.0)


class PortablePreprocessor:
    """Deterministic, JSON-serializable preprocessor producing ``float32`` matrices.

    - Numeric columns: median-imputed (fit on train only) and optionally
      standardized using population ``mean`` and ``std`` (``ddof=0``).
    - Categorical columns: normalized strings one-hot encoded against fixed
      training-derived category lists; unseen categories map safely to all zeros.
    """

    def __init__(
        self,
        numeric_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
        scale_numeric: bool = True,
    ) -> None:
        self.numeric_cols: list[str] = list(
            numeric_cols if numeric_cols is not None else ALL_NUMERIC_COLS
        )
        self.categorical_cols: list[str] = list(
            categorical_cols if categorical_cols is not None else CATEGORICAL_COLS
        )
        self.scale_numeric: bool = scale_numeric

        self.medians_: dict[str, float] = {}
        self.means_: dict[str, float] = {}
        self.stds_: dict[str, float] = {}
        self.categories_: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []
        self._is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> PortablePreprocessor:
        """Fit imputation medians, scaling stats, and category vocabularies on train data."""
        for leak_col in LEAKAGE_COLS:
            if leak_col in df.columns:
                raise ValueError(f"Leakage column '{leak_col}' must not be present during fit().")

        self.medians_ = {}
        self.means_ = {}
        self.stds_ = {}
        self.categories_ = {}
        self.feature_names_ = []

        for col in self.numeric_cols:
            if col not in df.columns:
                raise ValueError(f"Numeric column '{col}' missing from DataFrame.")
            series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            median_val = float(series.median())
            if np.isnan(median_val):
                median_val = 0.0
            filled = series.fillna(median_val).to_numpy(dtype=np.float64)
            mean_val = float(np.mean(filled))
            std_val = float(np.std(filled, ddof=0))
            if std_val == 0.0 or np.isnan(std_val):
                std_val = 1.0

            self.medians_[col] = median_val
            self.means_[col] = mean_val
            self.stds_[col] = std_val
            self.feature_names_.append(col)

        for col in self.categorical_cols:
            if col not in df.columns:
                raise ValueError(f"Categorical column '{col}' missing from DataFrame.")
            norm = normalize_string_series(df[col].dropna())
            cats = sorted(norm[norm != ""].unique().tolist())
            self.categories_[col] = cats
            for cat in cats:
                self.feature_names_.append(f"{col}__{cat}")

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame into a finite ``np.float32`` feature matrix."""
        if not self._is_fitted:
            raise RuntimeError("PortablePreprocessor must be fitted before calling transform().")

        n_rows = len(df)
        n_features = len(self.feature_names_)
        matrix = np.zeros((n_rows, n_features), dtype=np.float32)

        col_offset = 0
        for col in self.numeric_cols:
            if col not in df.columns:
                raise ValueError(f"Numeric column '{col}' missing from DataFrame.")
            series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            vals = series.fillna(self.medians_[col]).to_numpy(dtype=np.float64)
            if self.scale_numeric:
                vals = (vals - self.means_[col]) / self.stds_[col]
            matrix[:, col_offset] = vals.astype(np.float32)
            col_offset += 1

        for col in self.categorical_cols:
            if col not in df.columns:
                raise ValueError(f"Categorical column '{col}' missing from DataFrame.")
            cats = self.categories_[col]
            cat_to_idx = {cat: idx for idx, cat in enumerate(cats)}
            norm_vals = normalize_string_series(df[col].fillna(""))
            for row_idx, val in enumerate(norm_vals):
                cat_idx = cat_to_idx.get(val)
                if cat_idx is not None:
                    matrix[row_idx, col_offset + cat_idx] = 1.0
            col_offset += len(cats)

        if not np.isfinite(matrix).all():
            raise ValueError("Transformed feature matrix contains NaN or Inf values.")

        return matrix

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on ``df`` and return the transformed ``np.float32`` matrix."""
        return self.fit(df).transform(df)

    def export_schema(self) -> dict[str, Any]:
        """Export full preprocessing metadata for 1-to-1 JavaScript reproduction."""
        if not self._is_fitted:
            raise RuntimeError("PortablePreprocessor must be fitted before exporting schema.")

        return {
            "version": "1.0",
            "dtype": "float32",
            "scale_numeric": self.scale_numeric,
            "target_transform": "log1p" if USE_LOG_TARGET else "identity",
            "numeric_cols": list(self.numeric_cols),
            "categorical_cols": list(self.categorical_cols),
            "engineered_features": list(ENGINEERED_FEATURE_SPECS),
            "numeric_stats": {
                col: {
                    "median": self.medians_[col],
                    "mean": self.means_[col],
                    "std": self.stds_[col],
                }
                for col in self.numeric_cols
            },
            "categories": {
                col: list(cats) for col, cats in self.categories_.items()
            },
            "feature_names": list(self.feature_names_),
            "num_features": len(self.feature_names_),
        }
