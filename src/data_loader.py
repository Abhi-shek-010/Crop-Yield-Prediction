"""Data loading, cleaning, and leakage-free temporal splitting utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    DATA_RAW_PATH,
    LEAKAGE_COLS,
    REQUIRED_RAW_COLS,
    TEMPORAL_SPLIT_YEAR,
    YEAR_COL,
    TARGET_COL,
)


def normalize_string_series(series: pd.Series) -> pd.Series:
    """Strip leading/trailing whitespace and collapse repeated internal spaces."""
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )


def load_raw_data(path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Load raw CSV dataset and validate that all required columns exist."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_RAW_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in raw dataset: {missing_cols}")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw dataset by dropping leakage columns, normalizing strings,
    deduplicating, and filtering physically invalid records.

    Note on extreme target values:
        High-yield crops such as Coconut (median ~8,466, max 21,105) are
        agronomically valid rather than data errors. Instead of global outlier
        capping/removal that would distort those crops, only physically invalid
        records (Area <= 0, Yield < 0, negative inputs, null targets) are
        filtered, and target skewness is handled via log1p transformation.
    """
    cleaned = df.copy()

    # 1. Drop target-derived leakage columns (e.g., Production)
    cols_to_drop = [col for col in LEAKAGE_COLS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    # 2. Normalize whitespace on all string/categorical columns
    str_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        cleaned[col] = normalize_string_series(cleaned[col])

    # 3. Remove exact duplicate rows
    cleaned = cleaned.drop_duplicates()

    # 4. Filter invalid / null records
    cleaned = cleaned.dropna(subset=[TARGET_COL, "Area", YEAR_COL])
    cleaned = cleaned[(cleaned["Area"] > 0) & (cleaned[TARGET_COL] >= 0)]

    for non_neg_col in ("Annual_Rainfall", "Fertilizer", "Pesticide"):
        if non_neg_col in cleaned.columns:
            cleaned = cleaned[cleaned[non_neg_col].isna() | (cleaned[non_neg_col] >= 0)]

    return cleaned.reset_index(drop=True)


def get_temporal_split(
    df: pd.DataFrame,
    split_year: int = TEMPORAL_SPLIT_YEAR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset into strictly chronological train (< split_year) and
    temporal holdout test (>= split_year) DataFrames.
    """
    if YEAR_COL not in df.columns:
        raise ValueError(f"Year column '{YEAR_COL}' not found in DataFrame.")

    train_df = df[df[YEAR_COL] < split_year].copy().reset_index(drop=True)
    test_df = df[df[YEAR_COL] >= split_year].copy().reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Temporal split at {split_year} produced an empty partition: "
            f"train={len(train_df)}, test={len(test_df)}"
        )

    max_train_year = int(train_df[YEAR_COL].max())
    min_test_year = int(test_df[YEAR_COL].min())
    assert max_train_year < min_test_year, (
        f"Temporal leakage detected: max_train_year={max_train_year} >= "
        f"min_test_year={min_test_year}"
    )

    return train_df, test_df
