"""Unit and integration tests for Phase 2 data loading, cleaning, and features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATEGORICAL_COLS,
    DATA_RAW_PATH,
    LEAKAGE_COLS,
    REQUIRED_RAW_COLS,
    TARGET_COL,
    TEMPORAL_SPLIT_YEAR,
    YEAR_COL,
)
from src.data_loader import (
    clean_data,
    get_temporal_split,
    load_raw_data,
    normalize_string_series,
)
from src.features import (
    ALL_NUMERIC_COLS,
    PortablePreprocessor,
    engineer_features,
    inverse_transform_target,
    transform_target,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_raw_data(DATA_RAW_PATH)


@pytest.fixture(scope="module")
def cleaned_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    return clean_data(raw_df)


def test_raw_csv_loads_and_matches_schema(raw_df: pd.DataFrame) -> None:
    assert raw_df.shape == (19689, 10)
    for col in REQUIRED_RAW_COLS:
        assert col in raw_df.columns
    for leak_col in LEAKAGE_COLS:
        assert leak_col in raw_df.columns


def test_leakage_columns_absent_from_train_and_test(cleaned_df: pd.DataFrame) -> None:
    for leak_col in LEAKAGE_COLS:
        assert leak_col not in cleaned_df.columns

    train_df, test_df = get_temporal_split(cleaned_df, TEMPORAL_SPLIT_YEAR)
    train_feat = engineer_features(train_df)
    test_feat = engineer_features(test_df)

    for leak_col in LEAKAGE_COLS:
        assert leak_col not in train_feat.columns
        assert leak_col not in test_feat.columns

    prep = PortablePreprocessor().fit(train_feat)
    X_train = prep.transform(train_feat)
    X_test = prep.transform(test_feat)

    assert X_train.shape[1] == len(prep.feature_names_)
    assert X_test.shape[1] == len(prep.feature_names_)
    for name in prep.feature_names_:
        assert all(leak_col.lower() not in name.lower() for leak_col in LEAKAGE_COLS)


def test_engineer_features_rejects_leakage_column(raw_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Leakage column"):
        engineer_features(raw_df.head(5))


def test_whitespace_normalization_and_coconut_preserved(cleaned_df: pd.DataFrame) -> None:
    sample = pd.Series(["Kharif   ", " Whole Year ", "Other  Rabi pulses", "Assam"])
    normalized = normalize_string_series(sample)
    assert normalized.tolist() == ["Kharif", "Whole Year", "Other Rabi pulses", "Assam"]

    for col in CATEGORICAL_COLS:
        vals = cleaned_df[col]
        assert (vals == vals.str.strip()).all()
        assert not vals.str.contains(r"\s{2,}", regex=True).any()

    # Legitimate high-yield Coconut records must not be clipped or dropped
    coconut_df = cleaned_df[cleaned_df["Crop"] == "Coconut"]
    assert len(coconut_df) == 172
    assert coconut_df[TARGET_COL].max() == pytest.approx(21105.0)


def test_temporal_split_zero_year_overlap(cleaned_df: pd.DataFrame) -> None:
    train_df, test_df = get_temporal_split(cleaned_df, TEMPORAL_SPLIT_YEAR)
    assert len(train_df) + len(test_df) == len(cleaned_df)
    assert int(train_df[YEAR_COL].max()) < int(test_df[YEAR_COL].min())
    assert int(train_df[YEAR_COL].max()) == TEMPORAL_SPLIT_YEAR - 1
    assert int(test_df[YEAR_COL].min()) == TEMPORAL_SPLIT_YEAR
    assert set(train_df[YEAR_COL]).isdisjoint(set(test_df[YEAR_COL]))


def test_portable_preprocessor_output_unseen_cats_and_schema(cleaned_df: pd.DataFrame) -> None:
    train_df, test_df = get_temporal_split(cleaned_df, TEMPORAL_SPLIT_YEAR)
    train_feat = engineer_features(train_df)
    test_feat = engineer_features(test_df)

    prep = PortablePreprocessor().fit(train_feat)
    X_train = prep.transform(train_feat)
    X_test = prep.transform(test_feat)

    assert X_train.dtype == np.float32
    assert X_test.dtype == np.float32
    assert np.isfinite(X_train).all()
    assert np.isfinite(X_test).all()

    # Edge case: unseen categories + NaN/Inf numeric values
    edge_df = test_feat.iloc[:3].copy()
    edge_df.loc[edge_df.index[0], "Crop"] = "Dragonfruit_Unseen"
    edge_df.loc[edge_df.index[1], "Season"] = "Monsoon_Unseen"
    edge_df.loc[edge_df.index[2], "State"] = "Atlantis_Unseen"
    edge_df.loc[edge_df.index[0], "Annual_Rainfall"] = np.nan
    edge_df.loc[edge_df.index[1], "Fertilizer_per_Ha"] = np.inf

    X_edge = prep.transform(edge_df)
    assert X_edge.dtype == np.float32
    assert X_edge.shape == (3, len(prep.feature_names_))
    assert np.isfinite(X_edge).all()

    # Unseen Crop on row 0 -> all Crop__* indicators must be 0.0
    crop_indices = [i for i, n in enumerate(prep.feature_names_) if n.startswith("Crop__")]
    assert np.all(X_edge[0, crop_indices] == 0.0)

    # JSON-serializable schema check
    schema = prep.export_schema()
    serialized = json.dumps(schema)
    parsed = json.loads(serialized)
    assert parsed["num_features"] == len(parsed["feature_names"]) == X_train.shape[1]
    assert parsed["numeric_cols"] == ALL_NUMERIC_COLS
    assert set(parsed["categories"].keys()) == set(CATEGORICAL_COLS)


def test_target_log1p_expm1_roundtrip(cleaned_df: pd.DataFrame) -> None:
    y = cleaned_df[TARGET_COL].to_numpy()
    y_log = transform_target(y, use_log=True)
    y_back = inverse_transform_target(y_log, use_log=True)

    assert np.isfinite(y_log).all()
    assert np.allclose(y, y_back, rtol=1e-6, atol=1e-6)
    assert inverse_transform_target(transform_target(np.array([0.0]), use_log=True), use_log=True)[0] == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
