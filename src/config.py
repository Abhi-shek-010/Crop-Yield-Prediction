"""Central configuration for the Crop Yield Prediction MLOps pipeline."""

from __future__ import annotations

from pathlib import Path

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_RAW_PATH: Path = PROJECT_ROOT / "data" / "raw" / "crop_yield.csv"
MODELS_DIR: Path = PROJECT_ROOT / "models"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "web" / "artifacts"

# Reproducibility
RANDOM_SEED: int = 42

# Schema & Leakage Definitions (verified in Phase 1 EDA)
TARGET_COL: str = "Yield"
LEAKAGE_COLS: list[str] = ["Production"]
YEAR_COL: str = "Crop_Year"

CATEGORICAL_COLS: list[str] = ["Crop", "Season", "State"]
NUMERIC_COLS: list[str] = [
    "Crop_Year",
    "Area",
    "Annual_Rainfall",
    "Fertilizer",
    "Pesticide",
]

REQUIRED_RAW_COLS: list[str] = CATEGORICAL_COLS + NUMERIC_COLS + [TARGET_COL]

# Temporal Holdout Split:
# Years 1997-2016 (16,440 rows, 83.50%) -> train
# Years 2017-2020 (3,249 rows, 16.50%) -> temporal test
TEMPORAL_SPLIT_YEAR: int = 2017

# Target Transformation:
# Global Yield has skewness=12.7853; log1p/expm1 stabilizes training while
# preserving legitimate high-tonnage crops such as Coconut.
USE_LOG_TARGET: bool = True
