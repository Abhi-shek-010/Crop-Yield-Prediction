"""Programmatic Data Audit & Automated EDA for the Crop Yield Prediction dataset.

Loads ``data/raw/crop_yield.csv``, performs schema, data quality, target
distribution, leakage, and temporal/range audits, prints a structured summary
to stdout, and exports a frontend-ready JSON summary to
``web/artifacts/eda_summary.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "crop_yield.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "web" / "artifacts" / "eda_summary.json"


def _round_float(value: float | int | np.number, decimals: int = 4) -> float:
    """Convert numeric value to a rounded Python float."""
    if pd.isna(value):
        return 0.0
    return round(float(value), decimals)


def compute_distribution_stats(series: pd.Series) -> dict[str, float]:
    """Compute summary distribution statistics for a numeric series."""
    clean = series.dropna().astype(float)
    return {
        "count": int(clean.shape[0]),
        "min": _round_float(clean.min(), 4),
        "median": _round_float(clean.median(), 4),
        "mean": _round_float(clean.mean(), 4),
        "p95": _round_float(clean.quantile(0.95), 4),
        "p99": _round_float(clean.quantile(0.99), 4),
        "max": _round_float(clean.max(), 4),
        "skewness": _round_float(clean.skew(), 4),
    }


def audit_categorical_strings(df: pd.DataFrame) -> dict[str, Any]:
    """Detect leading/trailing whitespace, internal multi-spaces, and casing issues."""
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    issues: dict[str, Any] = {}
    for col in cat_cols:
        s = df[col].dropna().astype(str)
        leading_trailing = int((s != s.str.strip()).sum())
        multi_space = int(s.str.contains(r"\s{2,}", regex=True).sum())
        raw_unique = int(s.nunique())
        stripped_unique = int(s.str.strip().nunique())
        lower_unique = int(s.str.strip().str.lower().nunique())
        casing_collisions = stripped_unique - lower_unique
        issues[col] = {
            "raw_unique": raw_unique,
            "stripped_unique": stripped_unique,
            "lower_unique": lower_unique,
            "rows_with_leading_or_trailing_whitespace": leading_trailing,
            "rows_with_multiple_internal_spaces": multi_space,
            "casing_collision_count": int(casing_collisions),
        }
    return issues


def audit_leakage(df: pd.DataFrame) -> dict[str, Any]:
    """Check for target-derived leakage columns such as Production."""
    leakage_candidates = [
        col for col in df.columns if col.strip().lower() in {"production", "total_production"}
    ]
    result: dict[str, Any] = {
        "leakage_columns_detected": leakage_candidates,
        "has_production_column": "Production" in df.columns,
    }

    if {"Production", "Area", "Yield"}.issubset(df.columns):
        valid = df[(df["Area"] > 0) & df["Production"].notna() & df["Yield"].notna()].copy()
        ratio = valid["Production"] / valid["Area"]
        abs_diff = (ratio - valid["Yield"]).abs()
        corr = valid["Yield"].corr(ratio)
        exact_match_1e2 = int((abs_diff <= 1e-2).sum())
        exact_match_1e1 = int((abs_diff <= 1e-1).sum())
        result.update(
            {
                "evaluated_rows": int(valid.shape[0]),
                "pearson_corr_production_div_area_vs_yield": _round_float(corr, 6),
                "mean_abs_diff": _round_float(abs_diff.mean(), 4),
                "median_abs_diff": _round_float(abs_diff.median(), 6),
                "max_abs_diff": _round_float(abs_diff.max(), 4),
                "rows_within_0_01": exact_match_1e2,
                "rows_within_0_10": exact_match_1e1,
                "pct_within_0_10": _round_float(100.0 * exact_match_1e1 / max(len(valid), 1), 2),
                "verdict": (
                    "CRITICAL LEAKAGE: Production is directly related to Yield * Area "
                    "and MUST be dropped before modeling."
                ),
            }
        )
    return result


def audit_numeric_ranges(df: pd.DataFrame) -> dict[str, Any]:
    """Check zero and negative values on key numeric columns and year coverage."""
    targets = {
        "Area": "Area",
        "Yield": "Yield",
        "Annual_Rainfall": "Annual_Rainfall",
        "Fertilizer": "Fertilizer",
        "Pesticide": "Pesticide",
    }
    checks: dict[str, Any] = {}
    for label, col in targets.items():
        if col not in df.columns:
            continue
        s = df[col].dropna()
        checks[label] = {
            "zero_count": int((s == 0).sum()),
            "negative_count": int((s < 0).sum()),
            "min": _round_float(s.min(), 4),
            "max": _round_float(s.max(), 4),
        }

    year_info: dict[str, Any] = {}
    if "Crop_Year" in df.columns:
        years = df["Crop_Year"].dropna().astype(int)
        year_counts = years.value_counts().sort_index()
        year_info = {
            "min_year": int(years.min()),
            "max_year": int(years.max()),
            "unique_years": int(years.nunique()),
            "years_with_low_records_lt_100": {
                int(y): int(c) for y, c in year_counts.items() if c < 100
            },
        }
    return {"numeric_checks": checks, "temporal_coverage": year_info}


def build_eda_summary(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full audit and build both detailed audit report and frontend JSON summary."""
    shape_rows, shape_cols = df.shape
    memory_mb = _round_float(df.memory_usage(deep=True).sum() / (1024 ** 2), 4)
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicate_rows = int(df.duplicated().sum())

    cat_audit = audit_categorical_strings(df)
    leakage_audit = audit_leakage(df)
    range_audit = audit_numeric_ranges(df)

    # Clean stripped copies for reliable grouping in summary tables
    df_clean = df.copy()
    for col in df_clean.select_dtypes(include=["object", "string"]).columns:
        df_clean[col] = df_clean[col].astype(str).str.strip()

    global_yield_stats = compute_distribution_stats(df_clean["Yield"])
    per_crop_yield_stats = {
        crop: compute_distribution_stats(group["Yield"])
        for crop, group in df_clean.groupby("Crop")
    }

    # 1. dataset_overview
    years = df_clean["Crop_Year"].dropna().astype(int)
    dataset_overview = {
        "rows": int(shape_rows),
        "columns": int(shape_cols),
        "column_names": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage_mb": memory_mb,
        "year_range": {
            "min_year": int(years.min()),
            "max_year": int(years.max()),
            "unique_years": int(years.nunique()),
        },
        "unique_counts": {
            "crops": int(df_clean["Crop"].nunique()),
            "states": int(df_clean["State"].nunique()),
            "seasons": int(df_clean["Season"].nunique()),
        },
        "target_distribution": global_yield_stats,
    }

    # 2. yield_by_year
    yearly = (
        df_clean.groupby("Crop_Year", as_index=False)["Yield"]
        .agg(median_yield="median", mean_yield="mean", record_count="count")
        .sort_values("Crop_Year")
    )
    yield_by_year = [
        {
            "year": int(row["Crop_Year"]),
            "median_yield": _round_float(row["median_yield"], 4),
            "mean_yield": _round_float(row["mean_yield"], 4),
            "record_count": int(row["record_count"]),
        }
        for _, row in yearly.iterrows()
    ]

    # 3. top_crops_by_area (top 15)
    crops_agg = (
        df_clean.groupby("Crop", as_index=False)
        .agg(
            total_area=("Area", "sum"),
            median_yield=("Yield", "median"),
            mean_yield=("Yield", "mean"),
            record_count=("Yield", "count"),
        )
        .sort_values("total_area", ascending=False)
        .head(15)
    )
    top_crops_by_area = [
        {
            "crop": str(row["Crop"]),
            "total_area": _round_float(row["total_area"], 2),
            "median_yield": _round_float(row["median_yield"], 4),
            "mean_yield": _round_float(row["mean_yield"], 4),
            "record_count": int(row["record_count"]),
        }
        for _, row in crops_agg.iterrows()
    ]

    # 4. state_summary
    states_agg = (
        df_clean.groupby("State", as_index=False)
        .agg(
            avg_rainfall=("Annual_Rainfall", "mean"),
            median_yield=("Yield", "median"),
            mean_yield=("Yield", "mean"),
            record_count=("Yield", "count"),
        )
        .sort_values("record_count", ascending=False)
    )
    state_summary = [
        {
            "state": str(row["State"]),
            "avg_rainfall": _round_float(row["avg_rainfall"], 2),
            "median_yield": _round_float(row["median_yield"], 4),
            "mean_yield": _round_float(row["mean_yield"], 4),
            "record_count": int(row["record_count"]),
        }
        for _, row in states_agg.iterrows()
    ]

    # 5. season_distribution
    seasons_agg = (
        df_clean.groupby("Season", as_index=False)
        .agg(
            record_count=("Yield", "count"),
            median_yield=("Yield", "median"),
            mean_yield=("Yield", "mean"),
        )
        .sort_values("record_count", ascending=False)
    )
    season_distribution = [
        {
            "season": str(row["Season"]),
            "record_count": int(row["record_count"]),
            "median_yield": _round_float(row["median_yield"], 4),
            "mean_yield": _round_float(row["mean_yield"], 4),
        }
        for _, row in seasons_agg.iterrows()
    ]

    # 6. data_quality_flags
    data_quality_flags: list[dict[str, Any]] = []
    if leakage_audit.get("has_production_column"):
        data_quality_flags.append(
            {
                "id": "leakage_production_column",
                "severity": "critical",
                "description": (
                    "Column 'Production' is present and mathematically tied to Yield * Area "
                    f"(Pearson r={leakage_audit.get('pearson_corr_production_div_area_vs_yield')}). "
                    "Must be excluded from features."
                ),
                "action_phase_2": "Drop 'Production' before feature engineering and model training.",
            }
        )

    whitespace_cols = {
        col: info["rows_with_leading_or_trailing_whitespace"]
        for col, info in cat_audit.items()
        if info["rows_with_leading_or_trailing_whitespace"] > 0
        or info["rows_with_multiple_internal_spaces"] > 0
    }
    if whitespace_cols:
        data_quality_flags.append(
            {
                "id": "categorical_whitespace_anomalies",
                "severity": "warning",
                "description": (
                    "Leading/trailing or repeated internal whitespace detected in categorical "
                    f"columns: {whitespace_cols}."
                ),
                "action_phase_2": "Apply .str.strip() and collapse internal whitespace in preprocessing.",
            }
        )

    zero_yield = range_audit["numeric_checks"].get("Yield", {}).get("zero_count", 0)
    zero_fert = range_audit["numeric_checks"].get("Fertilizer", {}).get("zero_count", 0)
    zero_pest = range_audit["numeric_checks"].get("Pesticide", {}).get("zero_count", 0)
    if zero_yield or zero_fert or zero_pest:
        data_quality_flags.append(
            {
                "id": "zero_value_records",
                "severity": "warning",
                "description": (
                    f"Zero values found: Yield={zero_yield}, Fertilizer={zero_fert}, Pesticide={zero_pest}."
                ),
                "action_phase_2": "Inspect and handle zero-yield/zero-input rows consistently (e.g., log1p transform or filtering).",
            }
        )

    if global_yield_stats["skewness"] > 5.0:
        data_quality_flags.append(
            {
                "id": "extreme_target_skewness",
                "severity": "info",
                "description": (
                    f"Target 'Yield' is heavily right-skewed (skewness={global_yield_stats['skewness']}, "
                    f"median={global_yield_stats['median']}, max={global_yield_stats['max']}), "
                    "largely driven by high-tonnage crops such as Coconut and Sugarcane."
                ),
                "action_phase_2": "Evaluate log1p(Yield) target transformation and per-crop error metrics.",
            }
        )

    low_years = range_audit["temporal_coverage"].get("years_with_low_records_lt_100", {})
    if low_years:
        data_quality_flags.append(
            {
                "id": "sparse_year_coverage",
                "severity": "info",
                "description": f"Years with fewer than 100 records detected: {low_years}.",
                "action_phase_2": "Account for sparse boundary years when designing temporal train/validation/test splits.",
            }
        )

    if duplicate_rows > 0:
        data_quality_flags.append(
            {
                "id": "duplicate_rows",
                "severity": "warning",
                "description": f"Detected {duplicate_rows} exact duplicate rows.",
                "action_phase_2": "Deduplicate during data cleaning.",
            }
        )

    frontend_summary = {
        "dataset_overview": dataset_overview,
        "yield_by_year": yield_by_year,
        "top_crops_by_area": top_crops_by_area,
        "state_summary": state_summary,
        "season_distribution": season_distribution,
        "data_quality_flags": data_quality_flags,
    }

    detailed_audit = {
        "shape": {"rows": int(shape_rows), "columns": int(shape_cols)},
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "memory_usage_mb": memory_mb,
        "missing_counts": missing_counts,
        "duplicate_rows": duplicate_rows,
        "categorical_audit": cat_audit,
        "global_yield_stats": global_yield_stats,
        "per_crop_yield_stats": per_crop_yield_stats,
        "leakage_audit": leakage_audit,
        "range_audit": range_audit,
    }
    return frontend_summary, detailed_audit


def print_audit_report(detailed_audit: dict[str, Any], frontend_summary: dict[str, Any]) -> None:
    """Print a concise, structured audit report to stdout."""
    shape = detailed_audit["shape"]
    print("=" * 72)
    print("CROP YIELD PREDICTION - PHASE 1 DATA AUDIT & EDA")
    print("=" * 72)
    print(f"Shape: {shape['rows']} rows x {shape['columns']} columns")
    print(f"Memory usage: {detailed_audit['memory_usage_mb']} MB")
    print(f"Columns & dtypes: {detailed_audit['dtypes']}")
    print(f"Missing values: {detailed_audit['missing_counts']}")
    print(f"Duplicate rows: {detailed_audit['duplicate_rows']}")
    print("-" * 72)
    print("Categorical String Audit:")
    for col, info in detailed_audit["categorical_audit"].items():
        print(
            f"  {col}: raw_unique={info['raw_unique']}, stripped_unique={info['stripped_unique']}, "
            f"leading/trailing_ws={info['rows_with_leading_or_trailing_whitespace']}, "
            f"multi_space={info['rows_with_multiple_internal_spaces']}, "
            f"casing_collisions={info['casing_collision_count']}"
        )
    print("-" * 72)
    print(f"Global Yield Stats: {detailed_audit['global_yield_stats']}")
    print(f"Per-Crop Yield Stats computed for {len(detailed_audit['per_crop_yield_stats'])} crops.")
    top5_skew = sorted(
        detailed_audit["per_crop_yield_stats"].items(),
        key=lambda kv: kv[1]["max"],
        reverse=True,
    )[:5]
    print("Top 5 Crops by Max Yield:")
    for crop, st in top5_skew:
        print(f"  {crop}: n={st['count']}, median={st['median']}, mean={st['mean']}, max={st['max']}, skew={st['skewness']}")
    print("-" * 72)
    print("Leakage Audit:")
    for k, v in detailed_audit["leakage_audit"].items():
        print(f"  {k}: {v}")
    print("-" * 72)
    print("Numeric Range & Temporal Coverage:")
    for k, v in detailed_audit["range_audit"]["numeric_checks"].items():
        print(f"  {k}: {v}")
    print(f"  Temporal: {detailed_audit['range_audit']['temporal_coverage']}")
    print("-" * 72)
    print(f"Data Quality Flags ({len(frontend_summary['data_quality_flags'])}):")
    for flag in frontend_summary["data_quality_flags"]:
        print(f"  [{flag['severity'].upper()}] {flag['id']}: {flag['description']}")
    print("=" * 72)


def run_eda(
    data_path: Path = DEFAULT_DATA_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Execute the full EDA pipeline and write ``eda_summary.json``."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    frontend_summary, detailed_audit = build_eda_summary(df)
    print_audit_report(detailed_audit, frontend_summary)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(frontend_summary, f, indent=2)
    print(f"Exported frontend-ready EDA summary to: {output_path}")
    return frontend_summary


if __name__ == "__main__":
    run_eda()
