"""
Data Cleaning Engine
Handles: missing value imputation, duplicate removal, type correction,
outlier treatment, string normalization, and date parsing.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

from app.core.config import settings
from app.core.logging import logger
from app.core.models import (
    CleaningOperation,
    CleaningReport,
    ColumnType,
    DatasetSchema,
    ImputationStrategy,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════

def clean_dataset(
    df: pd.DataFrame,
    schema: DatasetSchema,
    target_col: Optional[str] = None,
    imputation_strategy: ImputationStrategy = ImputationStrategy.MEDIAN,
) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Apply a full cleaning pipeline to the DataFrame.

    Steps:
      1. Drop constant / fully-null columns
      2. Remove duplicate rows
      3. Fix data types
      4. Normalize strings
      5. Impute missing values
      6. Treat outliers (clipping)

    Args:
        df:                    Raw DataFrame.
        schema:                DatasetSchema from schema analyzer.
        target_col:            If provided, never dropped or over-imputed.
        imputation_strategy:   Global fallback strategy for missing values.

    Returns:
        Tuple of (cleaned_df, CleaningReport)
    """
    report = CleaningReport(
        rows_before=len(df),
        columns_before=len(df.columns),
    )
    ops: list[CleaningOperation] = []

    logger.info("Starting data cleaning", rows=len(df), cols=len(df.columns))

    df = df.copy()

    # ── 1. Drop constant / >95% null columns ────────────────────────────────
    df, ops = _drop_degenerate_columns(df, schema, target_col, ops)

    # ── 2. Remove duplicate rows ─────────────────────────────────────────────
    df, ops, report = _remove_duplicates(df, ops, report)

    # ── 3. Fix dtypes ─────────────────────────────────────────────────────────
    df, ops = _fix_dtypes(df, schema, ops)

    # ── 4. Normalize strings ──────────────────────────────────────────────────
    df, ops = _normalize_strings(df, schema, ops)

    # ── 5. Impute missing values ──────────────────────────────────────────────
    df, ops, report = _impute_missing(df, schema, target_col, imputation_strategy, ops, report)

    # ── 6. Treat outliers ─────────────────────────────────────────────────────
    df, ops, report = _treat_outliers(df, schema, target_col, ops, report)

    # Finalise report
    report.operations = ops
    report.rows_after = len(df)
    report.columns_after = len(df.columns)

    logger.info(
        "Cleaning complete",
        rows_removed=report.rows_before - report.rows_after,
        cols_removed=report.columns_before - report.columns_after,
        nulls_imputed=report.nulls_imputed,
        outliers_handled=report.outliers_handled,
    )
    return df, report


# ═══════════════════════════════════════════════════════════════════════════════
# Step implementations
# ═══════════════════════════════════════════════════════════════════════════════

def _drop_degenerate_columns(
    df: pd.DataFrame,
    schema: DatasetSchema,
    target_col: Optional[str],
    ops: list,
) -> tuple[pd.DataFrame, list]:
    to_drop = []
    for col, stats in schema.columns.items():
        if col == target_col:
            continue
        if col not in df.columns:
            continue
        if stats.is_constant:
            to_drop.append(col)
            ops.append(CleaningOperation(
                operation="drop_constant_column",
                column=col,
                details=f"Column has only {stats.unique_count} unique value(s).",
            ))
        elif stats.null_pct > 95:
            to_drop.append(col)
            ops.append(CleaningOperation(
                operation="drop_high_null_column",
                column=col,
                details=f"{stats.null_pct:.1f}% nulls — column removed.",
            ))

    if to_drop:
        df = df.drop(columns=to_drop)
        logger.debug("Dropped degenerate columns", count=len(to_drop), columns=to_drop)

    return df, ops


def _remove_duplicates(
    df: pd.DataFrame,
    ops: list,
    report: CleaningReport,
) -> tuple[pd.DataFrame, list, CleaningReport]:
    n_dupes = int(df.duplicated().sum())
    if n_dupes > 0:
        df = df.drop_duplicates()
        report.duplicates_removed = n_dupes
        ops.append(CleaningOperation(
            operation="remove_duplicates",
            details=f"Removed {n_dupes} duplicate rows.",
            rows_affected=n_dupes,
        ))
        logger.debug("Removed duplicates", count=n_dupes)
    return df, ops, report


def _fix_dtypes(
    df: pd.DataFrame,
    schema: DatasetSchema,
    ops: list,
) -> tuple[pd.DataFrame, list]:
    for col in df.columns:
        stats = schema.columns.get(col)
        if stats is None:
            continue
        if stats.inferred_type == ColumnType.NUMERIC:
            original_dtype = df[col].dtype
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if str(df[col].dtype) != str(original_dtype):
                ops.append(CleaningOperation(
                    operation="fix_dtype_numeric",
                    column=col,
                    details=f"Converted {original_dtype} → {df[col].dtype}",
                ))
        elif stats.inferred_type == ColumnType.DATETIME:
            try:
                df[col] = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
            except Exception:
                pass
        elif stats.inferred_type == ColumnType.BOOLEAN:
            bool_map = {
                "true": True, "yes": True, "1": True, "t": True, "y": True,
                "false": False, "no": False, "0": False, "f": False, "n": False,
            }
            df[col] = df[col].astype(str).str.lower().map(bool_map)
    return df, ops


def _normalize_strings(
    df: pd.DataFrame,
    schema: DatasetSchema,
    ops: list,
) -> tuple[pd.DataFrame, list]:
    for col in df.columns:
        stats = schema.columns.get(col)
        if stats and stats.inferred_type in (ColumnType.CATEGORICAL, ColumnType.TEXT):
            before = df[col].copy()
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"nan": np.nan, "none": np.nan, "null": np.nan, "": np.nan})
            )
            changed = (df[col] != before.astype(str)).sum()
            if changed > 0:
                ops.append(CleaningOperation(
                    operation="normalize_strings",
                    column=col,
                    details=f"Strip + lower-case applied to {changed} values.",
                    rows_affected=int(changed),
                ))
    return df, ops


def _impute_missing(
    df: pd.DataFrame,
    schema: DatasetSchema,
    target_col: Optional[str],
    strategy: ImputationStrategy,
    ops: list,
    report: CleaningReport,
) -> tuple[pd.DataFrame, list, CleaningReport]:
    total_nulls_filled = 0

    num_cols  = [
        col for col in df.columns
        if col != target_col
        and pd.api.types.is_numeric_dtype(df[col])
        and df[col].isna().any()
    ]
    cat_cols  = [
        col for col in df.columns
        if col != target_col
        and not pd.api.types.is_numeric_dtype(df[col])
        and df[col].isna().any()
    ]

    # Target column — only simple imputation if any NaNs (after detection)
    if target_col and target_col in df.columns and df[target_col].isna().any():
        n_target_null = int(df[target_col].isna().sum())
        df = df.dropna(subset=[target_col])
        ops.append(CleaningOperation(
            operation="drop_target_nulls",
            column=target_col,
            details=f"Dropped {n_target_null} rows with null target.",
            rows_affected=n_target_null,
        ))

    # Numeric imputation
    if num_cols:
        if strategy == ImputationStrategy.KNN:
            imputer = KNNImputer(n_neighbors=5)
        else:
            strat_map = {
                ImputationStrategy.MEAN:   "mean",
                ImputationStrategy.MEDIAN: "median",
                ImputationStrategy.MODE:   "most_frequent",
                ImputationStrategy.ZERO:   "constant",
                ImputationStrategy.CONSTANT: "constant",
            }
            simple_strat = strat_map.get(strategy, "median")
            imputer = SimpleImputer(strategy=simple_strat)

        null_before = df[num_cols].isna().sum().sum()
        df[num_cols] = imputer.fit_transform(df[num_cols])
        nulls_filled = int(null_before - df[num_cols].isna().sum().sum())
        total_nulls_filled += nulls_filled

        ops.append(CleaningOperation(
            operation="impute_numeric",
            details=f"Strategy={strategy.value} on {len(num_cols)} numeric columns. "
                    f"{nulls_filled} values imputed.",
            rows_affected=nulls_filled,
        ))

    # Categorical imputation → mode
    for col in cat_cols:
        null_count = int(df[col].isna().sum())
        mode_val = df[col].mode()
        fill_val = mode_val.iloc[0] if not mode_val.empty else "__MISSING__"
        df[col] = df[col].fillna(fill_val)
        total_nulls_filled += null_count
        ops.append(CleaningOperation(
            operation="impute_categorical",
            column=col,
            details=f"Mode imputation: '{fill_val}' → {null_count} values filled.",
            rows_affected=null_count,
        ))

    report.nulls_imputed = total_nulls_filled
    return df, ops, report


def _treat_outliers(
    df: pd.DataFrame,
    schema: DatasetSchema,
    target_col: Optional[str],
    ops: list,
    report: CleaningReport,
) -> tuple[pd.DataFrame, list, CleaningReport]:
    """IQR-based clipping for numeric non-target columns flagged with outliers."""
    total_outliers = 0

    for col, stats in schema.columns.items():
        if col not in df.columns:
            continue
        if col == target_col:
            continue
        if not stats.has_outliers:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        q1  = df[col].quantile(0.01)
        q99 = df[col].quantile(0.99)
        n_outliers = int(((df[col] < q1) | (df[col] > q99)).sum())
        df[col] = df[col].clip(lower=q1, upper=q99)
        total_outliers += n_outliers
        ops.append(CleaningOperation(
            operation="clip_outliers",
            column=col,
            details=f"Clipped to [{q1:.3f}, {q99:.3f}]. {n_outliers} values affected.",
            rows_affected=n_outliers,
        ))

    report.outliers_handled = total_outliers
    return df, ops, report
