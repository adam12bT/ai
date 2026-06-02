"""
Schema Analyzer & Data Profiler
Produces rich per-column statistics, type inference, and quality flags.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from app.core.logging import logger
from app.core.models import ColumnStats, ColumnType, DatasetSchema


# ═══════════════════════════════════════════════════════════════════════════════
# Regex patterns for semantic type detection
# ═══════════════════════════════════════════════════════════════════════════════

_RE_EMAIL   = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_RE_URL     = re.compile(r"^https?://\S+$", re.IGNORECASE)
_RE_UUID    = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)
_RE_PHONE   = re.compile(r"^\+?[\d\s\-\(\)]{7,15}$")
_RE_GEO_LAT = re.compile(r"^-?([1-8]?\d(\.\d+)?|90(\.0+)?)$")


# ═══════════════════════════════════════════════════════════════════════════════
# ID/non-informative column keywords
# ═══════════════════════════════════════════════════════════════════════════════

_ID_KEYWORDS = {
    "id", "uuid", "guid", "key", "pk", "oid", "rowid", "record_id",
    "created_at", "updated_at", "modified_at", "timestamp", "created",
    "email", "url", "link", "image", "path", "hash",
}


# ═══════════════════════════════════════════════════════════════════════════════
# Public entry point
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_schema(df: pd.DataFrame, sample_size: int = 1000) -> DatasetSchema:
    """
    Build a complete DatasetSchema from a DataFrame.

    Args:
        df:          Input DataFrame (post-ingestion).
        sample_size: Rows sampled for slow semantic checks.

    Returns:
        DatasetSchema with per-column ColumnStats.
    """
    logger.info("Analysing schema", rows=len(df), cols=len(df.columns))

    columns: dict[str, ColumnStats] = {}
    for col in df.columns:
        try:
            columns[col] = _profile_column(df[col], df)
        except Exception as exc:
            logger.warning("Failed to profile column", column=col, error=str(exc))

    # Dataset-level quality flags
    dup_count = int(df.duplicated().sum())
    mem_mb = round(df.memory_usage(deep=True).sum() / 1e6, 2)

    schema = DatasetSchema(
        row_count=len(df),
        column_count=len(df.columns),
        memory_usage_mb=mem_mb,
        columns=columns,
        duplicate_row_count=dup_count,
        duplicate_pct=round(dup_count / max(len(df), 1) * 100, 2),
        sample_rows=df.head(5).to_dict(orient="records"),
    )
    logger.info("Schema analysis complete", duplicate_pct=schema.duplicate_pct)
    return schema


def compute_quality_score(schema: DatasetSchema) -> float:
    """
    Heuristic dataset quality score in [0, 100].
    Penalises: missing values, duplicates, constant/ID columns.
    """
    if not schema.columns:
        return 0.0

    stats = list(schema.columns.values())

    # Average completeness (1 - null_pct)
    completeness = 1.0 - np.mean([s.null_pct / 100 for s in stats])

    # Uniqueness penalty (duplicates)
    uniqueness = 1.0 - (schema.duplicate_pct / 100)

    # Informative column ratio
    bad_cols = sum(1 for s in stats if s.is_constant or s.is_id_like)
    informativeness = 1.0 - bad_cols / max(len(stats), 1)

    score = (completeness * 0.45 + uniqueness * 0.30 + informativeness * 0.25) * 100
    return round(float(score), 1)


# ═══════════════════════════════════════════════════════════════════════════════
# Per-column profiling
# ═══════════════════════════════════════════════════════════════════════════════

def _profile_column(series: pd.Series, df: pd.DataFrame) -> ColumnStats:
    name = series.name
    n = len(series)
    null_count = int(series.isna().sum())
    null_pct = round(null_count / max(n, 1) * 100, 2)
    non_null = series.dropna()
    unique_count = int(non_null.nunique())
    cardinality_ratio = round(unique_count / max(n, 1), 4)

    # Detect column type
    col_type = _infer_column_type(series)

    stats = ColumnStats(
        name=name,
        dtype=str(series.dtype),
        inferred_type=col_type,
        null_count=null_count,
        null_pct=null_pct,
        unique_count=unique_count,
        cardinality_ratio=cardinality_ratio,
    )

    # Numeric profiling
    if col_type == ColumnType.NUMERIC:
        _fill_numeric_stats(stats, non_null)

    # Categorical / boolean profiling
    elif col_type in (ColumnType.CATEGORICAL, ColumnType.BOOLEAN):
        _fill_categorical_stats(stats, non_null)

    # Entropy (general)
    stats.entropy = _safe_entropy(non_null)

    # Quality flags
    stats.is_constant = (unique_count <= 1)
    stats.is_id_like = _is_id_like(series, col_type)
    stats.has_outliers = _has_outliers(series, col_type)

    return stats


# ─── Numeric stats ────────────────────────────────────────────────────────────

def _fill_numeric_stats(stats: ColumnStats, series: pd.Series) -> None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return

    desc = numeric.describe(percentiles=[0.25, 0.5, 0.75])
    stats.mean  = round(float(desc["mean"]), 6)
    stats.std   = round(float(desc["std"]),  6)
    stats.min   = round(float(desc["min"]),  6)
    stats.max   = round(float(desc["max"]),  6)
    stats.q25   = round(float(desc["25%"]),  6)
    stats.q50   = round(float(desc["50%"]),  6)
    stats.q75   = round(float(desc["75%"]),  6)
    stats.mode  = float(numeric.mode().iloc[0]) if not numeric.mode().empty else None

    if len(numeric) >= 4:
        stats.skewness = round(float(scipy_stats.skew(numeric)), 4)
        stats.kurtosis = round(float(scipy_stats.kurtosis(numeric)), 4)


# ─── Categorical stats ────────────────────────────────────────────────────────

def _fill_categorical_stats(stats: ColumnStats, series: pd.Series) -> None:
    vc = series.value_counts()
    stats.mode = vc.index[0] if not vc.empty else None
    stats.top_values = [(str(k), int(v)) for k, v in vc.head(10).items()]


# ─── Type inference ───────────────────────────────────────────────────────────

def _infer_column_type(series: pd.Series) -> ColumnType:
    # Already typed by pandas
    if pd.api.types.is_bool_dtype(series):
        return ColumnType.BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return ColumnType.DATETIME
    if pd.api.types.is_numeric_dtype(series):
        return ColumnType.NUMERIC

    # String / object — deeper inspection
    sample = series.dropna().astype(str)
    if sample.empty:
        return ColumnType.UNKNOWN

    name_lower = str(series.name).lower()

    # UUID check
    if sample.str.match(_RE_UUID).mean() > 0.8:
        return ColumnType.UUID

    # Email check
    if sample.str.match(_RE_EMAIL).mean() > 0.8:
        return ColumnType.EMAIL

    # URL check
    if sample.str.match(_RE_URL).mean() > 0.8:
        return ColumnType.URL

    # Phone check
    if sample.str.match(_RE_PHONE).mean() > 0.8:
        return ColumnType.PHONE

    # Numeric-looking strings
    try:
        converted = pd.to_numeric(sample, errors="coerce")
        if converted.notna().mean() > 0.9:
            return ColumnType.NUMERIC
    except Exception:
        pass

    # Boolean-like
    lower_vals = set(sample.str.lower().unique())
    if lower_vals.issubset({"true", "false", "yes", "no", "1", "0", "t", "f", "y", "n"}):
        return ColumnType.BOOLEAN

    # ID-like by name
    if any(kw in name_lower for kw in ["_id", "id_", "uuid", "guid"]):
        return ColumnType.ID

    # Long free-text
    avg_len = sample.str.len().mean()
    unique_ratio = series.nunique() / max(len(series), 1)
    if avg_len > 50 or (unique_ratio > 0.9 and avg_len > 20):
        return ColumnType.TEXT

    return ColumnType.CATEGORICAL


# ─── Quality checks ───────────────────────────────────────────────────────────

def _is_id_like(series: pd.Series, col_type: ColumnType) -> bool:
    if col_type in (ColumnType.ID, ColumnType.UUID):
        return True
    n = len(series)
    unique_count = series.nunique()
    # Nearly unique + name suggests ID
    name_lower = str(series.name).lower()
    if unique_count / max(n, 1) > 0.95:
        if any(kw in name_lower for kw in _ID_KEYWORDS):
            return True
    return False


def _has_outliers(series: pd.Series, col_type: ColumnType) -> bool:
    if col_type != ColumnType.NUMERIC:
        return False
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 10:
        return False
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return False
    outlier_ratio = ((numeric < q1 - 3 * iqr) | (numeric > q3 + 3 * iqr)).mean()
    return bool(outlier_ratio > 0.01)


def _safe_entropy(series: pd.Series) -> float | None:
    try:
        vc = series.value_counts(normalize=True)
        if vc.empty:
            return None
        return round(float(scipy_stats.entropy(vc)), 4)
    except Exception:
        return None
