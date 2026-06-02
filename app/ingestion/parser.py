"""
Dataset Ingestion Service
Handles file upload, encoding detection, parsing, and initial loading
for CSV, Excel, JSON, and Parquet formats.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Optional

import chardet
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from app.core.config import settings
from app.core.logging import logger


# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════

SAMPLE_BYTES_FOR_ENCODING = 100_000   # bytes read to detect encoding
COMMON_DELIMITERS = [",", ";", "\t", "|", " "]
SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".parquet"}


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

def ingest_file(file_path: Path) -> tuple[pd.DataFrame, dict]:
    """
    Ingest any supported file and return:
      - df: raw DataFrame
      - meta: ingestion metadata (encoding, delimiter, sheet names, …)

    Raises:
        ValueError: unsupported format or unreadable file
    """
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. "
            f"Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    logger.info("Ingesting file", path=str(file_path), extension=ext)

    if ext == ".csv":
        return _ingest_csv(file_path)
    elif ext in (".xlsx", ".xls"):
        return _ingest_excel(file_path)
    elif ext == ".json":
        return _ingest_json(file_path)
    elif ext == ".parquet":
        return _ingest_parquet(file_path)

    raise ValueError(f"Handler not implemented for extension: {ext}")


def load_in_chunks(
    file_path: Path,
    chunk_size: int = settings.CHUNK_SIZE_ROWS,
):
    """
    Generator that yields DataFrame chunks for large CSV files.
    Useful for memory-constrained profiling of very large datasets.
    """
    ext = file_path.suffix.lower()
    if ext != ".csv":
        # For non-CSV, load full frame and yield in synthetic chunks
        df, _ = ingest_file(file_path)
        for start in range(0, len(df), chunk_size):
            yield df.iloc[start : start + chunk_size]
        return

    encoding, delimiter = _detect_csv_params(file_path)
    reader = pd.read_csv(
        file_path,
        encoding=encoding,
        sep=delimiter,
        chunksize=chunk_size,
        on_bad_lines="skip",
        low_memory=True,
    )
    for chunk in reader:
        yield chunk


# ═══════════════════════════════════════════════════════════════════════════════
# CSV
# ═══════════════════════════════════════════════════════════════════════════════

def _ingest_csv(file_path: Path) -> tuple[pd.DataFrame, dict]:
    encoding, delimiter = _detect_csv_params(file_path)
    logger.debug("CSV params detected", encoding=encoding, delimiter=repr(delimiter))

    # Load with fallback for malformed rows
    try:
        df = pd.read_csv(
            file_path,
            encoding=encoding,
            sep=delimiter,
            on_bad_lines="skip",
            low_memory=False,
        )
    except UnicodeDecodeError:
        logger.warning("UTF-8 decode failed, falling back to latin1")
        df = pd.read_csv(
            file_path,
            encoding="latin1",
            sep=delimiter,
            on_bad_lines="skip",
            low_memory=False,
        )

    meta = {
        "format": "csv",
        "encoding": encoding,
        "delimiter": delimiter,
    }
    return _post_process(df, meta)


def _detect_csv_params(file_path: Path) -> tuple[str, str]:
    """Detect encoding and delimiter from a CSV file."""
    raw = file_path.read_bytes()[:SAMPLE_BYTES_FOR_ENCODING]

    # Encoding detection
    result = chardet.detect(raw)
    encoding = result.get("encoding") or "utf-8"
    if encoding.lower() in ("ascii",):
        encoding = "utf-8"

    # Delimiter sniffing
    try:
        sample = raw.decode(encoding, errors="replace")
        sniffer = __import__("csv").Sniffer()
        dialect = sniffer.sniff(sample[:2000], delimiters="".join(COMMON_DELIMITERS))
        delimiter = dialect.delimiter
    except Exception:
        delimiter = ","  # safe default

    return encoding, delimiter


# ═══════════════════════════════════════════════════════════════════════════════
# Excel
# ═══════════════════════════════════════════════════════════════════════════════

def _ingest_excel(file_path: Path) -> tuple[pd.DataFrame, dict]:
    xf = pd.ExcelFile(file_path)
    sheet_names = xf.sheet_names
    logger.debug("Excel sheets found", sheets=sheet_names)

    # Use first non-empty sheet
    df = None
    chosen_sheet = sheet_names[0]
    for sheet in sheet_names:
        candidate = pd.read_excel(file_path, sheet_name=sheet, engine="openpyxl")
        if not candidate.empty:
            df = candidate
            chosen_sheet = sheet
            break

    if df is None:
        raise ValueError("All Excel sheets are empty.")

    meta = {
        "format": "excel",
        "sheet_names": sheet_names,
        "chosen_sheet": chosen_sheet,
        "encoding": "utf-8",
        "delimiter": None,
    }
    return _post_process(df, meta)


# ═══════════════════════════════════════════════════════════════════════════════
# JSON
# ═══════════════════════════════════════════════════════════════════════════════

def _ingest_json(file_path: Path) -> tuple[pd.DataFrame, dict]:
    raw = file_path.read_bytes()
    encoding = chardet.detect(raw[:SAMPLE_BYTES_FOR_ENCODING]).get("encoding", "utf-8")
    text = raw.decode(encoding, errors="replace")

    parsed = json.loads(text)

    # Normalise various JSON shapes
    if isinstance(parsed, list):
        df = pd.json_normalize(parsed)
    elif isinstance(parsed, dict):
        # Try common wrapping keys first
        for key in ("data", "records", "rows", "items", "results"):
            if key in parsed and isinstance(parsed[key], list):
                df = pd.json_normalize(parsed[key])
                break
        else:
            df = pd.json_normalize([parsed])
    else:
        raise ValueError("JSON root must be an object or array.")

    meta = {"format": "json", "encoding": encoding, "delimiter": None}
    return _post_process(df, meta)


# ═══════════════════════════════════════════════════════════════════════════════
# Parquet
# ═══════════════════════════════════════════════════════════════════════════════

def _ingest_parquet(file_path: Path) -> tuple[pd.DataFrame, dict]:
    table = pq.read_table(file_path)
    df = table.to_pandas()
    meta = {
        "format": "parquet",
        "encoding": "utf-8",
        "delimiter": None,
        "schema": str(table.schema),
    }
    return _post_process(df, meta)


# ═══════════════════════════════════════════════════════════════════════════════
# Post-processing helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _post_process(df: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, dict]:
    """
    Common post-processing applied to all ingested DataFrames:
    - Sanitise column names
    - Infer better dtypes
    - Record shape
    """
    # Sanitise column names: strip whitespace, lower-case
    df.columns = [
        str(c).strip().lower().replace(" ", "_").replace("-", "_")
        for c in df.columns
    ]

    # Remove fully-unnamed trailing columns (Excel artifact)
    df = df.loc[:, ~df.columns.str.match(r"^unnamed")]

    # Try smarter type inference
    df = _infer_dtypes(df)

    meta["row_count"] = len(df)
    meta["column_count"] = len(df.columns)
    meta["memory_mb"] = round(df.memory_usage(deep=True).sum() / 1e6, 2)

    logger.info(
        "Ingestion complete",
        rows=meta["row_count"],
        cols=meta["column_count"],
        mem_mb=meta["memory_mb"],
    )
    return df, meta


def _infer_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Attempt smarter dtype inference for object columns."""
    for col in df.select_dtypes(include="object").columns:
        # Try numeric
        try:
            df[col] = pd.to_numeric(df[col])
            continue
        except (ValueError, TypeError):
            pass

        # Try datetime
        try:
            converted = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
            if converted.notna().mean() > 0.8:
                df[col] = converted
                continue
        except Exception:
            pass

        # Try boolean
        lower_vals = df[col].dropna().astype(str).str.lower().unique()
        bool_true  = {"true", "yes", "1", "t", "y"}
        bool_false = {"false", "no", "0", "f", "n"}
        if set(lower_vals).issubset(bool_true | bool_false):
            df[col] = df[col].astype(str).str.lower().map(
                {**{v: True for v in bool_true}, **{v: False for v in bool_false}}
            )

    return df


def validate_file(file_path: Path, max_size_mb: int = settings.MAX_FILE_SIZE_MB) -> None:
    """
    Pre-ingestion validation:
    - File exists
    - Extension allowed
    - Size within limit
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Extension '{ext}' not supported.")

    size_mb = file_path.stat().st_size / 1e6
    if size_mb > max_size_mb:
        raise ValueError(
            f"File size {size_mb:.1f} MB exceeds limit of {max_size_mb} MB."
        )
