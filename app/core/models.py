"""
Domain Models & Shared Schemas
Pydantic v2 models used across all pipeline modules.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# ═══════════════════════════════════════════════════════════════════════════════
# Enumerations
# ═══════════════════════════════════════════════════════════════════════════════

class MLTaskType(str, Enum):
    BINARY_CLASSIFICATION   = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION              = "regression"
    CLUSTERING              = "clustering"
    ANOMALY_DETECTION       = "anomaly_detection"
    TIME_SERIES             = "time_series_forecasting"
    UNKNOWN                 = "unknown"


class ColumnType(str, Enum):
    NUMERIC     = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN     = "boolean"
    DATETIME    = "datetime"
    TEXT        = "text"
    ID          = "id"
    UUID        = "uuid"
    EMAIL       = "email"
    URL         = "url"
    PHONE       = "phone"
    GEO         = "geo_coordinate"
    UNKNOWN     = "unknown"


class PipelineStatus(str, Enum):
    PENDING     = "pending"
    INGESTING   = "ingesting"
    PROFILING   = "profiling"
    ANALYZING   = "analyzing"
    CLEANING    = "cleaning"
    ENGINEERING = "engineering"
    MODELING    = "modeling"
    REPORTING   = "reporting"
    COMPLETED   = "completed"
    FAILED      = "failed"


class ImputationStrategy(str, Enum):
    MEAN    = "mean"
    MEDIAN  = "median"
    MODE    = "mode"
    KNN     = "knn"
    MODEL   = "model"
    DROP    = "drop"
    ZERO    = "zero"
    CONSTANT = "constant"


class ScalingStrategy(str, Enum):
    STANDARD    = "standard"
    MINMAX      = "minmax"
    ROBUST      = "robust"
    NONE        = "none"


class EncodingStrategy(str, Enum):
    ONEHOT      = "onehot"
    LABEL       = "label"
    TARGET      = "target"
    FREQUENCY   = "frequency"
    ORDINAL     = "ordinal"


# ═══════════════════════════════════════════════════════════════════════════════
# Column Schema
# ═══════════════════════════════════════════════════════════════════════════════

class ColumnStats(BaseModel):
    """Statistical profile of a single column."""
    name: str
    dtype: str
    inferred_type: ColumnType
    null_count: int
    null_pct: float
    unique_count: int
    cardinality_ratio: float
    entropy: Optional[float] = None

    # Numeric stats
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    q25: Optional[float] = None
    q50: Optional[float] = None
    q75: Optional[float] = None

    # Categorical stats
    mode: Optional[Any] = None
    top_values: Optional[list[tuple[Any, int]]] = None

    # Quality flags
    is_constant: bool = False
    is_id_like: bool = False
    is_leakage_candidate: bool = False
    has_outliers: bool = False


class DatasetSchema(BaseModel):
    """Schema and structural metadata for the uploaded dataset."""
    row_count: int
    column_count: int
    memory_usage_mb: float
    columns: dict[str, ColumnStats] = Field(default_factory=dict)
    duplicate_row_count: int = 0
    duplicate_pct: float = 0.0
    detected_encoding: str = "utf-8"
    detected_delimiter: Optional[str] = None
    has_header: bool = True
    sample_rows: Optional[list[dict[str, Any]]] = None


# ═══════════════════════════════════════════════════════════════════════════════
# Target Detection
# ═══════════════════════════════════════════════════════════════════════════════

class TargetDetectionResult(BaseModel):
    """Result of the target column detection engine."""
    predicted_target: str
    problem_type: MLTaskType
    confidence: float = Field(ge=0.0, le=1.0)
    alternative_targets: list[str] = Field(default_factory=list)
    reasoning: str = ""

    # Score breakdown
    heuristic_score: float = 0.0
    statistical_score: float = 0.0
    semantic_score: float = 0.0
    positional_score: float = 0.0

    # LLM reasoning (optional)
    llm_reasoning: Optional[str] = None
    llm_confidence: Optional[float] = None


# ═══════════════════════════════════════════════════════════════════════════════
# Data Cleaning
# ═══════════════════════════════════════════════════════════════════════════════

class CleaningOperation(BaseModel):
    """Record of a single cleaning action applied."""
    operation: str
    column: Optional[str] = None
    details: str = ""
    rows_affected: int = 0


class CleaningReport(BaseModel):
    """Summary of all cleaning operations performed."""
    operations: list[CleaningOperation] = Field(default_factory=list)
    rows_before: int = 0
    rows_after: int = 0
    columns_before: int = 0
    columns_after: int = 0
    duplicates_removed: int = 0
    nulls_imputed: int = 0
    outliers_handled: int = 0


# ═══════════════════════════════════════════════════════════════════════════════
# Feature Engineering
# ═══════════════════════════════════════════════════════════════════════════════

class FeatureInfo(BaseModel):
    """Metadata about a feature post-engineering."""
    name: str
    source_columns: list[str]
    transformation: str
    importance: Optional[float] = None
    selected: bool = True


class FeatureEngineeringReport(BaseModel):
    original_feature_count: int
    engineered_feature_count: int
    selected_feature_count: int
    features: list[FeatureInfo] = Field(default_factory=list)
    encoding_map: dict[str, EncodingStrategy] = Field(default_factory=dict)
    scaling_map: dict[str, ScalingStrategy] = Field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════════
# Model Training & Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

class ModelMetrics(BaseModel):
    """Evaluation metrics for a trained model."""
    model_name: str
    task_type: MLTaskType

    # Classification
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None

    # Regression
    rmse: Optional[float] = None
    mae: Optional[float] = None
    r2: Optional[float] = None

    training_time_seconds: float = 0.0
    cv_score_mean: Optional[float] = None
    cv_score_std: Optional[float] = None


class ModelTrainingResult(BaseModel):
    """Results from the baseline model training phase."""
    best_model: str
    best_score: float
    models: list[ModelMetrics] = Field(default_factory=list)
    mlflow_run_id: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline Run
# ═══════════════════════════════════════════════════════════════════════════════

class PipelineRun(BaseModel):
    """Top-level record representing one full pipeline execution."""
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: PipelineStatus = PipelineStatus.PENDING
    filename: str = ""
    file_size_bytes: int = 0
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None

    # Module outputs
    schema: Optional[DatasetSchema] = None
    target_detection: Optional[TargetDetectionResult] = None
    cleaning_report: Optional[CleaningReport] = None
    feature_report: Optional[FeatureEngineeringReport] = None
    model_result: Optional[ModelTrainingResult] = None

    # Quality score
    dataset_quality_score: Optional[float] = None

    # Artifact paths
    cleaned_data_path: Optional[str] = None
    pipeline_path: Optional[str] = None
    report_path: Optional[str] = None


# ═══════════════════════════════════════════════════════════════════════════════
# API Request/Response Bodies
# ═══════════════════════════════════════════════════════════════════════════════

class PipelineRunResponse(BaseModel):
    run_id: str
    status: PipelineStatus
    message: str


class PipelineStatusResponse(BaseModel):
    run_id: str
    status: PipelineStatus
    progress_pct: float
    current_stage: str
    error_message: Optional[str] = None
    result: Optional[PipelineRun] = None


class TargetOverride(BaseModel):
    """Allow user to override the auto-detected target column."""
    run_id: str
    target_column: str
    confirmed: bool = True
