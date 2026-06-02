"""
Test Suite
Tests every major module of the pipeline.

Plain-English: these are automated checks that make sure every
part of the code works correctly. Run them with: pytest tests/
"""

import io
import json
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

# ── Fixtures: sample DataFrames ───────────────────────────────────────────────

@pytest.fixture
def classification_df():
    """Small binary classification dataset."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "age":    np.random.randint(18, 80, n),
        "salary": np.random.normal(50000, 15000, n).round(2),
        "tenure": np.random.randint(0, 20, n),
        "department": np.random.choice(["sales", "engineering", "hr", "marketing"], n),
        "churn":  np.random.choice([0, 1], n, p=[0.7, 0.3]),
    })


@pytest.fixture
def regression_df():
    """Small regression dataset."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "sqft":        np.random.randint(500, 5000, n),
        "bedrooms":    np.random.randint(1, 6, n),
        "bathrooms":   np.random.randint(1, 4, n),
        "location":    np.random.choice(["urban", "suburban", "rural"], n),
        "price":       np.random.normal(300000, 100000, n).round(-3),
    })


@pytest.fixture
def messy_df():
    """Dataset with nulls, duplicates, and outliers."""
    np.random.seed(0)
    n = 100
    df = pd.DataFrame({
        "id":      range(n),
        "age":     np.where(np.random.rand(n) < 0.1, np.nan,
                            np.random.randint(18, 80, n).astype(float)),
        "salary":  np.where(np.random.rand(n) < 0.05, np.nan,
                            np.random.normal(50000, 10000, n)),
        "name":    [f"user_{i}" for i in range(n)],
        "churn":   np.random.choice([0, 1], n),
    })
    # Inject duplicates
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)
    # Inject outlier
    df.loc[0, "salary"] = 9_999_999
    return df


# ─────────────────────────────────────────────────────────────────────────────
# INGESTION TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestIngestion:

    def test_ingest_csv(self, tmp_path, classification_df):
        from app.ingestion.parser import ingest_file
        p = tmp_path / "data.csv"
        classification_df.to_csv(p, index=False)
        df, meta = ingest_file(p)
        assert len(df) == len(classification_df)
        assert meta["format"] == "csv"
        assert "churn" in df.columns

    def test_ingest_excel(self, tmp_path, classification_df):
        from app.ingestion.parser import ingest_file
        p = tmp_path / "data.xlsx"
        classification_df.to_excel(p, index=False)
        df, meta = ingest_file(p)
        assert len(df) == len(classification_df)
        assert meta["format"] == "excel"

    def test_ingest_json(self, tmp_path, classification_df):
        from app.ingestion.parser import ingest_file
        p = tmp_path / "data.json"
        p.write_text(classification_df.to_json(orient="records"), encoding="utf-8")
        df, meta = ingest_file(p)
        assert len(df) == len(classification_df)

    def test_ingest_parquet(self, tmp_path, classification_df):
        from app.ingestion.parser import ingest_file
        p = tmp_path / "data.parquet"
        classification_df.to_parquet(p, index=False)
        df, meta = ingest_file(p)
        assert len(df) == len(classification_df)

    def test_unsupported_extension_raises(self, tmp_path):
        from app.ingestion.parser import ingest_file
        p = tmp_path / "data.txt"
        p.write_text("hello")
        with pytest.raises(ValueError, match="Unsupported"):
            ingest_file(p)

    def test_validate_file_size(self, tmp_path):
        from app.ingestion.parser import validate_file
        p = tmp_path / "big.csv"
        p.write_text("a,b\n1,2")
        # Should pass for small file
        validate_file(p, max_size_mb=500)

    def test_column_names_sanitised(self, tmp_path):
        from app.ingestion.parser import ingest_file
        df = pd.DataFrame({"First Name": [1], "Last-Name": [2], "  AGE  ": [3]})
        p = tmp_path / "messy.csv"
        df.to_csv(p, index=False)
        result, _ = ingest_file(p)
        assert "first_name" in result.columns
        assert "last_name"  in result.columns
        assert "age"        in result.columns


# ─────────────────────────────────────────────────────────────────────────────
# SCHEMA ANALYZER TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestSchemaAnalyzer:

    def test_basic_schema(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        schema = analyze_schema(classification_df)
        assert schema.row_count == len(classification_df)
        assert schema.column_count == len(classification_df.columns)
        assert "churn" in schema.columns

    def test_numeric_stats(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        schema = analyze_schema(classification_df)
        age_stats = schema.columns["age"]
        assert age_stats.mean is not None
        assert age_stats.std  is not None
        assert age_stats.min  is not None

    def test_quality_score_range(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema, compute_quality_score
        schema = analyze_schema(classification_df)
        score  = compute_quality_score(schema)
        assert 0 <= score <= 100

    def test_constant_column_detected(self):
        from app.profiling.schema_analyzer import analyze_schema
        df = pd.DataFrame({"feature": [1, 2, 3], "constant": [5, 5, 5], "label": [0, 1, 0]})
        schema = analyze_schema(df)
        assert schema.columns["constant"].is_constant is True

    def test_null_percentage(self):
        from app.profiling.schema_analyzer import analyze_schema
        df = pd.DataFrame({"a": [1, None, None, None, 5], "target": [0, 1, 0, 1, 0]})
        schema = analyze_schema(df)
        assert abs(schema.columns["a"].null_pct - 60.0) < 1


# ─────────────────────────────────────────────────────────────────────────────
# TARGET DETECTION TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestTargetDetection:

    def test_detects_churn(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.target_detection.detector import detect_target
        schema = analyze_schema(classification_df)
        result = detect_target(classification_df, schema)
        assert result.predicted_target == "churn"
        assert result.confidence > 0.5

    def test_detects_price(self, regression_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.target_detection.detector import detect_target
        from app.core.models import MLTaskType
        schema = analyze_schema(regression_df)
        result = detect_target(regression_df, schema)
        assert result.predicted_target == "price"
        assert result.problem_type == MLTaskType.REGRESSION

    def test_confidence_in_range(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.target_detection.detector import detect_target
        schema = analyze_schema(classification_df)
        result = detect_target(classification_df, schema)
        assert 0.0 <= result.confidence <= 1.0

    def test_alternative_targets_returned(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.target_detection.detector import detect_target
        schema = analyze_schema(classification_df)
        result = detect_target(classification_df, schema)
        assert isinstance(result.alternative_targets, list)


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLEANING TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestCleaner:

    def test_removes_duplicates(self, messy_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.preprocessing.cleaner import clean_dataset
        schema = analyze_schema(messy_df)
        df_clean, report = clean_dataset(messy_df, schema, target_col="churn")
        assert report.duplicates_removed == 5
        assert len(df_clean) < len(messy_df)

    def test_imputes_nulls(self, messy_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.preprocessing.cleaner import clean_dataset
        schema = analyze_schema(messy_df)
        df_clean, report = clean_dataset(messy_df, schema, target_col="churn")
        assert report.nulls_imputed > 0
        # No nulls remaining in numeric columns
        assert df_clean["salary"].isna().sum() == 0

    def test_outlier_clipping(self, messy_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.preprocessing.cleaner import clean_dataset
        schema = analyze_schema(messy_df)
        df_clean, report = clean_dataset(messy_df, schema, target_col="churn")
        # The 9,999,999 outlier should have been clipped
        assert df_clean["salary"].max() < 9_000_000

    def test_cleaning_report_structure(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.preprocessing.cleaner import clean_dataset
        schema = analyze_schema(classification_df)
        _, report = clean_dataset(classification_df, schema, target_col="churn")
        assert hasattr(report, "operations")
        assert isinstance(report.operations, list)


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_basic_encoding(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.feature_engineering.engineer import engineer_features
        from app.core.models import MLTaskType
        schema = analyze_schema(classification_df)
        X, y, report, meta = engineer_features(
            classification_df, schema, "churn", MLTaskType.BINARY_CLASSIFICATION
        )
        # No object columns should remain
        assert X.select_dtypes(include="object").empty
        assert len(y) == len(X)

    def test_no_target_in_X(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.feature_engineering.engineer import engineer_features
        from app.core.models import MLTaskType
        schema = analyze_schema(classification_df)
        X, y, _, _ = engineer_features(
            classification_df, schema, "churn", MLTaskType.BINARY_CLASSIFICATION
        )
        assert "churn" not in X.columns

    def test_feature_count_in_report(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.feature_engineering.engineer import engineer_features
        from app.core.models import MLTaskType
        schema = analyze_schema(classification_df)
        X, y, report, _ = engineer_features(
            classification_df, schema, "churn", MLTaskType.BINARY_CLASSIFICATION
        )
        assert report.original_feature_count > 0
        assert report.selected_feature_count == X.shape[1]


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestModelTrainer:

    def test_trains_classification(self, classification_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.preprocessing.cleaner import clean_dataset
        from app.feature_engineering.engineer import engineer_features
        from app.modeling.trainer import train_baseline_models
        from app.core.models import MLTaskType

        schema = analyze_schema(classification_df)
        df_c, _ = clean_dataset(classification_df, schema, "churn")
        s2 = analyze_schema(df_c)
        X, y, _, _ = engineer_features(df_c, s2, "churn", MLTaskType.BINARY_CLASSIFICATION)

        result = train_baseline_models(X, y, MLTaskType.BINARY_CLASSIFICATION, "test-run")
        assert result.best_model is not None
        assert 0 <= result.best_score <= 1
        assert len(result.models) >= 2

    def test_trains_regression(self, regression_df):
        from app.profiling.schema_analyzer import analyze_schema
        from app.preprocessing.cleaner import clean_dataset
        from app.feature_engineering.engineer import engineer_features
        from app.modeling.trainer import train_baseline_models
        from app.core.models import MLTaskType

        schema = analyze_schema(regression_df)
        df_c, _ = clean_dataset(regression_df, schema, "price")
        s2 = analyze_schema(df_c)
        X, y, _, _ = engineer_features(df_c, s2, "price", MLTaskType.REGRESSION)

        result = train_baseline_models(X, y, MLTaskType.REGRESSION, "test-run-reg")
        assert result.best_model is not None
        assert any(m.rmse is not None for m in result.models)


# ─────────────────────────────────────────────────────────────────────────────
# REPORT GENERATION TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestReporting:

    def test_html_report_generated(self, tmp_path, classification_df):
        from app.core.models import PipelineRun
        from app.reporting.report_generator import generate_html_report

        run = PipelineRun(run_id="test-123", filename="test.csv")
        html = generate_html_report(run, importance={})
        assert "<!DOCTYPE html>" in html
        assert "AI Dataset Intelligence Report" in html

    def test_json_report_structure(self):
        from app.core.models import PipelineRun
        from app.reporting.report_generator import generate_json_report

        run = PipelineRun(run_id="test-456", filename="test.csv")
        report = generate_json_report(run, importance={"feature_a": 0.8})
        assert "run_id" in report
        assert "feature_importance" in report
        assert report["feature_importance"]["feature_a"] == 0.8
