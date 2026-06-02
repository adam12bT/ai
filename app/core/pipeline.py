"""
Pipeline Orchestrator
The "conductor" of the whole system.

It calls each module in the correct order:
  1. Ingest file
  2. Analyse schema
  3. Detect target column
  4. Clean data
  5. Engineer features
  6. Train models
  7. Explain results
  8. Generate report

Plain-English: this is the manager that tells every other
file when to do its job, and collects all the results.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from app.core.config import settings
from app.core.logging import logger
from app.core.models import (
    ImputationStrategy,
    PipelineRun,
    PipelineStatus,
)
from app.ingestion.parser import ingest_file, validate_file
from app.profiling.schema_analyzer import analyze_schema, compute_quality_score
from app.target_detection.detector import detect_target
from app.preprocessing.cleaner import clean_dataset
from app.feature_engineering.engineer import engineer_features
from app.modeling.trainer import train_baseline_models
from app.explainability.explainer import compute_shap_importance, generate_importance_summary
from app.reporting.report_generator import save_reports


# ════════════════════════════════════════════════════════════════════════════
# In-memory run store with file-based persistence
# ════════════════════════════════════════════════════════════════════════════

_RUNS: dict[str, PipelineRun] = {}
_RUNS_DIR = settings.OUTPUT_DIR / "runs"
_RUNS_DIR.mkdir(parents=True, exist_ok=True)


def _save_run_to_disk(run: PipelineRun) -> None:
    """Persist run to disk as JSON for crash recovery."""
    try:
        run_file = _RUNS_DIR / f"{run.run_id}.json"
        with open(run_file, "w") as f:
            json.dump(run.model_dump(mode="json"), f, indent=2, default=str)
    except Exception as exc:
        logger.warning("Could not save run to disk", run_id=run.run_id, error=str(exc))


def _load_run_from_disk(run_id: str) -> Optional[PipelineRun]:
    """Load run from disk if it exists."""
    try:
        run_file = _RUNS_DIR / f"{run_id}.json"
        if run_file.exists():
            with open(run_file, "r") as f:
                data = json.load(f)
            return PipelineRun(**data)
    except Exception as exc:
        logger.warning("Could not load run from disk", run_id=run_id, error=str(exc))
    return None


def get_run(run_id: str) -> Optional[PipelineRun]:
    """Get run from memory, or load from disk if not in memory."""
    # Try memory first (fast path)
    if run_id in _RUNS:
        return _RUNS[run_id]
    
    # Try disk (recovery path after restart)
    run = _load_run_from_disk(run_id)
    if run:
        _RUNS[run_id] = run  # Cache in memory for next time
    return run


def list_runs() -> list[PipelineRun]:
    """List all runs from memory + disk."""
    runs = list(_RUNS.values())
    
    # Also load any runs from disk that aren't in memory
    if _RUNS_DIR.exists():
        for run_file in _RUNS_DIR.glob("*.json"):
            run_id = run_file.stem
            if run_id not in _RUNS:
                run = _load_run_from_disk(run_id)
                if run:
                    runs.append(run)
                    _RUNS[run_id] = run
    
    return runs


# ════════════════════════════════════════════════════════════════════════════
# Main orchestration function
# ════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    file_path: Path,
    run_id: str,
    target_override: Optional[str] = None,
) -> PipelineRun:
    """
    Execute the full ML preparation pipeline for an uploaded file.

    Args:
        file_path:       Path to the uploaded dataset file.
        run_id:          Unique ID for this pipeline run.
        target_override: If the user manually specifies the target column.

    Returns:
        Completed PipelineRun with all results attached.
    """
    run = PipelineRun(run_id=run_id, filename=file_path.name)
    run.file_size_bytes = file_path.stat().st_size
    _RUNS[run_id] = run
    _save_run_to_disk(run)

    try:
        # ── Step 1: Validate & Ingest ─────────────────────────────────────
        _update_status(run, PipelineStatus.INGESTING, "Reading your file…")
        validate_file(file_path)
        df, meta = ingest_file(file_path)
        logger.info("File ingested", rows=len(df), cols=len(df.columns))

        # ── Step 2: Schema Analysis & Profiling ───────────────────────────
        _update_status(run, PipelineStatus.PROFILING, "Analysing your data…")
        schema = analyze_schema(df)
        run.schema = schema
        run.dataset_quality_score = compute_quality_score(schema)
        logger.info("Schema analysed", quality=run.dataset_quality_score)

        # ── Step 3: Target Detection ──────────────────────────────────────
        _update_status(run, PipelineStatus.ANALYZING, "Detecting target column…")
        if target_override:
            # User manually set the target — still run detection for reasoning
            target_result = detect_target(df, schema)
            target_result.predicted_target = target_override
            logger.info("Target overridden by user", target=target_override)
        else:
            target_result = detect_target(df, schema, llm_enabled=settings.LLM_ENABLED)

        run.target_detection = target_result
        target_col  = target_result.predicted_target
        task_type   = target_result.problem_type
        logger.info("Target detected", target=target_col, task=task_type.value)

        # ── Step 4: Data Cleaning ─────────────────────────────────────────
        _update_status(run, PipelineStatus.CLEANING, "Cleaning your data…")
        df_clean, cleaning_report = clean_dataset(
            df, schema,
            target_col=target_col,
            imputation_strategy=ImputationStrategy.MEDIAN,
        )
        run.cleaning_report = cleaning_report
        logger.info("Cleaning done", rows_after=len(df_clean))

        # Save cleaned CSV
        cleaned_path = settings.OUTPUT_DIR / f"{run_id}_cleaned.csv"
        df_clean.to_csv(cleaned_path, index=False)
        run.cleaned_data_path = str(cleaned_path)

        # ── Step 5: Feature Engineering ───────────────────────────────────
        _update_status(run, PipelineStatus.ENGINEERING, "Engineering features…")

        # Re-analyse schema on cleaned data for accurate type info
        clean_schema = analyze_schema(df_clean)

        X, y, feature_report, meta_fe = engineer_features(
            df_clean, clean_schema, target_col, task_type
        )
        run.feature_report = feature_report
        logger.info("Features engineered", n_features=X.shape[1])

        # ── Step 6: Model Training ────────────────────────────────────────
        _update_status(run, PipelineStatus.MODELING, "Training models… (this may take a minute)")
        model_result = train_baseline_models(X, y, task_type, run_id)
        run.model_result = model_result
        logger.info("Models trained", best=model_result.best_model)

        # Retrieve best trained model for explainability
        best_model = _retrieve_best_model(model_result.best_model, task_type, X, y)

        # ── Step 7: Explainability ────────────────────────────────────────
        _update_status(run, PipelineStatus.REPORTING, "Generating explanations…")
        importance = {}
        if best_model is not None:
            importance = compute_shap_importance(best_model, X)
            summary = generate_importance_summary(importance)
            logger.info("SHAP importance computed\n" + summary)

        # Save pipeline artifacts
        pipeline_path = settings.OUTPUT_DIR / f"{run_id}_pipeline.pkl"
        _save_pipeline(meta_fe, pipeline_path)
        run.pipeline_path = str(pipeline_path)

        # ── Step 8: Report Generation ─────────────────────────────────────
        report_paths = save_reports(run, importance, settings.OUTPUT_DIR)
        run.report_path = report_paths.get("html")

        # ── Done ──────────────────────────────────────────────────────────
        run.status       = PipelineStatus.COMPLETED
        run.completed_at = datetime.utcnow()
        run.updated_at   = datetime.utcnow()
        logger.info("Pipeline completed successfully", run_id=run_id)

    except Exception as exc:
        run.status        = PipelineStatus.FAILED
        run.error_message = str(exc)
        run.updated_at    = datetime.utcnow()
        logger.error("Pipeline failed", run_id=run_id, error=str(exc))

    _RUNS[run_id] = run
    _save_run_to_disk(run)
    return run


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def _update_status(run: PipelineRun, status: PipelineStatus, msg: str) -> None:
    run.status     = status
    run.updated_at = datetime.utcnow()
    _RUNS[run.run_id] = run
    _save_run_to_disk(run)
    logger.info(msg, run_id=run.run_id, status=status.value)


def _retrieve_best_model(
    model_name: str,
    task_type,
    X: pd.DataFrame,
    y: pd.Series,
):
    """
    Re-train the best model on the full dataset so we can run SHAP on it.
    (Trainer discards the fitted object; for production, persist models to MLflow.)
    """
    from app.modeling.trainer import _get_models
    models = _get_models(task_type)
    model = models.get(model_name)
    if model is None:
        return None
    try:
        model.fit(X, y)
        return model
    except Exception as exc:
        logger.warning("Could not re-train best model for SHAP", error=str(exc))
        return None


def _save_pipeline(meta: dict, path: Path) -> None:
    """Pickle the preprocessing metadata (encoders, scalers) for later use."""
    try:
        with open(path, "wb") as f:
            pickle.dump(meta, f)
    except Exception as exc:
        logger.warning("Could not save pipeline artifact", error=str(exc))
