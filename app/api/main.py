"""
FastAPI Application & REST API
The "front door" of the backend system.

Endpoints:
  POST /upload          — Upload a dataset file, start the pipeline
  GET  /status/{run_id} — Check pipeline progress
  GET  /result/{run_id} — Get full pipeline results
  GET  /report/{run_id} — Download the HTML report
  POST /override-target — Override the auto-detected target column
  GET  /runs            — List all pipeline runs

Plain-English: this file is the receptionist. It receives
requests from the frontend and routes them to the right
part of the system.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.core.config import settings
from app.core.logging import logger
from app.core.models import (
    PipelineRun,
    PipelineRunResponse,
    PipelineStatus,
    PipelineStatusResponse,
    TargetOverride,
)
from app.core.pipeline import get_run, list_runs, run_pipeline


# ═══════════════════════════════════════════════════════════════════════════════
# App initialisation
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="AI Dataset Intelligence Pipeline",
    description=(
        "Upload any dataset (CSV, Excel, JSON, Parquet) and this system "
        "automatically cleans, analyses, engineers features, trains ML models, "
        "and generates a full explainability report — no ML expertise required."
    ),
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow the React frontend (or any origin during development) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════════
# Health check
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health", tags=["System"])
async def health():
    """Quick liveness probe — returns OK if the server is running."""
    return {"status": "ok", "version": settings.APP_VERSION}


# ═══════════════════════════════════════════════════════════════════════════════
# Upload & start pipeline
# ═══════════════════════════════════════════════════════════════════════════════

@app.post(
    "/upload",
    response_model=PipelineRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Pipeline"],
    summary="Upload a dataset file and start the AI pipeline",
)
async def upload_dataset(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_column: Optional[str] = None,
):
    """
    Upload a CSV, Excel, JSON, or Parquet file.

    The pipeline runs in the background. Use the returned `run_id` to
    poll `/status/{run_id}` for progress and `/result/{run_id}` for results.
    """
    # Validate extension
    suffix = Path(file.filename or "file").suffix.lower()
    if suffix not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. "
                   f"Allowed: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        )

    # Validate size
    content = await file.read()
    size_mb = len(content) / 1e6
    if size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large ({size_mb:.1f} MB). Limit: {settings.MAX_FILE_SIZE_MB} MB.",
        )

    # Save to upload directory
    run_id    = str(uuid.uuid4())
    save_path = settings.UPLOAD_DIR / f"{run_id}{suffix}"
    async with aiofiles.open(save_path, "wb") as f_out:
        await f_out.write(content)

    logger.info("File uploaded", run_id=run_id, filename=file.filename, size_mb=round(size_mb, 2))

    # Run pipeline in background so the HTTP response returns immediately
    background_tasks.add_task(
        _run_pipeline_task, save_path, run_id, target_column
    )

    return PipelineRunResponse(
        run_id=run_id,
        status=PipelineStatus.PENDING,
        message="Pipeline started. Poll /status/{run_id} for progress.",
    )


def _run_pipeline_task(file_path: Path, run_id: str, target_override: Optional[str]) -> None:
    """Wrapper to run the synchronous pipeline in FastAPI's background task."""
    run_pipeline(file_path, run_id, target_override)


# ═══════════════════════════════════════════════════════════════════════════════
# Status polling
# ═══════════════════════════════════════════════════════════════════════════════

# Maps each pipeline status to an estimated progress percentage
_STATUS_PROGRESS = {
    PipelineStatus.PENDING:     5,
    PipelineStatus.INGESTING:   15,
    PipelineStatus.PROFILING:   30,
    PipelineStatus.ANALYZING:   45,
    PipelineStatus.CLEANING:    60,
    PipelineStatus.ENGINEERING: 72,
    PipelineStatus.MODELING:    85,
    PipelineStatus.REPORTING:   95,
    PipelineStatus.COMPLETED:   100,
    PipelineStatus.FAILED:      0,
}

_STATUS_LABELS = {
    PipelineStatus.PENDING:     "Waiting to start…",
    PipelineStatus.INGESTING:   "Reading file…",
    PipelineStatus.PROFILING:   "Analysing columns…",
    PipelineStatus.ANALYZING:   "Detecting target column…",
    PipelineStatus.CLEANING:    "Cleaning data…",
    PipelineStatus.ENGINEERING: "Engineering features…",
    PipelineStatus.MODELING:    "Training models…",
    PipelineStatus.REPORTING:   "Generating report…",
    PipelineStatus.COMPLETED:   "Done!",
    PipelineStatus.FAILED:      "Pipeline failed.",
}


@app.get(
    "/status/{run_id}",
    response_model=PipelineStatusResponse,
    tags=["Pipeline"],
    summary="Check pipeline progress",
)
async def get_status(run_id: str):
    """Poll this endpoint to track pipeline progress (0–100%)."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    return PipelineStatusResponse(
        run_id=run_id,
        status=run.status,
        progress_pct=_STATUS_PROGRESS.get(run.status, 0),
        current_stage=_STATUS_LABELS.get(run.status, ""),
        error_message=run.error_message,
        result=run if run.status == PipelineStatus.COMPLETED else None,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Full result
# ═══════════════════════════════════════════════════════════════════════════════

@app.get(
    "/result/{run_id}",
    tags=["Pipeline"],
    summary="Get full pipeline result as JSON",
)
async def get_result(run_id: str):
    """Returns the complete PipelineRun object including all analysis results."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    if run.status not in (PipelineStatus.COMPLETED, PipelineStatus.FAILED):
        raise HTTPException(
            status_code=409,
            detail=f"Pipeline is still running (status: {run.status.value}).",
        )
    return run.model_dump()


# ═══════════════════════════════════════════════════════════════════════════════
# Download HTML report
# ═══════════════════════════════════════════════════════════════════════════════

@app.get(
    "/report/{run_id}",
    tags=["Reports"],
    summary="Download the HTML analysis report",
)
async def download_report(run_id: str):
    """Download the generated HTML report for this pipeline run."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    if run.status != PipelineStatus.COMPLETED:
        raise HTTPException(status_code=409, detail="Report not ready yet.")
    if not run.report_path or not Path(run.report_path).exists():
        raise HTTPException(status_code=404, detail="Report file not found on disk.")

    return FileResponse(
        path=run.report_path,
        media_type="text/html",
        filename=f"report_{run_id[:8]}.html",
    )


@app.get(
    "/report/{run_id}/json",
    tags=["Reports"],
    summary="Download the JSON analysis report",
)
async def download_json_report(run_id: str):
    """Download the JSON version of the report."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    json_path = settings.OUTPUT_DIR / f"report_{run_id[:8]}.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="JSON report not found.")

    return FileResponse(
        path=str(json_path),
        media_type="application/json",
        filename=f"report_{run_id[:8]}.json",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Download cleaned dataset
# ═══════════════════════════════════════════════════════════════════════════════

@app.get(
    "/download/{run_id}/cleaned",
    tags=["Artifacts"],
    summary="Download the cleaned dataset as CSV",
)
async def download_cleaned(run_id: str):
    """Download the cleaned and preprocessed version of your dataset."""
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    if not run.cleaned_data_path or not Path(run.cleaned_data_path).exists():
        raise HTTPException(status_code=404, detail="Cleaned data not available.")

    return FileResponse(
        path=run.cleaned_data_path,
        media_type="text/csv",
        filename=f"cleaned_{run.filename}",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Override target column
# ═══════════════════════════════════════════════════════════════════════════════

@app.post(
    "/override-target",
    tags=["Pipeline"],
    summary="Override the auto-detected target column and re-run",
)
async def override_target(
    override: TargetOverride,
    background_tasks: BackgroundTasks,
):
    """
    If you disagree with the auto-detected target column, use this endpoint
    to set it manually. The pipeline will re-run from the cleaning step.
    """
    run = get_run(override.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{override.run_id}' not found.")

    upload_files = list(settings.UPLOAD_DIR.glob(f"{override.run_id}.*"))
    if not upload_files:
        raise HTTPException(status_code=404, detail="Original upload file not found.")

    new_run_id = str(uuid.uuid4())
    background_tasks.add_task(
        _run_pipeline_task, upload_files[0], new_run_id, override.target_column
    )

    return PipelineRunResponse(
        run_id=new_run_id,
        status=PipelineStatus.PENDING,
        message=f"Re-running pipeline with target='{override.target_column}'. "
                f"Poll /status/{new_run_id}.",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# List all runs
# ═══════════════════════════════════════════════════════════════════════════════

@app.get(
    "/runs",
    tags=["Pipeline"],
    summary="List all pipeline runs",
)
async def get_all_runs():
    """Returns a summary list of all pipeline runs (newest first)."""
    runs = sorted(list_runs(), key=lambda r: r.created_at, reverse=True)
    return [
        {
            "run_id":    r.run_id,
            "filename":  r.filename,
            "status":    r.status.value,
            "created_at": r.created_at.isoformat(),
            "quality_score": r.dataset_quality_score,
            "target":    r.target_detection.predicted_target if r.target_detection else None,
            "task":      r.target_detection.problem_type.value if r.target_detection else None,
        }
        for r in runs
    ]
