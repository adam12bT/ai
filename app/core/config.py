"""
AI Dataset Intelligence Pipeline
Core Configuration & Settings
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """
    Centralised application settings loaded from environment variables
    or a .env file. All sensitive values have secure defaults and are
    override-able via environment without code changes.
    """

    # ── Application ──────────────────────────────────────────────────────
    APP_NAME: str = "AI Dataset Intelligence Pipeline"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = Field(default="development", pattern="^(development|staging|production)$")
    DEBUG: bool = True
    SECRET_KEY: str = "CHANGE_ME_IN_PRODUCTION_USE_LONG_RANDOM_STRING"

    # ── Server ────────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 4
    RELOAD: bool = True

    # ── File Upload ───────────────────────────────────────────────────────
    UPLOAD_DIR: Path = Path("/tmp/ai_pipeline/uploads")
    OUTPUT_DIR: Path = Path("/tmp/ai_pipeline/outputs")
    MAX_FILE_SIZE_MB: int = 500
    ALLOWED_EXTENSIONS: list[str] = [".csv", ".xlsx", ".xls", ".json", ".parquet"]
    CHUNK_SIZE_ROWS: int = 50_000

    # ── Database ──────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://pipeline:pipeline@localhost:5432/ai_pipeline"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # ── Redis ─────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 3600

    # ── MLflow ────────────────────────────────────────────────────────────
    MLFLOW_TRACKING_URI: str = "http://localhost:5001"
    MLFLOW_EXPERIMENT_NAME: str = "ai_pipeline"

    # ── LLM (optional) ────────────────────────────────────────────────────
    OPENAI_API_KEY: Optional[str] = None
    LLM_ENABLED: bool = False
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_MAX_TOKENS: int = 2048

    # ── Embedding Model ───────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_CACHE_DIR: Path = Path("/tmp/ai_pipeline/embeddings")

    # ── Target Detection Weights ──────────────────────────────────────────
    HEURISTIC_WEIGHT: float = 0.35
    STATISTICAL_WEIGHT: float = 0.30
    SEMANTIC_WEIGHT: float = 0.25
    POSITIONAL_WEIGHT: float = 0.10

    # ── Feature Engineering ───────────────────────────────────────────────
    MAX_CATEGORICAL_CARDINALITY: int = 50
    MAX_ONEHOT_CARDINALITY: int = 15
    POLYNOMIAL_DEGREE: int = 2
    CORRELATION_THRESHOLD: float = 0.95

    # ── Model Training ────────────────────────────────────────────────────
    CV_FOLDS: int = 5
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    N_JOBS: int = -1
    MAX_TRAINING_TIME_SECONDS: int = 300

    # ── Logging ───────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FILE: Optional[Path] = Path("/tmp/ai_pipeline/logs/pipeline.log")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Singleton settings instance
settings = Settings()

# Ensure required directories exist
for _dir in [
    settings.UPLOAD_DIR,
    settings.OUTPUT_DIR,
    settings.EMBEDDING_CACHE_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

if settings.LOG_FILE:
    settings.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
