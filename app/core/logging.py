"""
Structured Logging Layer
Provides JSON-capable, leveled, rotating log output via loguru.
"""

from __future__ import annotations

import sys
import logging
from loguru import logger
from app.core.config import settings


# ── Intercept stdlib logging into loguru ─────────────────────────────────────
class InterceptHandler(logging.Handler):
    """Route stdlib `logging` calls through loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno  # type: ignore[assignment]

        frame, depth = sys._getframe(6), 6
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back  # type: ignore[assignment]
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def configure_logging() -> None:
    """
    Configure loguru sinks:
      - Coloured console output (development)
      - JSON-structured rotating file (all environments)
    """
    logger.remove()  # Remove default handler

    # Console sink
    logger.add(
        sys.stderr,
        level=settings.LOG_LEVEL,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
            "<level>{message}</level>"
        ),
        colorize=True,
        backtrace=settings.DEBUG,
        diagnose=settings.DEBUG,
    )

    # File sink (structured JSON)
    if settings.LOG_FILE:
        logger.add(
            str(settings.LOG_FILE),
            level=settings.LOG_LEVEL,
            format="{time} | {level} | {name}:{function}:{line} | {message}",
            rotation="100 MB",
            retention="30 days",
            compression="gz",
            serialize=True,  # JSON output
            backtrace=True,
            diagnose=False,  # Never put sensitive data in file
        )

    # Redirect stdlib logging
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

    # Silence noisy third-party loggers
    for noisy in ["uvicorn", "fastapi", "sqlalchemy.engine", "httpx"]:
        logging.getLogger(noisy).handlers = [InterceptHandler()]
        logging.getLogger(noisy).propagate = False

    logger.info(
        "Logging configured",
        env=settings.APP_ENV,
        level=settings.LOG_LEVEL,
    )


configure_logging()

__all__ = ["logger"]
