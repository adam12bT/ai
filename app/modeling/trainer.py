"""
Baseline Model Trainer
Automatically trains and evaluates multiple models based on the detected ML task.
Integrates with MLflow for experiment tracking.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from app.core.config import settings
from app.core.logging import logger
from app.core.models import (
    MLTaskType,
    ModelMetrics,
    ModelTrainingResult,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════

def train_baseline_models(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: MLTaskType,
    run_id: str,
) -> ModelTrainingResult:
    """
    Train multiple baseline models, evaluate each, and return ranked results.

    Args:
        X:         Preprocessed feature DataFrame.
        y:         Encoded target Series.
        task_type: Detected ML task type.
        run_id:    Pipeline run ID for MLflow tracking.

    Returns:
        ModelTrainingResult with ranked model metrics.
    """
    logger.info("Starting baseline model training", task=task_type.value, features=X.shape[1])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=settings.TEST_SIZE,
        random_state=settings.RANDOM_STATE,
        stratify=y if task_type in (
            MLTaskType.BINARY_CLASSIFICATION, MLTaskType.MULTICLASS_CLASSIFICATION
        ) else None,
    )

    # Get model registry for task type
    model_registry = _get_models(task_type)
    all_metrics: list[ModelMetrics] = []
    trained_models: dict[str, Any] = {}

    # Start MLflow run
    mlflow_run_id = _start_mlflow_run(run_id, task_type)

    for model_name, model in model_registry.items():
        metrics = _train_and_evaluate(
            model_name=model_name,
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            task_type=task_type,
        )
        all_metrics.append(metrics)
        trained_models[model_name] = model

        # Log to MLflow
        _log_mlflow_metrics(metrics, model_name)

    # Sort by primary metric
    all_metrics.sort(key=lambda m: _primary_score(m, task_type), reverse=True)
    best = all_metrics[0]

    # Log best model to MLflow
    _log_best_model(trained_models.get(best.model_name), best.model_name, mlflow_run_id)

    logger.info(
        "Model training complete",
        best_model=best.model_name,
        best_score=round(_primary_score(best, task_type), 4),
    )

    return ModelTrainingResult(
        best_model=best.model_name,
        best_score=round(_primary_score(best, task_type), 4),
        models=all_metrics,
        mlflow_run_id=mlflow_run_id,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Model registry
# ═══════════════════════════════════════════════════════════════════════════════

def _get_models(task_type: MLTaskType) -> dict:
    """Return a dict of {name: sklearn-compatible model}."""
    models = {}

    if task_type in (MLTaskType.BINARY_CLASSIFICATION, MLTaskType.MULTICLASS_CLASSIFICATION):
        models["logistic_regression"] = LogisticRegression(
            max_iter=500, random_state=settings.RANDOM_STATE, n_jobs=settings.N_JOBS
        )
        models["random_forest"] = RandomForestClassifier(
            n_estimators=100, random_state=settings.RANDOM_STATE, n_jobs=settings.N_JOBS
        )
        # XGBoost
        try:
            from xgboost import XGBClassifier
            models["xgboost"] = XGBClassifier(
                n_estimators=100, learning_rate=0.1,
                random_state=settings.RANDOM_STATE, n_jobs=settings.N_JOBS,
                eval_metric="logloss", verbosity=0,
            )
        except ImportError:
            pass
        # LightGBM
        try:
            from lightgbm import LGBMClassifier
            models["lightgbm"] = LGBMClassifier(
                n_estimators=100, learning_rate=0.1,
                random_state=settings.RANDOM_STATE, n_jobs=settings.N_JOBS,
                verbose=-1,
            )
        except ImportError:
            pass
        # CatBoost
        try:
            from catboost import CatBoostClassifier
            models["catboost"] = CatBoostClassifier(
                iterations=100, learning_rate=0.1,
                random_seed=settings.RANDOM_STATE, verbose=0,
            )
        except ImportError:
            pass

    elif task_type == MLTaskType.REGRESSION:
        models["linear_regression"] = LinearRegression(n_jobs=settings.N_JOBS)
        models["random_forest"] = RandomForestRegressor(
            n_estimators=100, random_state=settings.RANDOM_STATE, n_jobs=settings.N_JOBS
        )
        try:
            from xgboost import XGBRegressor
            models["xgboost"] = XGBRegressor(
                n_estimators=100, learning_rate=0.1,
                random_state=settings.RANDOM_STATE, n_jobs=settings.N_JOBS, verbosity=0,
            )
        except ImportError:
            pass
        try:
            from lightgbm import LGBMRegressor
            models["lightgbm"] = LGBMRegressor(
                n_estimators=100, learning_rate=0.1,
                random_state=settings.RANDOM_STATE, n_jobs=settings.N_JOBS, verbose=-1,
            )
        except ImportError:
            pass

    return models


# ═══════════════════════════════════════════════════════════════════════════════
# Training & evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def _train_and_evaluate(
    model_name: str,
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    task_type: MLTaskType,
) -> ModelMetrics:
    logger.debug("Training model", name=model_name)
    start = time.time()

    # Cross-validation
    cv_scoring = _cv_metric(task_type)
    try:
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=settings.CV_FOLDS,
            scoring=cv_scoring,
            n_jobs=settings.N_JOBS,
        )
        cv_mean = float(np.mean(cv_scores))
        cv_std  = float(np.std(cv_scores))
    except Exception as exc:
        logger.warning("CV failed", model=model_name, error=str(exc))
        cv_mean, cv_std = 0.0, 0.0

    # Final fit
    try:
        model.fit(X_train, y_train)
    except Exception as exc:
        logger.error("Model fit failed", model=model_name, error=str(exc))
        return ModelMetrics(
            model_name=model_name, task_type=task_type,
            cv_score_mean=cv_mean, cv_score_std=cv_std,
            training_time_seconds=round(time.time() - start, 2),
        )

    elapsed = round(time.time() - start, 2)
    y_pred = model.predict(X_test)

    metrics = ModelMetrics(
        model_name=model_name,
        task_type=task_type,
        training_time_seconds=elapsed,
        cv_score_mean=round(cv_mean, 4),
        cv_score_std=round(cv_std, 4),
    )

    if task_type in (MLTaskType.BINARY_CLASSIFICATION, MLTaskType.MULTICLASS_CLASSIFICATION):
        avg = "binary" if task_type == MLTaskType.BINARY_CLASSIFICATION else "weighted"
        metrics.accuracy  = round(float(accuracy_score(y_test, y_pred)), 4)
        metrics.precision = round(float(precision_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        metrics.recall    = round(float(recall_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        metrics.f1        = round(float(f1_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        # ROC AUC
        try:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_test)
                if task_type == MLTaskType.BINARY_CLASSIFICATION:
                    metrics.roc_auc = round(float(roc_auc_score(y_test, proba[:, 1])), 4)
                else:
                    metrics.roc_auc = round(float(
                        roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
                    ), 4)
        except Exception:
            pass

    elif task_type == MLTaskType.REGRESSION:
        metrics.rmse = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
        metrics.mae  = round(float(mean_absolute_error(y_test, y_pred)), 4)
        metrics.r2   = round(float(r2_score(y_test, y_pred)), 4)

    logger.debug(
        "Model evaluated",
        model=model_name,
        score=round(_primary_score(metrics, task_type), 4),
        time=elapsed,
    )
    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
# MLflow integration
# ═══════════════════════════════════════════════════════════════════════════════

def _start_mlflow_run(run_id: str, task_type: MLTaskType) -> str | None:
    try:
        import mlflow
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        active = mlflow.start_run(run_name=f"pipeline_{run_id[:8]}")
        mlflow.log_param("task_type", task_type.value)
        mlflow.log_param("run_id", run_id)
        return active.info.run_id
    except Exception as exc:
        logger.warning("MLflow start_run failed", error=str(exc))
        return None


def _log_mlflow_metrics(metrics: ModelMetrics, model_name: str) -> None:
    try:
        import mlflow
        prefix = f"{model_name}/"
        metric_dict = {
            k: v for k, v in metrics.model_dump().items()
            if isinstance(v, float) and k not in ("training_time_seconds",)
        }
        for k, v in metric_dict.items():
            if v is not None:
                mlflow.log_metric(f"{prefix}{k}", v)
        mlflow.log_metric(f"{prefix}training_time", metrics.training_time_seconds)
    except Exception:
        pass


def _log_best_model(model: Any, name: str, run_id: str | None) -> None:
    if model is None or run_id is None:
        return
    try:
        import mlflow
        import mlflow.sklearn
        mlflow.sklearn.log_model(model, artifact_path=f"models/{name}")
        mlflow.end_run()
    except Exception as exc:
        logger.warning("MLflow model logging failed", error=str(exc))


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _primary_score(metrics: ModelMetrics, task_type: MLTaskType) -> float:
    if task_type in (MLTaskType.BINARY_CLASSIFICATION, MLTaskType.MULTICLASS_CLASSIFICATION):
        return metrics.roc_auc or metrics.f1 or metrics.accuracy or 0.0
    elif task_type == MLTaskType.REGRESSION:
        return metrics.r2 or 0.0
    return 0.0


def _cv_metric(task_type: MLTaskType) -> str:
    if task_type == MLTaskType.BINARY_CLASSIFICATION:
        return "roc_auc"
    elif task_type == MLTaskType.MULTICLASS_CLASSIFICATION:
        return "f1_weighted"
    elif task_type == MLTaskType.REGRESSION:
        return "r2"
    return "accuracy"
