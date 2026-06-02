"""
Explainability Engine
Uses SHAP to explain:
  - Why each feature matters for predictions
  - Which features the best model relies on most
  - Global feature importance summary

Plain-English: this file answers the question
"WHY did the model make this decision?"
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from app.core.logging import logger


def compute_shap_importance(
    model: Any,
    X: pd.DataFrame,
    max_rows: int = 500,
) -> dict[str, float]:
    """
    Compute SHAP-based feature importance scores.

    Returns a dict of {feature_name: mean_abs_shap_value},
    sorted from most to least important.
    """
    try:
        import shap

        # Use a sample for speed on large datasets
        sample = X.iloc[:max_rows] if len(X) > max_rows else X

        # Choose the right SHAP explainer based on model type
        model_type = type(model).__name__.lower()

        if any(k in model_type for k in ["xgb", "lgbm", "catboost", "forest", "tree", "gradient"]):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(sample)
        else:
            explainer = shap.LinearExplainer(model, sample)
            shap_values = explainer.shap_values(sample)

        # For multiclass, shap_values is a list — take mean across classes
        if isinstance(shap_values, list):
            arr = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        else:
            arr = np.abs(shap_values)

        mean_importance = np.mean(arr, axis=0)
        importance_dict = dict(zip(X.columns, mean_importance.tolist()))

        # Sort descending
        sorted_importance = dict(
            sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        )
        logger.info("SHAP importance computed", n_features=len(sorted_importance))
        return sorted_importance

    except ImportError:
        logger.warning("SHAP not installed, falling back to model feature_importances_")
        return _fallback_importance(model, X)
    except Exception as exc:
        logger.warning("SHAP computation failed", error=str(exc))
        return _fallback_importance(model, X)


def _fallback_importance(model: Any, X: pd.DataFrame) -> dict[str, float]:
    """
    Fallback: use sklearn's built-in feature_importances_ or coef_
    when SHAP is unavailable or fails.
    """
    try:
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif hasattr(model, "coef_"):
            imp = np.abs(model.coef_).flatten()[:len(X.columns)]
        else:
            return {}

        importance_dict = dict(zip(X.columns, imp.tolist()))
        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    except Exception:
        return {}


def generate_importance_summary(importance: dict[str, float], top_n: int = 10) -> str:
    """
    Generate a plain-English summary of the top N most important features.
    """
    if not importance:
        return "Feature importance could not be computed."

    top = list(importance.items())[:top_n]
    total = sum(v for _, v in importance.items()) or 1.0

    lines = ["Top features driving model predictions:\n"]
    for rank, (feat, score) in enumerate(top, 1):
        pct = round(score / total * 100, 1)
        lines.append(f"  {rank}. '{feat}' — {pct}% contribution")

    return "\n".join(lines)
