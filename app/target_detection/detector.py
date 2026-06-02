"""
Target Detection Engine
Hybrid intelligence system combining:
  1. Heuristics       (column name patterns, position, cardinality)
  2. Statistical      (mutual information, correlation, chi-square)
  3. Semantic         (sentence embeddings + ontology vocabulary)
  4. LLM reasoning    (optional, supplementary)

Final score = 0.35*heuristic + 0.30*statistical + 0.25*semantic + 0.10*positional
"""

from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    chi2,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.preprocessing import LabelEncoder

from app.core.config import settings
from app.core.logging import logger
from app.core.models import (
    DatasetSchema,
    MLTaskType,
    ColumnType,
    TargetDetectionResult,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Vocabulary maps for heuristic scoring
# ═══════════════════════════════════════════════════════════════════════════════

_POSITIVE_KEYWORDS = {
    # Strong target signals (+1.0)
    "target": 1.0, "label": 1.0, "class": 0.95, "outcome": 0.9,
    "churn": 0.95, "fraud": 0.95, "risk": 0.85, "default": 0.9,
    "diagnosis": 0.9, "status": 0.75, "result": 0.75,
    # Regression targets
    "price": 0.85, "revenue": 0.85, "sales": 0.8, "cost": 0.8,
    "salary": 0.8, "wage": 0.8, "score": 0.75, "rating": 0.75,
    "amount": 0.7, "value": 0.7, "profit": 0.8,
    # Medical
    "survival": 0.9, "death": 0.85, "disease": 0.85, "infection": 0.85,
    # Binary flags
    "approved": 0.8, "converted": 0.8, "clicked": 0.75, "purchased": 0.8,
    "defaulted": 0.9, "cancelled": 0.8,
    "y": 0.5,  # common in UCI datasets
}

_NEGATIVE_KEYWORDS = {
    "id", "uuid", "guid", "pk", "key", "oid", "rowid",
    "created_at", "updated_at", "modified_at", "deleted_at",
    "timestamp", "time", "date", "created", "updated", "modified",
    "email", "url", "link", "href", "image", "img", "photo",
    "path", "file", "hash", "token", "session", "index",
    "row_number", "seq", "sequence",
}

# Semantic vocabulary for embedding-based matching
_TARGET_CONCEPTS = [
    "prediction target",
    "outcome variable",
    "dependent variable",
    "label to predict",
    "binary classification target",
    "regression target",
    "churn prediction",
    "fraud detection",
    "disease diagnosis",
    "survival outcome",
    "customer conversion",
]


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════

def detect_target(
    df: pd.DataFrame,
    schema: DatasetSchema,
    llm_enabled: bool = False,
) -> TargetDetectionResult:
    """
    Run the full hybrid target-detection pipeline.

    Returns:
        TargetDetectionResult with predicted target, problem type, and confidence.
    """
    logger.info("Starting target detection", n_cols=len(df.columns))

    columns = list(df.columns)
    n_cols = len(columns)

    # Skip non-informative columns immediately
    candidate_cols = [
        col for col in columns
        if schema.columns.get(col) and not schema.columns[col].is_id_like
        and schema.columns[col].inferred_type
           not in (ColumnType.ID, ColumnType.UUID, ColumnType.EMAIL, ColumnType.URL)
        and schema.columns[col].null_pct < 90
        and not schema.columns[col].is_constant
    ]

    if not candidate_cols:
        candidate_cols = columns  # Fallback

    # ── Score each candidate ────────────────────────────────────────────────
    scores: dict[str, dict[str, float]] = {}
    for i, col in enumerate(candidate_cols):
        h_score  = _heuristic_score(col, df[col], schema)
        s_score  = _statistical_score(col, df, schema, candidate_cols)
        sem_score = _semantic_score(col)
        p_score  = _positional_score(i, n_cols)

        final = (
            settings.HEURISTIC_WEIGHT  * h_score +
            settings.STATISTICAL_WEIGHT * s_score +
            settings.SEMANTIC_WEIGHT   * sem_score +
            settings.POSITIONAL_WEIGHT * p_score
        )
        scores[col] = {
            "heuristic":   h_score,
            "statistical": s_score,
            "semantic":    sem_score,
            "positional":  p_score,
            "final":       final,
        }
        logger.debug(
            "Target candidate scored",
            column=col,
            heuristic=round(h_score, 3),
            statistical=round(s_score, 3),
            semantic=round(sem_score, 3),
            final=round(final, 3),
        )

    # ── Rank candidates ─────────────────────────────────────────────────────
    ranked = sorted(scores.items(), key=lambda x: x[1]["final"], reverse=True)
    best_col, best_scores = ranked[0]
    alternatives = [col for col, _ in ranked[1:4]]

    # ── Detect problem type ──────────────────────────────────────────────────
    problem_type = _detect_problem_type(df[best_col], schema.columns.get(best_col))

    # ── Optional LLM layer ──────────────────────────────────────────────────
    llm_reasoning = None
    llm_confidence = None
    if llm_enabled and settings.LLM_ENABLED and settings.OPENAI_API_KEY:
        llm_reasoning, llm_confidence = _llm_target_reasoning(
            schema, best_col, alternatives, problem_type
        )

    # ── Confidence calibration ──────────────────────────────────────────────
    confidence = _calibrate_confidence(best_scores["final"], ranked)

    reasoning = _build_reasoning(best_col, best_scores, problem_type)

    result = TargetDetectionResult(
        predicted_target=best_col,
        problem_type=problem_type,
        confidence=round(confidence, 3),
        alternative_targets=alternatives,
        reasoning=reasoning,
        heuristic_score=round(best_scores["heuristic"], 3),
        statistical_score=round(best_scores["statistical"], 3),
        semantic_score=round(best_scores["semantic"], 3),
        positional_score=round(best_scores["positional"], 3),
        llm_reasoning=llm_reasoning,
        llm_confidence=llm_confidence,
    )
    logger.info(
        "Target detection complete",
        target=best_col,
        task=problem_type.value,
        confidence=result.confidence,
    )
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Score components
# ═══════════════════════════════════════════════════════════════════════════════

def _heuristic_score(col: str, series: pd.Series, schema: DatasetSchema) -> float:
    """Name-based heuristics + cardinality + distribution checks."""
    name_lower = col.lower().replace(" ", "_")
    score = 0.0

    # Keyword matching (positive)
    for keyword, weight in _POSITIVE_KEYWORDS.items():
        if keyword in name_lower:
            score = max(score, weight)

    # Keyword matching (negative)
    for keyword in _NEGATIVE_KEYWORDS:
        if keyword in name_lower:
            return 0.0

    # Cardinality bonuses
    col_stats = schema.columns.get(col)
    if col_stats:
        card = col_stats.cardinality_ratio
        n_unique = col_stats.unique_count

        # Binary — strong classification signal
        if n_unique == 2:
            score += 0.15

        # Small multiclass
        elif 3 <= n_unique <= 20:
            score += 0.10

        # Very low cardinality (<3 values but not binary) could be ordinal
        elif n_unique == 1:
            score -= 0.5  # Constant — bad target

        # Regression-range score
        if col_stats.inferred_type == ColumnType.NUMERIC and n_unique > 20:
            score += 0.05

    return float(np.clip(score, 0.0, 1.0))


def _statistical_score(
    col: str,
    df: pd.DataFrame,
    schema: DatasetSchema,
    candidates: list[str],
) -> float:
    """Mutual information between this column and all other features."""
    try:
        feature_cols = [c for c in candidates if c != col]
        if not feature_cols:
            return 0.5  # No features to compare

        # Build a small feature matrix
        X_parts = []
        for fc in feature_cols[:20]:  # cap at 20 for speed
            col_data = df[fc].copy()
            if col_data.dtype == "object" or str(col_data.dtype) == "category":
                col_data = LabelEncoder().fit_transform(
                    col_data.astype(str).fillna("__NA__")
                )
            else:
                col_data = pd.to_numeric(col_data, errors="coerce").fillna(
                    col_data.median() if hasattr(col_data, "median") else 0
                )
            X_parts.append(col_data.values.reshape(-1, 1))

        if not X_parts:
            return 0.5

        X = np.hstack(X_parts)

        # Encode target
        y = df[col].copy()
        col_stats = schema.columns.get(col)
        is_numeric_target = (
            col_stats and col_stats.inferred_type == ColumnType.NUMERIC
            and col_stats.unique_count > 20
        )

        if is_numeric_target:
            y_enc = pd.to_numeric(y, errors="coerce").fillna(0).values
            mi = mutual_info_regression(X, y_enc, random_state=settings.RANDOM_STATE)
        else:
            y_enc = LabelEncoder().fit_transform(y.astype(str).fillna("__NA__"))
            mi = mutual_info_classif(
                X, y_enc, discrete_features=False, random_state=settings.RANDOM_STATE
            )

        # Mean normalised MI across features
        mi_norm = mi / (mi.max() + 1e-9)
        score = float(np.mean(mi_norm))
        return float(np.clip(score * 2.0, 0.0, 1.0))  # stretch to [0,1]

    except Exception as exc:
        logger.debug("Statistical scoring failed", column=col, error=str(exc))
        return 0.0


def _semantic_score(col: str) -> float:
    """
    Lightweight semantic scoring using a keyword vocabulary.
    Full embedding-based scoring requires sentence-transformers (enabled when available).
    """
    name_tokens = set(col.lower().replace("_", " ").split())

    # Ontology vocabulary
    ontology_targets = {
        "churn", "fraud", "target", "label", "outcome", "survival",
        "death", "disease", "diagnosis", "default", "status", "result",
        "price", "revenue", "salary", "score", "rating", "purchased",
        "conversion", "click", "buy", "sell", "approve", "cancel",
    }

    overlap = name_tokens & ontology_targets
    base_score = min(1.0, len(overlap) * 0.4)

    # Attempt embedding-based similarity if transformers available
    try:
        from sentence_transformers import SentenceTransformer, util  # noqa: F401
        # Only load model once and cache it
        if not hasattr(_semantic_score, "_model"):
            _semantic_score._model = SentenceTransformer(  # type: ignore[attr-defined]
                settings.EMBEDDING_MODEL,
                cache_folder=str(settings.EMBEDDING_CACHE_DIR),
            )
            _semantic_score._concept_embeddings = (  # type: ignore[attr-defined]
                _semantic_score._model.encode(_TARGET_CONCEPTS, convert_to_tensor=True)  # type: ignore[attr-defined]
            )
        model = _semantic_score._model  # type: ignore[attr-defined]
        concept_embs = _semantic_score._concept_embeddings  # type: ignore[attr-defined]

        col_emb = model.encode(col.replace("_", " "), convert_to_tensor=True)
        sims = util.cos_sim(col_emb, concept_embs)[0]
        embedding_score = float(sims.max().item())
        return float(np.clip(max(base_score, embedding_score), 0.0, 1.0))

    except ImportError:
        pass
    except Exception as exc:
        logger.debug("Embedding scoring failed", column=col, error=str(exc))

    return base_score


def _positional_score(col_index: int, n_cols: int) -> float:
    """Columns near the end of a dataset are more likely targets (convention)."""
    if n_cols <= 1:
        return 0.5
    position_ratio = col_index / (n_cols - 1)
    # Gaussian bump centred at the last column
    score = math.exp(-3 * (1 - position_ratio) ** 2)
    return float(np.clip(score, 0.0, 1.0))


# ═══════════════════════════════════════════════════════════════════════════════
# Problem-type detection
# ═══════════════════════════════════════════════════════════════════════════════

def _detect_problem_type(
    series: pd.Series,
    col_stats,
) -> MLTaskType:
    """Determine ML task from target column properties."""
    if col_stats is None:
        return MLTaskType.UNKNOWN

    n_unique = col_stats.unique_count
    col_type = col_stats.inferred_type

    # Datetime → time series
    if col_type == ColumnType.DATETIME:
        return MLTaskType.TIME_SERIES

    # Numeric with many unique values → regression
    if col_type == ColumnType.NUMERIC and n_unique > 20:
        return MLTaskType.REGRESSION

    # Binary → binary classification
    if n_unique == 2:
        return MLTaskType.BINARY_CLASSIFICATION

    # Small set of discrete classes → multiclass
    if 3 <= n_unique <= 50:
        return MLTaskType.MULTICLASS_CLASSIFICATION

    # Very high cardinality numeric → regression
    if col_type == ColumnType.NUMERIC:
        return MLTaskType.REGRESSION

    return MLTaskType.BINARY_CLASSIFICATION


# ═══════════════════════════════════════════════════════════════════════════════
# Optional LLM Layer
# ═══════════════════════════════════════════════════════════════════════════════

def _llm_target_reasoning(
    schema: DatasetSchema,
    best_col: str,
    alternatives: list[str],
    problem_type: MLTaskType,
) -> tuple[Optional[str], Optional[float]]:
    """
    Query OpenAI to supplement the scoring system.
    Returns (reasoning_text, confidence_float) or (None, None) on error.
    """
    try:
        import openai  # noqa: F401

        # Build a concise schema description
        schema_desc = []
        for col, stats in list(schema.columns.items())[:30]:  # limit context
            schema_desc.append(
                f"  - {col} | type={stats.inferred_type.value} "
                f"| unique={stats.unique_count} | null_pct={stats.null_pct}%"
            )

        prompt = f"""You are an expert data scientist.

Dataset schema ({schema.row_count} rows, {schema.column_count} columns):
{chr(10).join(schema_desc)}

The automated system selected '{best_col}' as the target column with task type '{problem_type.value}'.
Alternative candidates: {alternatives}.

Please verify or challenge this selection and provide:
1. Your agreed or alternative target column
2. The ML problem type
3. Your confidence (0-1)
4. Brief reasoning (2-3 sentences)

Respond ONLY as JSON with keys: target_column, problem_type, confidence, reasoning
"""
        client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=settings.LLM_MAX_TOKENS,
            temperature=0.1,
        )
        raw = response.choices[0].message.content or ""
        parsed = json.loads(raw.strip())
        return parsed.get("reasoning"), float(parsed.get("confidence", 0.5))

    except Exception as exc:
        logger.warning("LLM target reasoning failed", error=str(exc))
        return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _calibrate_confidence(best_score: float, ranked: list) -> float:
    """
    Calibrate confidence based on score gap between top-1 and top-2 candidate.
    A large gap → high confidence; close scores → lower confidence.
    """
    if len(ranked) < 2:
        return min(0.99, best_score)
    gap = best_score - ranked[1][1]["final"]
    calibrated = best_score * (0.7 + 0.3 * min(1.0, gap * 5))
    return float(np.clip(calibrated, 0.0, 0.99))


def _build_reasoning(col: str, scores: dict, problem_type: MLTaskType) -> str:
    parts = [f"Column '{col}' selected as target."]
    if scores["heuristic"] > 0.6:
        parts.append("Strong keyword match in column name.")
    if scores["statistical"] > 0.5:
        parts.append("High mutual information with other features.")
    if scores["semantic"] > 0.4:
        parts.append("Semantic similarity to known target concepts.")
    if scores["positional"] > 0.6:
        parts.append("Column is positioned towards dataset end (common convention).")
    parts.append(f"Detected task: {problem_type.value}.")
    return " ".join(parts)
