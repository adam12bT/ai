"""
Feature Engineering Engine
Handles: datetime extraction, encoding, scaling, feature selection,
and interaction/polynomial feature generation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from app.core.config import settings
from app.core.logging import logger
from app.core.models import (
    ColumnType,
    DatasetSchema,
    EncodingStrategy,
    FeatureEngineeringReport,
    FeatureInfo,
    MLTaskType,
    ScalingStrategy,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════════

def engineer_features(
    df: pd.DataFrame,
    schema: DatasetSchema,
    target_col: str,
    task_type: MLTaskType,
) -> tuple[pd.DataFrame, pd.Series, FeatureEngineeringReport, dict]:
    """
    Full feature engineering pipeline.

    Returns:
        X:       Feature DataFrame (encoded + scaled)
        y:       Target Series
        report:  FeatureEngineeringReport
        meta:    Metadata dict (encoders, scalers, feature names)
    """
    logger.info("Starting feature engineering", task=task_type.value)

    df = df.copy()

    # Separate target
    y = df[target_col].copy()
    X = df.drop(columns=[target_col])

    original_cols = list(X.columns)
    features: list[FeatureInfo] = []
    encoding_map: dict[str, EncodingStrategy] = {}
    scaling_map: dict[str, ScalingStrategy] = {}
    meta: dict = {"encoders": {}, "scalers": {}, "ohe_columns": {}}

    # ── 1. Extract datetime features ─────────────────────────────────────────
    X, dt_features = _extract_datetime_features(X, schema)
    features.extend(dt_features)

    # ── 2. Drop ID-like / leakage columns ────────────────────────────────────
    X = _drop_non_predictive(X, schema)

    # ── 3. Encode categoricals ───────────────────────────────────────────────
    X, features, encoding_map, meta = _encode_categoricals(
        X, schema, task_type, y, features, encoding_map, meta
    )

    # ── 4. Scale numerics ─────────────────────────────────────────────────────
    X, scaling_map, meta = _scale_numerics(X, task_type, scaling_map, meta)

    # ── 5. Encode target ──────────────────────────────────────────────────────
    y, meta = _encode_target(y, task_type, meta)

    # ── 6. Feature selection ──────────────────────────────────────────────────
    X, selected_cols = _select_features(X, y, task_type)

    # Mark features as selected/not
    selected_set = set(selected_cols)
    for f in features:
        f.selected = f.name in selected_set

    # Add any remaining numeric features not yet in list
    for col in X.columns:
        if not any(f.name == col for f in features):
            features.append(FeatureInfo(
                name=col, source_columns=[col],
                transformation="passthrough", selected=True,
            ))

    report = FeatureEngineeringReport(
        original_feature_count=len(original_cols),
        engineered_feature_count=len(X.columns) + len(dt_features),
        selected_feature_count=len(X.columns),
        features=features,
        encoding_map=encoding_map,
        scaling_map=scaling_map,
    )

    logger.info(
        "Feature engineering complete",
        original=report.original_feature_count,
        final=report.selected_feature_count,
    )
    return X, y, report, meta


# ═══════════════════════════════════════════════════════════════════════════════
# Step implementations
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_datetime_features(
    X: pd.DataFrame,
    schema: DatasetSchema,
) -> tuple[pd.DataFrame, list[FeatureInfo]]:
    features = []
    dt_cols = [
        col for col, stats in schema.columns.items()
        if col in X.columns and stats.inferred_type == ColumnType.DATETIME
    ]
    for col in dt_cols:
        try:
            dt = pd.to_datetime(X[col], errors="coerce")
            base = col.rstrip("_date").rstrip("_time").rstrip("_at")
            new_cols = {
                f"{base}_year":    dt.dt.year,
                f"{base}_month":   dt.dt.month,
                f"{base}_day":     dt.dt.day,
                f"{base}_dayofweek": dt.dt.dayofweek,
                f"{base}_quarter": dt.dt.quarter,
                f"{base}_hour":    dt.dt.hour,
            }
            for nc, vals in new_cols.items():
                X[nc] = vals
                features.append(FeatureInfo(
                    name=nc, source_columns=[col],
                    transformation="datetime_extraction", selected=True,
                ))
            X = X.drop(columns=[col])
        except Exception as exc:
            logger.debug("Datetime extraction failed", column=col, error=str(exc))
    return X, features


def _drop_non_predictive(X: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    to_drop = []
    for col in X.columns:
        stats = schema.columns.get(col)
        if stats and (stats.is_id_like or stats.inferred_type in (
            ColumnType.ID, ColumnType.UUID, ColumnType.EMAIL, ColumnType.URL,
        )):
            to_drop.append(col)
    if to_drop:
        logger.debug("Dropping non-predictive columns", columns=to_drop)
        X = X.drop(columns=to_drop)
    return X


def _encode_categoricals(
    X: pd.DataFrame,
    schema: DatasetSchema,
    task_type: MLTaskType,
    y: pd.Series,
    features: list[FeatureInfo],
    encoding_map: dict,
    meta: dict,
) -> tuple[pd.DataFrame, list, dict, dict]:
    cat_cols = [
        col for col in X.columns
        if X[col].dtype == "object" or str(X[col].dtype) == "category"
    ]

    for col in cat_cols:
        n_unique = X[col].nunique()

        if n_unique <= 1:
            X = X.drop(columns=[col])
            continue

        # Choose encoding strategy
        if n_unique <= settings.MAX_ONEHOT_CARDINALITY:
            # One-hot
            ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first")
            encoded = ohe.fit_transform(X[[col]].astype(str))
            new_cols = [f"{col}__{c}" for c in ohe.categories_[0][1:]]
            ohe_df = pd.DataFrame(encoded, columns=new_cols, index=X.index)
            X = pd.concat([X.drop(columns=[col]), ohe_df], axis=1)
            meta["encoders"][col] = ohe
            meta["ohe_columns"][col] = new_cols
            encoding_map[col] = EncodingStrategy.ONEHOT
            for nc in new_cols:
                features.append(FeatureInfo(
                    name=nc, source_columns=[col],
                    transformation="onehot_encoding", selected=True,
                ))

        elif n_unique <= settings.MAX_CATEGORICAL_CARDINALITY:
            # Frequency encoding
            freq = X[col].value_counts(normalize=True)
            X[col] = X[col].map(freq).fillna(0.0)
            meta["encoders"][col] = freq
            encoding_map[col] = EncodingStrategy.FREQUENCY
            features.append(FeatureInfo(
                name=col, source_columns=[col],
                transformation="frequency_encoding", selected=True,
            ))

        else:
            # Label encode very high cardinality
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            meta["encoders"][col] = le
            encoding_map[col] = EncodingStrategy.LABEL
            features.append(FeatureInfo(
                name=col, source_columns=[col],
                transformation="label_encoding", selected=True,
            ))

    return X, features, encoding_map, meta


def _scale_numerics(
    X: pd.DataFrame,
    task_type: MLTaskType,
    scaling_map: dict,
    meta: dict,
) -> tuple[pd.DataFrame, dict, dict]:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        return X, scaling_map, meta

    # Choose scaler: RobustScaler for regression (less sensitive to outliers)
    if task_type == MLTaskType.REGRESSION:
        scaler = RobustScaler()
        strat = ScalingStrategy.ROBUST
    else:
        scaler = StandardScaler()
        strat = ScalingStrategy.STANDARD

    X[num_cols] = scaler.fit_transform(X[num_cols])
    meta["scalers"]["numeric"] = scaler
    for col in num_cols:
        scaling_map[col] = strat

    return X, scaling_map, meta


def _encode_target(
    y: pd.Series,
    task_type: MLTaskType,
    meta: dict,
) -> tuple[pd.Series, dict]:
    if task_type in (MLTaskType.BINARY_CLASSIFICATION, MLTaskType.MULTICLASS_CLASSIFICATION):
        if y.dtype == "object" or str(y.dtype) == "category":
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y.astype(str)), name=y.name)
            meta["target_encoder"] = le
            meta["target_classes"] = list(le.classes_)
        else:
            # Convert to int if needed
            y = y.astype(int)
    elif task_type == MLTaskType.REGRESSION:
        y = pd.to_numeric(y, errors="coerce").fillna(y.median())
    return y, meta


def _select_features(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: MLTaskType,
    max_features: int = 100,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Variance threshold → correlation pruning → optional tree-based selection.
    """
    # Handle NaN/inf
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # Variance threshold
    try:
        vt = VarianceThreshold(threshold=0.01)
        X_arr = vt.fit_transform(X)
        surviving = [X.columns[i] for i in range(len(X.columns)) if vt.get_support()[i]]
        X = pd.DataFrame(X_arr, columns=surviving, index=X.index)
    except Exception:
        pass

    # Drop highly correlated features (keep first)
    if len(X.columns) > 1:
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [
            col for col in upper.columns
            if any(upper[col] > settings.CORRELATION_THRESHOLD)
        ]
        if to_drop:
            X = X.drop(columns=to_drop)
            logger.debug("Dropped correlated features", count=len(to_drop))

    # Tree-based selection for large feature sets
    if len(X.columns) > max_features:
        try:
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
            if task_type == MLTaskType.REGRESSION:
                est = ExtraTreesRegressor(n_estimators=50, random_state=settings.RANDOM_STATE)
            else:
                est = ExtraTreesClassifier(n_estimators=50, random_state=settings.RANDOM_STATE)
            est.fit(X, y)
            selector = SelectFromModel(est, max_features=max_features, prefit=True)
            mask = selector.get_support()
            X = X.loc[:, mask]
            logger.debug("Tree-based feature selection", kept=X.shape[1])
        except Exception as exc:
            logger.warning("Tree-based selection failed", error=str(exc))

    return X, list(X.columns)
