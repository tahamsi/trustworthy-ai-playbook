"""Model training and evaluation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ModelArtifacts:
    """Container for the trained model and preprocessing steps."""

    pipeline: Pipeline
    feature_names: list[str]


def build_pipeline(
    numeric_features: list[str], categorical_features: list[str]
) -> Pipeline:
    """Create a preprocessing + logistic regression pipeline."""

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = LogisticRegression(max_iter=1000)

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> ModelArtifacts:
    """Train a logistic regression model for the loan dataset."""

    numeric_features = [
        "age",
        "income",
        "credit_score",
        "debt_ratio",
        "prior_defaults",
    ]
    categorical_features = ["gender", "ethnicity"]
    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)

    ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
    cat_features = list(ohe.get_feature_names_out(categorical_features))
    feature_names = numeric_features + cat_features

    return ModelArtifacts(pipeline=pipeline, feature_names=feature_names)


def train_model_with_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> ModelArtifacts:
    """Train a model for a dataset with custom features."""

    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)

    ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
    cat_features = list(ohe.get_feature_names_out(categorical_features))
    feature_names = numeric_features + cat_features

    return ModelArtifacts(pipeline=pipeline, feature_names=feature_names)


def evaluate_model(
    pipeline: Pipeline, X: pd.DataFrame, y_true: pd.Series
) -> Dict[str, float]:
    """Return basic performance metrics."""

    y_pred = pipeline.predict(X)
    y_prob = pipeline.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


def confusion_rates(
    pipeline: Pipeline, X: pd.DataFrame, y_true: pd.Series
) -> Dict[str, float]:
    """Compute confusion matrix derived rates."""

    y_pred = pipeline.predict(X)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "true_positive_rate": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
    }
