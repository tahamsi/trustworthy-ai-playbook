"""Explainability utilities using SHAP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


@dataclass
class ShapResults:
    """Container for SHAP values and background data."""

    shap_values: np.ndarray
    feature_names: list[str]
    expected_value: float | np.ndarray
    data: np.ndarray


def compute_shap_values(
    pipeline: Pipeline, X_background: pd.DataFrame, X_explain: pd.DataFrame
) -> ShapResults:
    """Compute SHAP values for a logistic regression pipeline."""

    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    X_background_transformed = preprocess.transform(X_background)
    X_explain_transformed = preprocess.transform(X_explain)

    explainer = shap.LinearExplainer(model, X_background_transformed, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_explain_transformed)

    ohe = preprocess.named_transformers_["cat"]
    cat_features = list(ohe.get_feature_names_out(["gender", "ethnicity"]))
    feature_names = [
        "age",
        "income",
        "credit_score",
        "debt_ratio",
        "prior_defaults",
    ] + cat_features

    return ShapResults(
        shap_values=shap_values,
        feature_names=feature_names,
        expected_value=explainer.expected_value,
        data=X_explain_transformed,
    )


def compute_shap_values_with_features(
    pipeline: Pipeline,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> ShapResults:
    """Compute SHAP values when using custom feature lists."""

    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    X_background_transformed = preprocess.transform(X_background)
    X_explain_transformed = preprocess.transform(X_explain)

    explainer = shap.LinearExplainer(
        model, X_background_transformed, feature_perturbation="interventional"
    )
    shap_values = explainer.shap_values(X_explain_transformed)

    ohe = preprocess.named_transformers_["cat"]
    cat_features = list(ohe.get_feature_names_out(categorical_features))
    feature_names = numeric_features + cat_features

    return ShapResults(
        shap_values=shap_values,
        feature_names=feature_names,
        expected_value=explainer.expected_value,
        data=X_explain_transformed,
    )
