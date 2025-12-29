"""Fairness mitigation strategies using fairlearn."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.pipeline import Pipeline


@dataclass
class MitigationResult:
    """Container for mitigated predictions."""

    y_pred: pd.Series
    y_prob: pd.Series | None
    predictor: ThresholdOptimizer


def apply_threshold_optimizer(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sensitive_train: pd.Series,
    X_test: pd.DataFrame,
    sensitive_test: pd.Series,
    constraint: str = "equalized_odds",
) -> MitigationResult:
    """Apply post-processing to enforce a fairness constraint.

    ThresholdOptimizer fits group-specific thresholds while keeping
    the model fixed. It is transparent and easy to explain to SMEs.
    """

    predictor = ThresholdOptimizer(
        estimator=pipeline,
        constraints=constraint,
        predict_method="predict_proba",
        prefit=True,
    )

    predictor.fit(X_train, y_train, sensitive_features=sensitive_train)

    y_pred = predictor.predict(X_test, sensitive_features=sensitive_test)

    return MitigationResult(
        y_pred=pd.Series(y_pred, index=X_test.index),
        y_prob=None,
        predictor=predictor,
    )


def reweighing_sample_weights(
    y: pd.Series, sensitive: pd.Series
) -> pd.Series:
    """Compute simple reweighing weights for demographic parity.

    This reweighing technique upweights under-represented outcome
    groups per sensitive attribute group.
    """

    data = pd.DataFrame({"y": y, "sensitive": sensitive})
    overall = data["y"].value_counts(normalize=True)

    weights = []
    for _, row in data.iterrows():
        group_rate = (
            data[data["sensitive"] == row["sensitive"]]["y"]
            .value_counts(normalize=True)
            .get(row["y"], 0.0)
        )
        if group_rate == 0:
            weights.append(1.0)
        else:
            weights.append(overall[row["y"]] / group_rate)

    return pd.Series(weights, index=y.index)


def apply_reweighing(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weights: pd.Series,
) -> Pipeline:
    """Refit model using reweighing sample weights."""

    pipeline_reweighted = Pipeline(pipeline.steps)
    pipeline_reweighted.fit(X_train, y_train, model__sample_weight=sample_weights)
    return pipeline_reweighted
