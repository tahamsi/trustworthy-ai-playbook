"""Fairness metric helpers using fairlearn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate
from fairlearn.metrics import (
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)
from sklearn.metrics import accuracy_score


@dataclass
class FairnessReport:
    """Container for fairness metric results."""

    overall: Dict[str, float]
    by_group: pd.DataFrame


def compute_fairness_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    sensitive_features: pd.Series,
) -> FairnessReport:
    """Compute overall and group fairness metrics."""

    metrics = {
        "accuracy": accuracy_score,
        "selection_rate": selection_rate,
    }

    metric_frame = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )

    overall = {
        "demographic_parity_difference": demographic_parity_difference(
            y_true, y_pred, sensitive_features=sensitive_features
        ),
        "demographic_parity_ratio": demographic_parity_ratio(
            y_true, y_pred, sensitive_features=sensitive_features
        ),
        "equalized_odds_difference": equalized_odds_difference(
            y_true, y_pred, sensitive_features=sensitive_features
        ),
    }

    return FairnessReport(
        overall=overall,
        by_group=metric_frame.by_group,
    )


def plot_group_metrics(by_group: pd.DataFrame, title: str) -> None:
    """Plot group metrics side by side."""

    ax = by_group.plot(kind="bar", figsize=(8, 4))
    ax.set_title(title)
    ax.set_ylabel("Score")
    ax.legend(loc="best")
    plt.tight_layout()
