"""Data generation and loading utilities for the loan approval use case."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplit:
    """Container for train/test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    sensitive_train: pd.Series
    sensitive_test: pd.Series


def make_loan_dataset(
    n_samples: int = 5000,
    seed: int = 42,
    bias_strength: float = 0.25,
) -> pd.DataFrame:
    """Create a synthetic loan approval dataset with built-in bias.

    bias_strength controls the gap applied to two sensitive groups
    to simulate historical bias in approvals.
    """

    rng = np.random.default_rng(seed)

    gender = rng.choice(["female", "male"], size=n_samples, p=[0.5, 0.5])
    ethnicity = rng.choice(
        ["group_a", "group_b", "group_c"], size=n_samples, p=[0.5, 0.3, 0.2]
    )

    age = rng.normal(38, 10, size=n_samples).clip(21, 65)
    income = rng.normal(52000, 18000, size=n_samples).clip(18000, 140000)
    credit_score = rng.normal(670, 60, size=n_samples).clip(450, 820)
    debt_ratio = rng.uniform(0.1, 0.7, size=n_samples)
    prior_defaults = rng.poisson(0.3, size=n_samples)

    base_logit = (
        0.03 * (income / 1000)
        + 0.025 * (credit_score - 600)
        - 2.5 * debt_ratio
        - 0.7 * prior_defaults
        + 0.01 * (age - 35)
    )

    bias = np.zeros(n_samples)
    bias += np.where(gender == "female", -bias_strength, 0.0)
    bias += np.where(ethnicity == "group_c", -bias_strength, 0.0)

    approval_logit = base_logit + bias - 2.0
    approval_prob = 1 / (1 + np.exp(-approval_logit))
    approved = rng.binomial(1, approval_prob, size=n_samples)

    data = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "credit_score": credit_score,
            "debt_ratio": debt_ratio,
            "prior_defaults": prior_defaults,
            "gender": gender,
            "ethnicity": ethnicity,
            "approved": approved,
        }
    )

    return data


def make_job_screening_dataset(
    n_samples: int = 4000,
    seed: int = 7,
    bias_strength: float = 0.3,
) -> pd.DataFrame:
    """Create a synthetic job screening dataset with built-in bias."""

    rng = np.random.default_rng(seed)

    name_origin = rng.choice(
        ["local", "international"], size=n_samples, p=[0.65, 0.35]
    )
    gender = rng.choice(["female", "male"], size=n_samples, p=[0.5, 0.5])

    years_experience = rng.normal(5, 3, size=n_samples).clip(0, 20)
    education_level = rng.choice(
        ["high_school", "bachelor", "master", "phd"],
        size=n_samples,
        p=[0.2, 0.45, 0.25, 0.1],
    )
    skills_score = rng.normal(70, 15, size=n_samples).clip(30, 100)
    portfolio_quality = rng.normal(3, 1.2, size=n_samples).clip(1, 5)

    edu_map = {"high_school": 0.0, "bachelor": 0.6, "master": 1.0, "phd": 1.3}
    edu_score = np.vectorize(edu_map.get)(education_level)

    base_logit = (
        0.18 * years_experience
        + 0.04 * (skills_score - 60)
        + 0.5 * edu_score
        + 0.6 * (portfolio_quality - 3)
    )

    bias = np.zeros(n_samples)
    bias += np.where(name_origin == "international", -bias_strength, 0.0)
    bias += np.where(gender == "female", -bias_strength * 0.6, 0.0)

    shortlist_logit = base_logit + bias - 1.0
    shortlist_prob = 1 / (1 + np.exp(-shortlist_logit))
    shortlisted = rng.binomial(1, shortlist_prob, size=n_samples)

    data = pd.DataFrame(
        {
            "years_experience": years_experience,
            "education_level": education_level,
            "skills_score": skills_score,
            "portfolio_quality": portfolio_quality,
            "gender": gender,
            "name_origin": name_origin,
            "shortlisted": shortlisted,
        }
    )

    return data

def train_test_data(
    data: pd.DataFrame,
    sensitive_feature: str = "gender",
    test_size: float = 0.25,
    seed: int = 42,
) -> DatasetSplit:
    """Split loan data into train/test with the approved target."""

    return train_test_data_generic(
        data=data,
        target_column="approved",
        sensitive_feature=sensitive_feature,
        test_size=test_size,
        seed=seed,
    )


def train_test_data_generic(
    data: pd.DataFrame,
    target_column: str,
    sensitive_feature: str,
    test_size: float = 0.25,
    seed: int = 42,
) -> DatasetSplit:
    """Split data into train/test and return features, target, and sensitive attribute."""

    X = data.drop(columns=[target_column])
    y = data[target_column]
    sensitive = data[sensitive_feature]

    X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
        X,
        y,
        sensitive,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        sensitive_train=sens_train,
        sensitive_test=sens_test,
    )
