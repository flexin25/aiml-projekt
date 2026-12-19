"""Data cleaning and Scikit-learn preprocessing pipeline for Adult Census Income."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: list[str] = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
]

CATEGORICAL_FEATURES: list[str] = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

TARGET_COLUMN = "income"
NEGATIVE_CLASS = "<=50K"
POSITIVE_CLASS = ">50K"


def clean_dataframe(
    df: pd.DataFrame,
    has_target: bool = True,
    drop_duplicates: bool = True,
) -> pd.DataFrame:
    """Clean raw Adult dataset records.

    - Strips leading/trailing whitespace from string columns.
    - Replaces '?' placeholders with NaN so imputers handle all missing values uniformly.
    - Normalizes target labels ('<=50K.' -> '<=50K', '>50K.' -> '>50K').
    - Optionally drops exact duplicate rows.
    """
    cleaned = df.copy()

    string_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        series = cleaned[col].astype("string").str.strip().replace({"?": pd.NA, "": pd.NA})
        cleaned[col] = series.astype("object").where(series.notna(), np.nan)

    if has_target and TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = (
            cleaned[TARGET_COLUMN].astype("string").str.rstrip(".")
        )
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    return cleaned


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features and binary target (1 for '>50K', 0 for '<=50K')."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = (df[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numerical scaling and categorical encoding.

    Fitted exclusively on training data inside a Scikit-learn Pipeline to prevent data leakage.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
