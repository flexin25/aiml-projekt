"""Load the saved Logistic Regression pipeline and generate income predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NEGATIVE_CLASS,
    NUMERIC_FEATURES,
    POSITIVE_CLASS,
    clean_dataframe,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_model.pkl"


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a persisted Scikit-learn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. Run 'python -m src.train' first."
        )
    return joblib.load(model_path)


def predict_income(
    records: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> list[dict[str, Any]]:
    """Predict income class ('<=50K' or '>50K') and positive probability for input records."""
    if isinstance(records, dict):
        input_df = pd.DataFrame([records])
    elif isinstance(records, list):
        input_df = pd.DataFrame(records)
    elif isinstance(records, pd.DataFrame):
        input_df = records.copy()
    else:
        raise TypeError("records must be a dict, list of dicts, or pandas DataFrame.")

    required_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    missing_cols = [col for col in required_cols if col not in input_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")

    cleaned = clean_dataframe(input_df[required_cols], has_target=False, drop_duplicates=False)
    pipeline = load_model(model_path)

    pred_classes = pipeline.predict(cleaned)
    pred_probs = pipeline.predict_proba(cleaned)[:, 1]

    results: list[dict[str, Any]] = []
    for label, prob in zip(pred_classes, pred_probs):
        results.append(
            {
                "prediction": POSITIVE_CLASS if int(label) == 1 else NEGATIVE_CLASS,
                "probability_gt_50k": round(float(prob), 4),
            }
        )
    return results


if __name__ == "__main__":
    sample_records = [
        {
            "age": 39,
            "workclass": "State-gov",
            "fnlwgt": 77516,
            "education": "Bachelors",
            "education-num": 13,
            "marital-status": "Never-married",
            "occupation": "Adm-clerical",
            "relationship": "Not-in-family",
            "race": "White",
            "sex": "Male",
            "capital-gain": 2174,
            "capital-loss": 0,
            "hours-per-week": 40,
            "native-country": "United-States",
        },
        {
            "age": 48,
            "workclass": "Private",
            "fnlwgt": 160000,
            "education": "Masters",
            "education-num": 14,
            "marital-status": "Married-civ-spouse",
            "occupation": "Exec-managerial",
            "relationship": "Husband",
            "race": "White",
            "sex": "Male",
            "capital-gain": 15024,
            "capital-loss": 0,
            "hours-per-week": 55,
            "native-country": "United-States",
        },
    ]

    predictions = predict_income(sample_records)
    for idx, result in enumerate(predictions, start=1):
        print(
            f"Sample {idx}: Income {result['prediction']} "
            f"(P(>50K) = {result['probability_gt_50k']:.4f})"
        )
