"""Train, evaluate, and save the Logistic Regression income classification pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    NEGATIVE_CLASS,
    POSITIVE_CLASS,
    build_preprocessor,
    clean_dataframe,
    split_features_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "adult.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_model.pkl"


def load_or_fetch_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the local Adult CSV if present, otherwise fetch UCI dataset ID 2."""
    if dataset_path.exists():
        return pd.read_csv(dataset_path)

    from ucimlrepo import fetch_ucirepo

    adult = fetch_ucirepo(id=2)
    df = pd.concat([adult.data.features, adult.data.targets], axis=1)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dataset_path, index=False)
    return df


def build_model_pipeline(
    max_iter: int = 1000,
    C: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Build an end-to-end preprocessing + Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(max_iter=max_iter, C=C, random_state=random_state),
            ),
        ]
    )


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute classification metrics on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=[NEGATIVE_CLASS, POSITIVE_CLASS],
        ),
    }


def train_and_save(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full training workflow, print evaluation metrics, and persist pipeline."""
    raw_df = load_or_fetch_dataset(dataset_path)
    clean_df = clean_dataframe(raw_df, has_target=True, drop_duplicates=True)
    X, y = split_features_target(clean_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    pipeline = build_model_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    print(f"Dataset shape (cleaned): {clean_df.shape}")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-Score : {metrics['f1_score']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print(f"Saved trained pipeline to: {model_path}")

    return metrics


if __name__ == "__main__":
    train_and_save()
