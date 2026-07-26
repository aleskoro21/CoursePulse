"""Deterministic training and artifact persistence for the churn model."""

# mypy: disable-error-code=import-untyped

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from coursepulse.modeling.features import FEATURE_COLUMNS, TemporalSplit, split_by_presentation

NUMERIC_FEATURES = [
    "clicks_14d",
    "active_days_14d",
    "content_types_14d",
    "early_average_score",
    "num_of_prev_attempts",
    "studied_credits",
]
CATEGORICAL_FEATURES = [
    "submitted_first_assessment_14d",
    "age_band",
    "highest_education",
    "imd_band",
    "disability",
]
TARGET_COLUMN = "churned"
THRESHOLD = 0.5


@dataclass(frozen=True)
class Coefficient:
    feature: str
    value: float


@dataclass(frozen=True)
class ModelReport:
    roc_auc: float
    precision: float
    recall: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]
    baseline_strategy: str
    baseline_accuracy: float
    threshold: float
    train_presentations: tuple[str, ...]
    test_presentation: str
    train_rows: int
    test_rows: int
    churn_rate_train: float
    churn_rate_test: float
    coefficients: tuple[Coefficient, ...]


def _build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            ),
        ]
    )


def _validate_frame(frame: pd.DataFrame) -> None:
    required = {"code_presentation", TARGET_COLUMN, *FEATURE_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Model frame is missing required columns: {', '.join(missing)}")
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError("Model frame contains missing churn targets")


def _coefficient_summary(model: Pipeline) -> tuple[Coefficient, ...]:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    values = classifier.coef_[0]
    coefficients = [
        Coefficient(feature=str(feature), value=float(value))
        for feature, value in zip(feature_names, values, strict=True)
    ]
    return tuple(sorted(coefficients, key=lambda item: (-abs(item.value), item.feature))[:10])


def _report_for(model: Pipeline, split: TemporalSplit) -> ModelReport:
    train_target = split.train[TARGET_COLUMN].astype(bool)
    test_target = split.test[TARGET_COLUMN].astype(bool)
    test_features = split.test[FEATURE_COLUMNS]
    probabilities = model.predict_proba(test_features)[:, 1]
    predictions = probabilities >= THRESHOLD

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(split.train[FEATURE_COLUMNS], train_target)
    baseline_predictions = baseline.predict(test_features)
    matrix = confusion_matrix(test_target, predictions, labels=[False, True])
    roc_auc = 0.5 if test_target.nunique() < 2 else float(roc_auc_score(test_target, probabilities))

    matrix_rows = tuple(tuple(int(value) for value in row) for row in matrix)
    typed_matrix = cast(tuple[tuple[int, int], tuple[int, int]], matrix_rows)
    return ModelReport(
        roc_auc=roc_auc,
        precision=float(precision_score(test_target, predictions, zero_division=0)),
        recall=float(recall_score(test_target, predictions, zero_division=0)),
        confusion_matrix=typed_matrix,
        baseline_strategy="most_frequent",
        baseline_accuracy=float(accuracy_score(test_target, baseline_predictions)),
        threshold=THRESHOLD,
        train_presentations=split.train_presentations,
        test_presentation=split.test_presentation,
        train_rows=len(split.train),
        test_rows=len(split.test),
        churn_rate_train=float(train_target.mean()),
        churn_rate_test=float(test_target.mean()),
        coefficients=_coefficient_summary(model),
    )


def fit_churn_model(frame: pd.DataFrame) -> tuple[Pipeline, ModelReport]:
    """Fit the fixed logistic pipeline and evaluate it on the latest presentation."""
    _validate_frame(frame)
    split = split_by_presentation(frame)
    train_target = split.train[TARGET_COLUMN].astype(bool)
    if train_target.nunique() < 2:
        raise ValueError("Training presentations must contain both churn classes")

    model = _build_pipeline()
    model.fit(split.train[FEATURE_COLUMNS], train_target)
    return model, _report_for(model, split)


def train_churn_model(frame: pd.DataFrame) -> ModelReport:
    """Train the fixed churn model and return its held-out evaluation report."""
    _, report = fit_churn_model(frame)
    return report


def save_model_artifacts(
    model: Pipeline, report: ModelReport, artifact_dir: Path
) -> tuple[Path, Path]:
    """Stage model outputs in a temporary directory before atomic file promotion."""
    destination = Path(artifact_dir)
    destination.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(tempfile.mkdtemp(prefix=".coursepulse-model-", dir=destination))
    model_path = destination / "churn_model.joblib"
    report_path = destination / "model_report.json"
    try:
        staged_model = temporary_dir / model_path.name
        staged_report = temporary_dir / report_path.name
        joblib.dump(model, staged_model)
        staged_report.write_text(
            json.dumps(asdict(report), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(staged_model, model_path)
        os.replace(staged_report, report_path)
    finally:
        shutil.rmtree(temporary_dir, ignore_errors=True)
    return model_path, report_path
