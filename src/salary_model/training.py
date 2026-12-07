import json
import os

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.sklearn import log_model
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from salary_model import config
from salary_model.data_preparation import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

DEFAULT_TRACKING_URI = "http://localhost:5000"
MIN_CATEGORY_FREQUENCY = 30
MAX_SOLVER_ITERATIONS = 2_000

HYPERPARAMETER_GRID = [
    {"regularization_strength": strength, "l1_ratio": l1_ratio}
    for strength in (0.01, 0.1, 1.0, 10.0)
    for l1_ratio in (0.0, 1.0)
]


def split_reference_dataset(
    reference: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    train_index, test_index = train_test_split(
        reference.index,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=reference[TARGET_COLUMN],
    )
    train, test = reference.loc[train_index], reference.loc[test_index]
    return train[FEATURE_COLUMNS], test[FEATURE_COLUMNS], train[TARGET_COLUMN], test[TARGET_COLUMN]


def build_pipeline(regularization_strength: float, l1_ratio: float) -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=MIN_CATEGORY_FREQUENCY,
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    classifier = LogisticRegression(
        C=regularization_strength,
        l1_ratio=l1_ratio,
        solver="saga",
        max_iter=MAX_SOLVER_ITERATIONS,
        random_state=config.RANDOM_SEED,
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])


def evaluate_classifier(pipeline: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict:
    predicted_labels = pipeline.predict(features)
    high_salary_probability = pipeline.predict_proba(features)[:, 1]
    return {
        "accuracy": accuracy_score(target, predicted_labels),
        "f1": f1_score(target, predicted_labels),
        "precision": precision_score(target, predicted_labels),
        "recall": recall_score(target, predicted_labels),
        "roc_auc": roc_auc_score(target, high_salary_probability),
    }


def describe_regularization(l1_ratio: float) -> str:
    return "l1" if l1_ratio == 1.0 else "l2"


def train_and_log_run(hyperparameters: dict, splits, salary_threshold: float) -> str:
    features_train, features_test, target_train, target_test = splits
    regularization = describe_regularization(hyperparameters["l1_ratio"])
    run_name = f"logreg-{regularization}-C{hyperparameters['regularization_strength']}"

    with mlflow.start_run(run_name=run_name) as run:
        pipeline = build_pipeline(**hyperparameters).fit(features_train, target_train)
        metrics = evaluate_classifier(pipeline, features_test, target_test)

        mlflow.log_params(
            {
                "C": hyperparameters["regularization_strength"],
                "l1_ratio": hyperparameters["l1_ratio"],
                "regularization": regularization,
                "solver": "saga",
                "random_seed": config.RANDOM_SEED,
                "test_size": config.TEST_SIZE,
                "train_rows": len(features_train),
                "test_rows": len(features_test),
                "salary_threshold_usd": salary_threshold,
                "min_category_frequency": MIN_CATEGORY_FREQUENCY,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "algorithm": "logistic_regression",
                "dataset": "stack_overflow_survey_2024",
                "target": "annual salary above 2024 median",
            }
        )
        mlflow.log_artifact(str(config.DATASET_METADATA))
        log_model(
            pipeline,
            name="model",
            signature=infer_signature(features_train, pipeline.predict_proba(features_train)),
            input_example=features_train.head(3),
        )
        print(f"{run_name}: " + ", ".join(f"{key}={value:.4f}" for key, value in metrics.items()))
    return run.info.run_id


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    reference = pd.read_csv(config.REFERENCE_DATASET)
    salary_threshold = json.loads(config.DATASET_METADATA.read_text())["salary_threshold_usd"]
    splits = split_reference_dataset(reference)

    for hyperparameters in HYPERPARAMETER_GRID:
        train_and_log_run(hyperparameters, splits, salary_threshold)


if __name__ == "__main__":
    main()
