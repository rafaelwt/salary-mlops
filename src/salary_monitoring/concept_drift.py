import pandas as pd
from sklearn.pipeline import Pipeline

from salary_model.data_preparation import FEATURE_COLUMNS, SALARY_COLUMN, TARGET_COLUMN, label_high_salary

ACCURACY_TOLERANCE = 0.05
DEGRADED_BATCHES_BEFORE_ALARM = 3


def draw_batches(population: pd.DataFrame, batch_count: int, batch_size: int, seed: int) -> list[pd.DataFrame]:
    return [
        population.sample(n=batch_size, replace=True, random_state=seed + batch_number)
        for batch_number in range(batch_count)
    ]


def evaluate_batch(pipeline: Pipeline, batch: pd.DataFrame) -> dict:
    predicted_labels = pipeline.predict(batch[FEATURE_COLUMNS])
    return {
        "accuracy": float((predicted_labels == batch[TARGET_COLUMN]).mean()),
        "predicted_high_salary_rate": float(predicted_labels.mean()),
        "actual_high_salary_rate": float(batch[TARGET_COLUMN].mean()),
    }


def detect_retraining_alarm(
    accuracies: list[float],
    baseline_accuracy: float,
    tolerance: float = ACCURACY_TOLERANCE,
    patience: int = DEGRADED_BATCHES_BEFORE_ALARM,
) -> int | None:
    alarm_floor = round(baseline_accuracy - tolerance, 6)
    consecutive_degraded = 0
    for batch_number, accuracy in enumerate(accuracies):
        consecutive_degraded = consecutive_degraded + 1 if accuracy < alarm_floor else 0
        if consecutive_degraded == patience:
            return batch_number
    return None


def score_profiles(pipeline: Pipeline, batch: pd.DataFrame, salary_growth: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "high_salary_probability": pipeline.predict_proba(batch[FEATURE_COLUMNS])[:, 1],
            "annual_salary_usd": batch[SALARY_COLUMN].to_numpy() * (1 + salary_growth),
        },
        index=batch.index,
    )


def prediction_is_correct(scored: pd.DataFrame, salary_threshold: float) -> pd.Series:
    predicted_high = scored["high_salary_probability"] >= 0.5
    actual_high = label_high_salary(scored["annual_salary_usd"], salary_threshold) == 1
    return predicted_high == actual_high


def scored_accuracy(scored: pd.DataFrame, salary_threshold: float) -> float:
    return float(prediction_is_correct(scored, salary_threshold).mean())
