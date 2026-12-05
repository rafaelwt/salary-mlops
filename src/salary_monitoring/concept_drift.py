import pandas as pd
from sklearn.pipeline import Pipeline

from salary_model.data_preparation import FEATURE_COLUMNS, TARGET_COLUMN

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
