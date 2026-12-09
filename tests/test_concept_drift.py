import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline

from salary_model.data_preparation import FEATURE_COLUMNS, SALARY_COLUMN, TARGET_COLUMN
from salary_monitoring.concept_drift import (
    detect_retraining_alarm,
    draw_batches,
    prediction_is_correct,
    score_profiles,
    scored_accuracy,
)
from salary_monitoring.scenarios import apply_salary_inflation

BASELINE_ACCURACY = 0.83


@pytest.mark.parametrize(
    ("accuracies", "expected_alarm_batch"),
    [
        ([0.83, 0.82, 0.84, 0.83], None),
        ([0.83, 0.70, 0.83, 0.82], None),
        ([0.83, 0.77, 0.76, 0.83, 0.75], None),
        ([0.83, 0.77, 0.76, 0.75, 0.74], 3),
        ([0.77, 0.83, 0.77, 0.76, 0.75], 4),
    ],
)
def test_retraining_alarm_requires_sustained_drop(accuracies, expected_alarm_batch):
    alarm_batch = detect_retraining_alarm(accuracies, BASELINE_ACCURACY, tolerance=0.05, patience=3)

    assert alarm_batch == expected_alarm_batch


def test_drop_exactly_at_tolerance_does_not_count_as_degraded():
    accuracies = [0.78, 0.78, 0.78]

    assert detect_retraining_alarm(accuracies, BASELINE_ACCURACY, tolerance=0.05, patience=3) is None


def test_salary_inflation_changes_labels_but_not_features():
    batch = pd.DataFrame(
        {
            "work_experience": [5.0, 10.0, 20.0],
            SALARY_COLUMN: [60_000.0, 66_000.0, 90_000.0],
            TARGET_COLUMN: [0, 0, 1],
        }
    )

    inflated = apply_salary_inflation(batch, cumulative_growth=0.05, salary_threshold=67_666.0)

    assert inflated["work_experience"].tolist() == batch["work_experience"].tolist()
    assert inflated[TARGET_COLUMN].tolist() == [0, 1, 1]
    assert batch[TARGET_COLUMN].tolist() == [0, 0, 1]


def test_draw_batches_is_reproducible_and_sized():
    population = pd.DataFrame({"value": range(100)})

    first = draw_batches(population, batch_count=4, batch_size=30, seed=7)
    second = draw_batches(population, batch_count=4, batch_size=30, seed=7)

    assert [len(batch) for batch in first] == [30, 30, 30, 30]
    assert all(left.equals(right) for left, right in zip(first, second))


def test_inflation_starts_after_stable_batches_and_compounds():
    from salary_monitoring.drift_report import INFLATION_PER_BATCH, STABLE_BATCHES, cumulative_inflation

    stable_period = [cumulative_inflation(batch_index) for batch_index in range(STABLE_BATCHES)]

    assert stable_period == [0.0] * STABLE_BATCHES
    assert cumulative_inflation(STABLE_BATCHES) == pytest.approx(INFLATION_PER_BATCH)
    assert cumulative_inflation(STABLE_BATCHES + 1) == pytest.approx((1 + INFLATION_PER_BATCH) ** 2 - 1)


class FixedProbabilityClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, probabilities: np.ndarray):
        self.probabilities = probabilities

    def fit(self, features, target):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features):
        assert list(features.columns) == FEATURE_COLUMNS
        return np.column_stack([1 - self.probabilities, self.probabilities])


def fixed_probability_pipeline(probabilities: list[float]) -> Pipeline:
    classifier = FixedProbabilityClassifier(np.array(probabilities))
    return Pipeline([("classifier", classifier)]).fit(scoring_batch()[FEATURE_COLUMNS], [0, 0, 1])


def scoring_batch() -> pd.DataFrame:
    batch = pd.DataFrame({column: [0, 0, 0] for column in FEATURE_COLUMNS})
    batch[SALARY_COLUMN] = [40_000.0, 60_000.0, 90_000.0]
    return batch


def test_scoring_profiles_keeps_model_probability_and_inflates_only_salary():
    pipeline = fixed_probability_pipeline([0.2, 0.4, 0.9])

    baseline = score_profiles(pipeline, scoring_batch())
    inflated = score_profiles(pipeline, scoring_batch(), salary_growth=0.5)

    assert inflated["high_salary_probability"].tolist() == baseline["high_salary_probability"].tolist() == [0.2, 0.4, 0.9]
    assert baseline["annual_salary_usd"].tolist() == [40_000.0, 60_000.0, 90_000.0]
    assert inflated["annual_salary_usd"].tolist() == [60_000.0, 90_000.0, 135_000.0]


def test_scored_accuracy_counts_agreement_between_prediction_and_threshold():
    pipeline = fixed_probability_pipeline([0.2, 0.4, 0.9])

    assert scored_accuracy(score_profiles(pipeline, scoring_batch()), salary_threshold=67_666) == 1.0
    assert scored_accuracy(score_profiles(pipeline, scoring_batch(), salary_growth=0.5), salary_threshold=67_666) == 2 / 3


def test_prediction_is_correct_flags_each_profile_that_crosses_the_threshold():
    pipeline = fixed_probability_pipeline([0.2, 0.4, 0.9])

    baseline = prediction_is_correct(score_profiles(pipeline, scoring_batch()), salary_threshold=67_666)
    inflated = prediction_is_correct(score_profiles(pipeline, scoring_batch(), salary_growth=0.5), salary_threshold=67_666)

    assert baseline.tolist() == [True, True, True]
    assert inflated.tolist() == [True, False, True]
    assert inflated.index.equals(scoring_batch().index)
