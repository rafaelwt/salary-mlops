import numpy as np
import pandas as pd
import pytest

from salary_model import config
from salary_model.data_preparation import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from salary_model.training import split_reference_dataset
from salary_monitoring.data_drift import (
    DriftStatus,
    detect_data_drift,
    kolmogorov_smirnov_drift,
    population_stability_index,
)
from salary_monitoring.scenarios import inject_data_drift


@pytest.fixture(scope="module")
def reference_split():
    reference = pd.read_csv(config.REFERENCE_DATASET)
    features_train, features_test, _, _ = split_reference_dataset(reference)
    return features_train, features_test


def test_population_stability_index_is_zero_for_identical_distributions():
    categories = pd.Series(["a", "b", "b", "c"] * 50)

    assert population_stability_index(categories, categories) == pytest.approx(0.0)


def test_population_stability_index_grows_with_distribution_shift():
    reference = pd.Series(["a"] * 50 + ["b"] * 50)
    mild_shift = pd.Series(["a"] * 60 + ["b"] * 40)
    strong_shift = pd.Series(["a"] * 90 + ["b"] * 10)

    assert population_stability_index(reference, mild_shift) < population_stability_index(reference, strong_shift)
    assert population_stability_index(reference, strong_shift) > 0.25


def test_population_stability_index_handles_category_missing_from_reference():
    reference = pd.Series(["a"] * 100)
    current = pd.Series(["a"] * 80 + ["new"] * 20)

    assert np.isfinite(population_stability_index(reference, current))


def test_kolmogorov_smirnov_flags_only_shifted_numeric_feature():
    generator = np.random.default_rng(0)
    reference = pd.Series(generator.normal(10, 3, 5_000))
    same_origin = pd.Series(generator.normal(10, 3, 5_000))
    shifted = pd.Series(generator.normal(13, 3, 5_000))

    assert kolmogorov_smirnov_drift("years", reference, same_origin).status is DriftStatus.GREEN
    assert kolmogorov_smirnov_drift("years", reference, shifted).status is DriftStatus.RED


def test_same_origin_data_passes_drift_gate(reference_split):
    features_train, features_test = reference_split

    report = detect_data_drift(features_train, features_test)

    assert report.status is DriftStatus.GREEN
    assert [result.feature for result in report.results] == FEATURE_COLUMNS


def test_injected_drift_fails_drift_gate(reference_split):
    features_train, features_test = reference_split
    drifted_batch = inject_data_drift(features_test, seed=config.RANDOM_SEED)

    report = detect_data_drift(features_train, drifted_batch)

    assert report.status is DriftStatus.RED
    red_features = {result.feature for result in report.results if result.status is DriftStatus.RED}
    assert {"work_experience", "years_coding", "ai_usage", "remote_work"} <= red_features


def test_drift_report_uses_ks_for_numeric_and_psi_for_categorical(reference_split):
    features_train, features_test = reference_split

    report = detect_data_drift(features_train, features_test)

    methods = {result.feature: result.method for result in report.results}
    assert all(methods[feature] == "kolmogorov_smirnov" for feature in NUMERIC_FEATURES)
    assert all(methods[feature] == "population_stability_index" for feature in CATEGORICAL_FEATURES)


def test_inject_data_drift_keeps_original_batch_untouched(reference_split):
    _, features_test = reference_split
    original = features_test.copy()

    inject_data_drift(features_test, seed=0)

    pd.testing.assert_frame_equal(features_test, original)
