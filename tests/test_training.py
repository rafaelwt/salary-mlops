import numpy as np
import pandas as pd

from salary_model.data_preparation import FEATURE_COLUMNS, SALARY_COLUMN, TARGET_COLUMN
from salary_model.training import (
    HYPERPARAMETER_GRID,
    build_pipeline,
    evaluate_classifier,
    split_reference_dataset,
)


def build_reference_sample(rows: int = 400) -> pd.DataFrame:
    generator = np.random.default_rng(0)
    work_experience = generator.uniform(0, 30, rows)
    return pd.DataFrame(
        {
            "years_coding": work_experience + generator.uniform(0, 5, rows),
            "work_experience": work_experience,
            "country": generator.choice(["Germany", "India", "Brazil"], rows),
            "education": generator.choice(["bachelor", "master"], rows),
            "remote_work": generator.choice(["remote", "hybrid", "in_person"], rows),
            "org_size": generator.choice(["under_20", "20_to_99"], rows),
            "age": generator.choice(["25_34", "35_44"], rows),
            "ai_usage": generator.choice(["uses_ai", "does_not_use_ai"], rows),
            SALARY_COLUMN: work_experience * 5_000,
            TARGET_COLUMN: (work_experience > 15).astype(int),
        }
    )


def test_hyperparameter_grid_has_at_least_five_distinct_runs():
    distinct_settings = {tuple(sorted(settings.items())) for settings in HYPERPARAMETER_GRID}

    assert len(distinct_settings) >= 5


def test_split_reference_dataset_is_reproducible_and_stratified():
    reference = build_reference_sample()

    first_split = split_reference_dataset(reference)
    second_split = split_reference_dataset(reference)

    features_train, features_test, target_train, target_test = first_split
    assert features_train.index.equals(second_split[0].index)
    assert list(features_train.columns) == FEATURE_COLUMNS
    assert len(features_test) == 80
    assert abs(target_train.mean() - target_test.mean()) < 0.02


def test_pipeline_learns_signal_and_tolerates_unseen_categories():
    reference = build_reference_sample()
    features_train, features_test, target_train, target_test = split_reference_dataset(reference)
    pipeline = build_pipeline(regularization_strength=1.0, l1_ratio=0.0)

    pipeline.fit(features_train, target_train)
    unseen_country = features_test.head(1).assign(country="Atlantis")

    assert evaluate_classifier(pipeline, features_test, target_test)["accuracy"] > 0.9
    assert pipeline.predict_proba(unseen_country).shape == (1, 2)


def test_evaluate_classifier_reports_bounded_metrics():
    reference = build_reference_sample()
    features_train, features_test, target_train, target_test = split_reference_dataset(reference)
    pipeline = build_pipeline(regularization_strength=0.1, l1_ratio=1.0).fit(features_train, target_train)

    metrics = evaluate_classifier(pipeline, features_test, target_test)

    assert set(metrics) == {"accuracy", "f1", "precision", "recall", "roc_auc"}
    assert all(0.0 <= value <= 1.0 for value in metrics.values())
