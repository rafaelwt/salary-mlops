import pandas as pd

from salary_model import config
from salary_model.training import split_reference_dataset
from salary_monitoring.scenarios import inject_data_drift


def load_reference_and_holdout() -> tuple[pd.DataFrame, pd.DataFrame]:
    reference = pd.read_csv(config.REFERENCE_DATASET)
    features_train, features_test, _, _ = split_reference_dataset(reference)
    return reference.loc[features_train.index], reference.loc[features_test.index]


def load_production() -> pd.DataFrame:
    return pd.read_csv(config.PRODUCTION_DATASET)


def load_named_batch(name: str) -> pd.DataFrame:
    _, holdout = load_reference_and_holdout()
    batches = {
        "same-origin": lambda: holdout,
        "injected": lambda: inject_data_drift(holdout, seed=config.RANDOM_SEED),
        "production-2025": load_production,
    }
    if name in batches:
        return batches[name]()
    return pd.read_csv(name)
