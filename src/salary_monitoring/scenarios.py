import numpy as np
import pandas as pd

from salary_model.data_preparation import SALARY_COLUMN, TARGET_COLUMN, label_high_salary

SENIORITY_MULTIPLIER = 1.5
SENIORITY_EXTRA_YEARS = 3
AI_ADOPTION_SHARES = {"uses_ai": 0.95, "plans_to_use_ai": 0.03, "does_not_use_ai": 0.02}
RETURN_TO_OFFICE_SHARES = {"in_person": 0.70, "hybrid": 0.20, "remote": 0.10}


def resample_category(row_count: int, shares: dict[str, float], generator: np.random.Generator) -> np.ndarray:
    return generator.choice(list(shares), size=row_count, p=list(shares.values()))


def inject_data_drift(batch: pd.DataFrame, seed: int) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    drifted = batch.copy()
    for column in ("work_experience", "years_coding"):
        drifted[column] = drifted[column] * SENIORITY_MULTIPLIER + SENIORITY_EXTRA_YEARS
    drifted["ai_usage"] = resample_category(len(drifted), AI_ADOPTION_SHARES, generator)
    drifted["remote_work"] = resample_category(len(drifted), RETURN_TO_OFFICE_SHARES, generator)
    return drifted


def apply_salary_inflation(batch: pd.DataFrame, cumulative_growth: float, salary_threshold: float) -> pd.DataFrame:
    inflated = batch.copy()
    inflated[SALARY_COLUMN] = inflated[SALARY_COLUMN] * (1 + cumulative_growth)
    inflated[TARGET_COLUMN] = label_high_salary(inflated[SALARY_COLUMN], salary_threshold)
    return inflated
