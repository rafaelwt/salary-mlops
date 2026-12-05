from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from salary_model.data_preparation import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES

FAMILY_WISE_SIGNIFICANCE = 0.05
PER_FEATURE_SIGNIFICANCE = FAMILY_WISE_SIGNIFICANCE / len(FEATURE_COLUMNS)
KS_WARNING_DISTANCE = 0.05
KS_ALERT_DISTANCE = 0.10
PSI_WARNING = 0.10
PSI_ALERT = 0.25
MIN_REFERENCE_CATEGORY_SHARE = 0.01
PROPORTION_FLOOR = 1e-4
RARE_CATEGORY = "__rare__"


class DriftStatus(Enum):
    GREEN = 0
    YELLOW = 1
    RED = 2


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    method: str
    statistic: float
    p_value: float
    status: DriftStatus


@dataclass(frozen=True)
class DataDriftReport:
    results: list[FeatureDrift]

    @property
    def status(self) -> DriftStatus:
        return max((result.status for result in self.results), key=lambda status: status.value)


def kolmogorov_smirnov_drift(feature: str, reference: pd.Series, current: pd.Series) -> FeatureDrift:
    test = ks_2samp(reference.dropna(), current.dropna())
    is_significant = test.pvalue < PER_FEATURE_SIGNIFICANCE
    if is_significant and test.statistic >= KS_ALERT_DISTANCE:
        status = DriftStatus.RED
    elif is_significant and test.statistic >= KS_WARNING_DISTANCE:
        status = DriftStatus.YELLOW
    else:
        status = DriftStatus.GREEN
    return FeatureDrift(feature, "kolmogorov_smirnov", float(test.statistic), float(test.pvalue), status)


def group_rare_categories(reference: pd.Series, current: pd.Series) -> tuple[pd.Series, pd.Series]:
    reference_shares = reference.value_counts(normalize=True)
    frequent_categories = set(reference_shares[reference_shares >= MIN_REFERENCE_CATEGORY_SHARE].index)

    def keep_frequent(values: pd.Series) -> pd.Series:
        return values.where(values.isin(frequent_categories), RARE_CATEGORY)

    return keep_frequent(reference), keep_frequent(current)


def category_proportions(values: pd.Series, categories: list[str]) -> pd.Series:
    return values.value_counts(normalize=True).reindex(categories, fill_value=0.0).clip(lower=PROPORTION_FLOOR)


def population_stability_index(reference: pd.Series, current: pd.Series) -> float:
    categories = sorted(set(reference.unique()) | set(current.unique()))
    expected = category_proportions(reference, categories)
    actual = category_proportions(current, categories)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def chi_square_p_value(reference: pd.Series, current: pd.Series) -> float:
    contingency = pd.crosstab(
        pd.concat([reference, current], ignore_index=True),
        np.repeat(["reference", "current"], [len(reference), len(current)]),
    )
    if contingency.shape[0] < 2:
        return 1.0
    return float(chi2_contingency(contingency)[1])


def population_stability_drift(feature: str, reference: pd.Series, current: pd.Series) -> FeatureDrift:
    grouped_reference, grouped_current = group_rare_categories(reference, current)
    index = population_stability_index(grouped_reference, grouped_current)
    if index >= PSI_ALERT:
        status = DriftStatus.RED
    elif index >= PSI_WARNING:
        status = DriftStatus.YELLOW
    else:
        status = DriftStatus.GREEN
    p_value = chi_square_p_value(grouped_reference, grouped_current)
    return FeatureDrift(feature, "population_stability_index", index, p_value, status)


def detect_data_drift(reference: pd.DataFrame, current: pd.DataFrame) -> DataDriftReport:
    results = []
    for feature in FEATURE_COLUMNS:
        if feature in NUMERIC_FEATURES:
            results.append(kolmogorov_smirnov_drift(feature, reference[feature], current[feature]))
        elif feature in CATEGORICAL_FEATURES:
            results.append(population_stability_drift(feature, reference[feature], current[feature]))
    return DataDriftReport(results)
