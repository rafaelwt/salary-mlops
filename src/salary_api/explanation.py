import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from salary_model.data_preparation import CATEGORICAL_FEATURES, FEATURE_COLUMNS

TRANSFORMER_PREFIXES = ("numeric__", "categorical__")


def original_feature_of(encoded_name: str) -> str:
    for prefix in TRANSFORMER_PREFIXES:
        encoded_name = encoded_name.removeprefix(prefix)
    for feature in sorted(FEATURE_COLUMNS, key=len, reverse=True):
        if encoded_name == feature or encoded_name.startswith(f"{feature}_"):
            return feature
    raise ValueError(f"Cannot map encoded column '{encoded_name}' to a feature")


def explain_prediction(pipeline: Pipeline, profile: pd.DataFrame) -> list[dict]:
    preprocessing = pipeline.named_steps["preprocessing"]
    classifier = pipeline.named_steps["classifier"]

    encoded_profile = preprocessing.transform(profile)
    if hasattr(encoded_profile, "toarray"):
        encoded_profile = encoded_profile.toarray()
    contribution_per_column = np.asarray(encoded_profile)[0] * classifier.coef_[0]

    contribution_per_feature = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    for encoded_name, contribution in zip(preprocessing.get_feature_names_out(), contribution_per_column):
        contribution_per_feature[original_feature_of(encoded_name)] += float(contribution)

    return sorted(
        ({"feature": feature, "contribution": round(value, 4)} for feature, value in contribution_per_feature.items()),
        key=lambda item: abs(item["contribution"]),
        reverse=True,
    )


def category_options(pipeline: Pipeline) -> dict[str, list[str]]:
    encoder = pipeline.named_steps["preprocessing"].named_transformers_["categorical"]
    return {
        feature: sorted(str(category) for category in categories)
        for feature, categories in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }
