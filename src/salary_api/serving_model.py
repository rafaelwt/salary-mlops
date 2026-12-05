import os
from dataclasses import dataclass, field

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

DEFAULT_MODEL_NAME = "salary-classifier"
DEFAULT_MODEL_ALIAS = "champion"


@dataclass(frozen=True)
class ServingModel:
    pipeline: Pipeline
    name: str
    alias: str
    version: str
    run_id: str
    salary_threshold_usd: float
    metrics: dict = field(default_factory=dict)

    @property
    def registry_uri(self) -> str:
        return f"models:/{self.name}@{self.alias}"


def load_serving_model_from_registry() -> ServingModel:
    model_name = os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME)
    model_alias = os.environ.get("MODEL_ALIAS", DEFAULT_MODEL_ALIAS)
    client = MlflowClient()

    model_version = client.get_model_version_by_alias(model_name, model_alias)
    training_run = client.get_run(model_version.run_id)
    pipeline = mlflow.sklearn.load_model(f"models:/{model_name}@{model_alias}")

    return ServingModel(
        pipeline=pipeline,
        name=model_name,
        alias=model_alias,
        version=model_version.version,
        run_id=model_version.run_id,
        salary_threshold_usd=float(training_run.data.params["salary_threshold_usd"]),
        metrics={key: round(value, 4) for key, value in training_run.data.metrics.items()},
    )
