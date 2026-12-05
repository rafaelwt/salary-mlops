import os
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient

from salary_model import config
from salary_model.training import DEFAULT_TRACKING_URI


@dataclass(frozen=True)
class RankedRun:
    run_id: str
    score: float


def select_champion_and_challenger(ranked_runs: list[RankedRun]) -> tuple[RankedRun, RankedRun]:
    if len(ranked_runs) < 2:
        raise ValueError("Registry needs at least two runs to register two versions")
    best_first = sorted(ranked_runs, key=lambda ranked_run: ranked_run.score, reverse=True)
    return best_first[0], best_first[1]


def fetch_finished_runs(client: MlflowClient) -> list[RankedRun]:
    experiment = client.get_experiment_by_name(config.EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f"Experiment '{config.EXPERIMENT_NAME}' not found; run training first")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{config.PRIMARY_METRIC} DESC", f"metrics.{config.TIEBREAK_METRIC} DESC"],
    )
    return [RankedRun(run.info.run_id, run.data.metrics[config.PRIMARY_METRIC]) for run in runs]


def register_run(client: MlflowClient, ranked_run: RankedRun) -> str:
    model_version = mlflow.register_model(
        f"runs:/{ranked_run.run_id}/model",
        config.REGISTERED_MODEL_NAME,
        tags={"run_id": ranked_run.run_id, config.PRIMARY_METRIC: f"{ranked_run.score:.4f}"},
    )
    return model_version.version


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()

    champion, challenger = select_champion_and_challenger(fetch_finished_runs(client))
    challenger_version = register_run(client, challenger)
    champion_version = register_run(client, champion)

    client.update_registered_model(
        config.REGISTERED_MODEL_NAME,
        description="Logistic regression that predicts whether a developer earns above the "
        "2024 Stack Overflow survey median salary.",
    )
    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, config.CHALLENGER_ALIAS, challenger_version)
    client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, config.CHAMPION_ALIAS, champion_version)

    print(f"{config.CHALLENGER_ALIAS}: version {challenger_version} (run {challenger.run_id}, "
          f"{config.PRIMARY_METRIC}={challenger.score:.4f})")
    print(f"{config.CHAMPION_ALIAS}: version {champion_version} (run {champion.run_id}, "
          f"{config.PRIMARY_METRIC}={champion.score:.4f})")
    print(f"Serving reference: models:/{config.REGISTERED_MODEL_NAME}@{config.CHAMPION_ALIAS}")


if __name__ == "__main__":
    main()
