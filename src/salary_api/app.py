import os
import socket
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from salary_api.explanation import category_options, explain_prediction
from salary_api.serving_model import ServingModel, load_serving_model_from_registry
from salary_model.data_preparation import FEATURE_COLUMNS

MAX_YEARS = 60
HIGH_SALARY_PROBABILITY_CUTOFF = 0.5
STATIC_DIRECTORY = Path(__file__).parent / "static"


class DeveloperProfile(BaseModel):
    years_coding: float = Field(ge=0, le=MAX_YEARS)
    work_experience: float = Field(ge=0, le=MAX_YEARS)
    country: str = Field(min_length=1)
    education: str = Field(min_length=1)
    remote_work: str = Field(min_length=1)
    org_size: str = Field(min_length=1)
    age: str = Field(min_length=1)
    ai_usage: str = Field(min_length=1)


def resolve_pod_name() -> str:
    return os.environ.get("POD_NAME") or socket.gethostname()


def describe_model(serving_model: ServingModel) -> dict:
    return {
        "name": serving_model.name,
        "alias": serving_model.alias,
        "version": serving_model.version,
        "run_id": serving_model.run_id,
    }


def create_app(load_serving_model: Callable[[], ServingModel]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.serving_model = load_serving_model()
        yield

    application = FastAPI(title="Salary classifier API", lifespan=lifespan)

    application.mount("/static", StaticFiles(directory=STATIC_DIRECTORY), name="static")

    def serving_model_of(request: Request) -> ServingModel:
        return request.app.state.serving_model

    @application.get("/", include_in_schema=False)
    def web_ui() -> FileResponse:
        return FileResponse(STATIC_DIRECTORY / "index.html")

    @application.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @application.get("/api/model")
    def model_info(request: Request) -> dict:
        serving_model = serving_model_of(request)
        return {
            **describe_model(serving_model),
            "registry_uri": serving_model.registry_uri,
            "salary_threshold_usd": serving_model.salary_threshold_usd,
            "metrics": serving_model.metrics,
            "feature_options": category_options(serving_model.pipeline),
            "served_by_pod": resolve_pod_name(),
        }

    @application.post("/api/predict")
    def predict(profile: DeveloperProfile, request: Request, response: Response) -> dict:
        response.headers["Connection"] = "close"
        serving_model = serving_model_of(request)
        profile_frame = pd.DataFrame([profile.model_dump()], columns=FEATURE_COLUMNS)
        probability = float(serving_model.pipeline.predict_proba(profile_frame)[0, 1])
        return {
            "high_salary_probability": round(probability, 4),
            "high_salary": probability >= HIGH_SALARY_PROBABILITY_CUTOFF,
            "salary_threshold_usd": serving_model.salary_threshold_usd,
            "contributions": explain_prediction(serving_model.pipeline, profile_frame),
            "served_by_pod": resolve_pod_name(),
            "model": describe_model(serving_model),
        }

    return application


app = create_app(load_serving_model_from_registry)
