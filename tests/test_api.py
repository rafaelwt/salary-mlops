from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from salary_api.app import create_app
from salary_api.serving_model import ServingModel
from salary_model.data_preparation import CATEGORICAL_FEATURES, FEATURE_COLUMNS
from salary_model.training import build_pipeline, split_reference_dataset
from tests.test_training import build_reference_sample

DEVELOPER_PROFILE = {
    "years_coding": 20,
    "work_experience": 18,
    "country": "Germany",
    "education": "master",
    "remote_work": "remote",
    "org_size": "20_to_99",
    "age": "35_44",
    "ai_usage": "uses_ai",
}


@pytest.fixture(scope="module")
def serving_model() -> ServingModel:
    features_train, _, target_train, _ = split_reference_dataset(build_reference_sample())
    pipeline = build_pipeline(regularization_strength=1.0, l1_ratio=0.0).fit(features_train, target_train)
    return ServingModel(
        pipeline=pipeline,
        name="salary-classifier",
        alias="champion",
        version="2",
        run_id="run-abc",
        salary_threshold_usd=67_666.0,
        metrics={"accuracy": 0.83},
    )


@pytest.fixture
def client(serving_model, monkeypatch) -> Iterator[TestClient]:
    monkeypatch.setenv("POD_NAME", "salary-api-7d9f-x2k4p")
    with TestClient(create_app(lambda: serving_model)) as test_client:
        yield test_client


def test_health_reports_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info_exposes_registry_traceability_and_form_options(client):
    body = client.get("/api/model").json()

    assert body["name"] == "salary-classifier"
    assert body["alias"] == "champion"
    assert body["version"] == "2"
    assert body["run_id"] == "run-abc"
    assert body["salary_threshold_usd"] == 67_666.0
    assert body["metrics"] == {"accuracy": 0.83}
    assert set(body["feature_options"]) == set(CATEGORICAL_FEATURES)
    assert "Germany" in body["feature_options"]["country"]


def test_predict_returns_probability_pod_and_model_version(client):
    response = client.post("/api/predict", json=DEVELOPER_PROFILE)

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["high_salary_probability"] <= 1.0
    assert body["high_salary"] == (body["high_salary_probability"] >= 0.5)
    assert body["served_by_pod"] == "salary-api-7d9f-x2k4p"
    assert body["model"] == {"name": "salary-classifier", "alias": "champion", "version": "2", "run_id": "run-abc"}


def test_predict_explains_contribution_of_every_feature(client):
    body = client.post("/api/predict", json=DEVELOPER_PROFILE).json()

    contributions = body["contributions"]
    assert {item["feature"] for item in contributions} == set(FEATURE_COLUMNS)
    absolute_values = [abs(item["contribution"]) for item in contributions]
    assert absolute_values == sorted(absolute_values, reverse=True)


def test_more_experience_raises_probability_in_learned_direction(client):
    junior = client.post("/api/predict", json={**DEVELOPER_PROFILE, "years_coding": 2, "work_experience": 1}).json()
    senior = client.post("/api/predict", json=DEVELOPER_PROFILE).json()

    assert senior["high_salary_probability"] > junior["high_salary_probability"]


def test_predict_accepts_unseen_category(client):
    response = client.post("/api/predict", json={**DEVELOPER_PROFILE, "country": "Atlantis"})

    assert response.status_code == 200


@pytest.mark.parametrize("invalid_change", [{"work_experience": -1}, {"years_coding": 90}, {"country": ""}])
def test_predict_rejects_invalid_profile(client, invalid_change):
    response = client.post("/api/predict", json={**DEVELOPER_PROFILE, **invalid_change})

    assert response.status_code == 422


def test_predict_rejects_missing_feature(client):
    incomplete_profile = {key: value for key, value in DEVELOPER_PROFILE.items() if key != "age"}

    assert client.post("/api/predict", json=incomplete_profile).status_code == 422


def test_root_serves_web_ui(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert 'src="/static/app.js"' in response.text


@pytest.mark.parametrize(
    ("path", "content_type"),
    [("/static/app.js", "text/javascript"), ("/static/app.css", "text/css")],
)
def test_static_assets_are_served(client, path, content_type):
    response = client.get(path)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)


def test_web_ui_consumes_only_relative_api_paths(client):
    script = client.get("/static/app.js").text

    assert "/api/predict" in script
    assert "/api/model" in script
    for hardcoded_host in ("localhost", "127.0.0.1", ":5000", ":8000", ":30080"):
        assert hardcoded_host not in script


def test_predict_closes_connection_so_kubernetes_balances_each_request(client):
    response = client.post("/api/predict", json=DEVELOPER_PROFILE)

    assert response.headers["connection"] == "close"
