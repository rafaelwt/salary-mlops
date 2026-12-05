PYTHON := .venv/bin/python
export PYTHONPATH := src
export MLFLOW_TRACKING_URI ?= http://localhost:5000
IMAGE ?= salary-api:0.1.0
API_PORT ?= 8000

.PHONY: install download-data prepare-data mlflow train register test api docker-build docker-run k8s-deploy k8s-demo

install:
	uv venv --python 3.12 .venv
	uv pip install --python $(PYTHON) -r requirements.txt

download-data:
	./scripts/download_data.sh

prepare-data:
	$(PYTHON) -m salary_model.data_preparation

mlflow:
	./scripts/start_mlflow.sh

train:
	$(PYTHON) -m salary_model.training

register:
	$(PYTHON) -m salary_model.registry

test:
	$(PYTHON) -m pytest

api:
	$(PYTHON) -m uvicorn salary_api.app:app --port $(API_PORT)

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm --network host -e MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) $(IMAGE) \
		uvicorn salary_api.app:app --host 0.0.0.0 --port $(API_PORT)

k8s-deploy:
	minikube image load $(IMAGE)
	kubectl apply -f k8s/namespace.yaml
	kubectl apply -f k8s/
	kubectl -n salary rollout status deployment/salary-api --timeout=300s

k8s-demo:
	mkdir -p docs/evidence
	./scripts/k8s_demo.sh | tee docs/evidence/k8s-demo.log
	$(PYTHON) scripts/render_terminal_evidence.py docs/evidence/k8s-demo.log docs/evidence k8s
