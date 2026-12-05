PYTHON := .venv/bin/python
export PYTHONPATH := src
export MLFLOW_TRACKING_URI ?= http://localhost:5000

.PHONY: install download-data prepare-data mlflow train register test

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
