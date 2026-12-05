FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=10 \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=3 \
    MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=1 \
    MODEL_NAME=salary-classifier \
    MODEL_ALIAS=champion

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

RUN useradd --create-home --uid 1000 appuser
COPY src/salary_model/__init__.py src/salary_model/config.py src/salary_model/data_preparation.py src/salary_model/
COPY src/salary_api/ src/salary_api/
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "salary_api.app:app", "--host", "0.0.0.0", "--port", "8000"]
