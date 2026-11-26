# syntax=docker/dockerfile:1

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Match host UID 1000 so bind-mounted files avoid root ownership on Linux.
RUN useradd --create-home --uid 1000 app

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY config/ ./config/
COPY models/ ./models/
COPY mlflow.db ./mlflow.db
COPY mlruns/ ./mlruns/
COPY docker/ ./docker/

RUN chmod +x docker/*.sh && chown -R app:app /app


FROM base AS mlflow-server

USER root
RUN mkdir -p /mlflow/artifacts && chown -R app:app /mlflow

USER app

EXPOSE 5000

HEALTHCHECK --interval=10s --timeout=5s --start-period=10s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)" || exit 1

ENTRYPOINT ["/bin/bash", "/app/docker/start_mlflow.sh"]


FROM base AS api-service

USER app

EXPOSE 8000

ENV MLFLOW_TRACKING_URI="http://mlflow-server:5000" \
    MODEL_URI="models:/GBFSBikeAvailabilityRegressor/Production" \
    PORT=8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
