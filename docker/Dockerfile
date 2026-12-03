# Production image for the Churn Scoring API
FROM python:3.12-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps (pinned to the artifact-training environment)
COPY docker/requirements-api.txt /tmp/requirements-api.txt
RUN pip install --no-cache-dir -r /tmp/requirements-api.txt

# Copy the application code and model artifacts
# Build from the repository root:
#   docker build -f docker/Dockerfile -t churn-api .
COPY src/ /app/src/
COPY models/ /app/models/
COPY data/processed/feature_names.json /app/data/processed/feature_names.json
COPY data/artifacts/preprocessing_pipeline.joblib /app/data/artifacts/preprocessing_pipeline.joblib

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
