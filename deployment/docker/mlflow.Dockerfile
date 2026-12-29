# Image of the MLflow tracking server (SQLite metadata + artefacts in a volume).
FROM python:3.13-slim
RUN pip install --no-cache-dir mlflow==3.19.0
WORKDIR /mlflow
EXPOSE 5000
CMD ["mlflow", "server", "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/mlartifacts", "--host", "0.0.0.0", "--port", "5000"]
