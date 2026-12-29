# Image of the API: Python + the libraries of the models + the code, data and catalog of the deployment.
FROM python:3.13-slim

WORKDIR /app
# dependencies first: this layer stays in the cache as long as requirements-api.txt does not change
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY model_pipeline.py monitoring.py mlflow_tracking.py app.py main.py catalog.json ./
COPY data ./data
COPY reports ./reports
# the 18 models are trained INSIDE the image: same libraries at training and at serving time
RUN python main.py --dataset all --step train > /dev/null

# never run the service as root
RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser /app
USER appuser

EXPOSE 8000
# Docker (and compose's depends_on) consider the container healthy only when /health answers
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
