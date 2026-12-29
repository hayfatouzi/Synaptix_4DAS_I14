# Synaptix deployment — every command of the test guide (GUIDE_TEST.md). Run from the deployment/ folder.
PY ?= python
CODE = model_pipeline.py main.py pipeline_prefect.py deploiement_prefect.py app.py streamlit_app.py \
       mlflow_tracking.py monitoring.py webhook_receiver.py

.PHONY: install format format-check lint security test check train evaluate api ui mlflow mlflow-register \
        prefect-server prefect-deploy webhook predict-demo drift docker-build docker-up docker-down clean

install:            ## dependencies of the whole project
	$(PY) -m pip install -r requirements.txt

format:             ## rewrite the code with Black
	$(PY) -m black $(CODE) tests

format-check:       ## guardian 1: formatting
	$(PY) -m black --check $(CODE) tests

lint:               ## guardian 2: quality
	$(PY) -m flake8 $(CODE) tests

security:           ## guardian 3: security
	$(PY) -m bandit -q $(CODE)

test:               ## guardians 4-7: unit tests, data, model quality, API
	$(PY) -m pytest -q tests

check: format-check lint security test

train:              ## prepare + train + evaluate + save the 18 models
	$(PY) main.py --dataset all

evaluate:
	$(PY) main.py --dataset all --step evaluate

api:                ## http://127.0.0.1:8000/docs
	$(PY) -m uvicorn app:app --reload --host 0.0.0.0 --port 8000

ui:                 ## http://localhost:8501 (the API must be running)
	$(PY) -m streamlit run streamlit_app.py

mlflow:             ## tracking server http://127.0.0.1:5000
	mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000

mlflow-register:    ## 18 runs + registry + @champion (the MLflow server must be running)
	$(PY) mlflow_tracking.py

prefect-server:
	prefect server start

prefect-deploy:     ## worker with the schedules (all 2h, train Monday 3h, predict hourly, Africa/Tunis)
	prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
	$(PY) deploiement_prefect.py

webhook:            ## GitHub webhook receiver on :8001 (then: ngrok http 8001)
	$(PY) -m uvicorn webhook_receiver:app --host 127.0.0.1 --port 8001

predict-demo:       ## drop 20 test patients of D18 in incoming/ and run the predict flow
	$(PY) pipeline_prefect.py --flow predict --demo D18

drift:
	$(PY) monitoring.py --dataset all

docker-build:
	docker compose build

docker-up:          ## API :8000, interface :8501, MLflow :5000
	docker compose up -d

docker-down:
	docker compose down

clean:
	rm -rf models logs outputs incoming .pytest_cache __pycache__ tests/__pycache__
