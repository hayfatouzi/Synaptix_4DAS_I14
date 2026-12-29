"""MLflow tracking and Model Registry for the 18 deployed models (Atelier 5).

One run per dataset in the experiment "synaptix-dso3":
    params    members and hyperparameters of the model retained in step 3.3, threshold, sizes of the sets
    tags      dataset, disease, clinical status of step 3.8, git commit of the code
    model     the DeployedModel, registered as "synaptix_<key>" (one registered model per dataset)
    metrics   the seven measures + sensitivity / specificity on the held-out test set
    artifact  confusion.json

Promotion rule (alias @champion), applied by promote():
    · blocked dataset (D6, D15)  → never champion; the version is tagged status=blocked;
    · otherwise the new version becomes champion only if its test balanced accuracy is >= the champion's AND its
      sensitivity is not lower (a new model must not miss more patients). Else it is tagged as @challenger.

The tracking server is the one of the course:  mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
"""

from __future__ import annotations

import json
import os

# subprocess is only used to read the git commit hash (fixed command, no user input)
import subprocess  # nosec B404
import tempfile
import urllib.request
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

import model_pipeline as mp

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no usage statistics sent outside
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "synaptix-dso3"


def server_up(timeout: float = 3.0) -> bool:
    """True when the tracking server answers on /health (the train flow then registers the models)."""
    if not TRACKING_URI.startswith(("http://", "https://")):
        return True  # local file or sqlite store: nothing to reach
    try:
        # the scheme was checked above: http(s) only, never file://
        with urllib.request.urlopen(f"{TRACKING_URI}/health", timeout=timeout) as answer:  # nosec B310
            return answer.status == 200
    except OSError:
        return False


def registered_name(key: str) -> str:
    return f"synaptix_{key}"


def git_commit() -> str:
    try:
        out = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=mp.ROOT, timeout=10
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def setup():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)


def flat_params(card: dict) -> dict:
    params = {
        "model": card["model"],
        "threshold": card["threshold"],
        "n_train": card["n_train"],
        "n_test": card["n_test"],
        "n_predictors": len(card["features"]),
    }
    for i, member in enumerate(card["members"]):
        params[f"member{i}"] = member["name"]
        for k, v in member["params"].items():
            params[f"member{i}.{k}"] = v
    return params


def log_training(key: str, model: mp.DeployedModel, X_train) -> str:
    """Training task: params, tags and the model (registered). Returns the run_id for the evaluation task."""
    setup()
    card = mp.dataset_card(key)
    with mlflow.start_run(run_name=f"{key}-{card['model']}") as run:
        mlflow.log_params(flat_params(card))
        mlflow.set_tags(
            {
                "dataset": key,
                "disease": card["disease"],
                "status": card["status"]["code"],
                "git_commit": git_commit(),
                "source": "notebook DSO3 step 3.3",
            }
        )
        mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=registered_name(key),
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )
    return run.info.run_id


def log_evaluation(run_id: str, result: dict) -> None:
    """Evaluation task: reopens the training run and adds the test metrics + the confusion counts."""
    setup()
    with mlflow.start_run(run_id=run_id):
        metrics = {k.replace(" ", "_").lower(): v for k, v in result["measures"].items() if v == v}  # drop NaN
        metrics.update(sensitivity=result["sensitivity"], specificity=result["specificity"])
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "confusion.json"
            path.write_text(json.dumps(result["confusion"]), encoding="utf-8")
            mlflow.log_artifact(str(path))


def version_of_run(client: MlflowClient, key: str, run_id: str):
    versions = client.search_model_versions(f"name='{registered_name(key)}'")
    return next(v for v in versions if v.run_id == run_id)


def promote(key: str, run_id: str) -> str:
    """Apply the promotion rule. Returns 'champion', 'challenger' or 'blocked'."""
    setup()
    client, name = MlflowClient(), registered_name(key)
    version = version_of_run(client, key, run_id)
    card = mp.dataset_card(key)
    if not card["status"]["deployable"]:
        client.set_model_version_tag(name, version.version, "status", "blocked")
        client.set_model_version_tag(name, version.version, "reason", card["status"]["verdict"])
        try:
            client.delete_registered_model_alias(name, "champion")
        except mlflow.exceptions.MlflowException:
            pass
        return "blocked"
    new = client.get_run(run_id).data.metrics
    try:
        champion = client.get_model_version_by_alias(name, "champion")
        old = client.get_run(champion.run_id).data.metrics
        better = (new["balanced_accuracy"] >= old["balanced_accuracy"]) and (new["sensitivity"] >= old["sensitivity"])
    except mlflow.exceptions.MlflowException:  # no champion yet: the first deployable version becomes champion
        better = True
    alias = "champion" if better else "challenger"
    client.set_registered_model_alias(name, alias, version.version)
    client.set_model_version_tag(name, version.version, "status", card["status"]["code"])
    return alias


def load_champion(key: str):
    """Model used by the API when MODEL_SOURCE=mlflow."""
    setup()
    return mlflow.sklearn.load_model(f"models:/{registered_name(key)}@champion")


def track_all(keys=None) -> dict:
    """18 runs: train → log → evaluate → promote (used by the Prefect flow 'train' and by make mlflow)."""
    decisions = {}
    for key in keys or mp.all_keys():
        X_train, y_train, X_test, y_test = mp.prepare_data(key)
        model = mp.train_model(key, X_train, y_train)
        mp.save_model(model, key)
        run_id = log_training(key, model, X_train)
        log_evaluation(run_id, mp.evaluate_model(model, X_test, y_test))
        decisions[key] = promote(key, run_id)
        print(f"✔ {key:<4} run {run_id[:8]} → {decisions[key]}")
    return decisions


if __name__ == "__main__":
    track_all()
