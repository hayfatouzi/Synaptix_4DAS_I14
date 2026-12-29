"""Prefect pipeline of the deployment (Atelier 3): tasks + flows.  Run: python pipeline_prefect.py --flow <name>

Flows
    install    install the dependencies of requirements.txt
    code       git pull + format (Black) + quality (Flake8) + security (Bandit) + unit tests (Pytest)
    prepare    read the protected train/test sets of the 18 datasets (exported by notebook cell IV.1)
    train      prepare + train + save the 18 models (+ MLflow runs and @champion promotion if the server is up)
    evaluate   load the saved models + evaluate them on the test sets
    predict    predict the CSV files dropped in incoming/<key>/ + drift check of the prediction log
    test       unit tests only
    clean      delete the generated files (models, caches)
    api        start the FastAPI service (uvicorn, port 8000) - stays running, stop with Ctrl+C
    all        git pull + code + prepare + train + save + evaluate (the nightly run)

Option --dataset restricts the data flows to one dataset (default: all 18).
"""

from __future__ import annotations

import argparse
import json
import shutil

# subprocess runs the fixed commands of the pipeline (black, flake8, pytest, uvicorn...), never user input
import subprocess  # nosec B404
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from prefect import flow, task

import model_pipeline as mp
import monitoring

ROOT = mp.ROOT
REPO = ROOT.parent  # the git repository (deployment/ is one of its folders)
# Quality and security steps only look at the code of the deployment (atelier 3: not the whole disk)
CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "deploiement_prefect.py",
    "app.py",
    "streamlit_app.py",
    "mlflow_tracking.py",
    "monitoring.py",
    "webhook_receiver.py",
]
INCOMING, OUTPUTS = ROOT / "incoming", ROOT / "outputs"


def sh(*command: str, check: bool = True) -> str:
    """Run one command of the pipeline from the deployment folder and return its output."""
    done = subprocess.run(list(command), cwd=ROOT, capture_output=True, text=True)  # nosec B603
    print(done.stdout[-3000:] + done.stderr[-3000:])
    if check and done.returncode != 0:
        raise RuntimeError(f"{' '.join(command[:4])} failed (exit {done.returncode})")
    return done.stdout


def python(*args: str, check: bool = True) -> str:
    return sh(sys.executable, *args, check=check)


def keys_of(dataset: str) -> list[str]:
    return mp.all_keys() if dataset == "all" else [dataset]


# ---------- tasks ----------
@task(name="git pull")
def git_pull() -> str:
    if not (REPO / ".git").exists():
        print("No git repository above deployment/: step skipped")
        return "skipped"
    return sh("git", "-C", str(REPO), "pull", "--ff-only")


@task(name="install dependencies")
def install() -> str:
    return python("-m", "pip", "install", "-q", "-r", "requirements.txt")


@task(name="format (black)")
def format_code() -> str:
    return python("-m", "black", "--check", *CODE_FILES, "tests")


@task(name="quality (flake8)")
def quality() -> str:
    return python("-m", "flake8", *CODE_FILES, "tests")


@task(name="security (bandit)")
def security() -> str:
    return python("-m", "bandit", "-q", *CODE_FILES)


@task(name="unit tests (pytest)")
def unit_tests() -> str:
    return python("-m", "pytest", "-q", "tests")


@task(name="prepare data")
def prepare(key: str):
    return mp.prepare_data(key)


@task(name="train model")
def train(key: str, X_train, y_train):
    return mp.train_model(key, X_train, y_train)


@task(name="save model")
def save(model, key: str) -> str:
    return str(mp.save_model(model, key))


@task(name="load model")
def load(key: str):
    return mp.load_model(key)


@task(name="evaluate model")
def evaluate(model, X_test, y_test) -> dict:
    result = mp.evaluate_model(model, X_test, y_test)
    result.pop("predictions")
    print(f"{model.key}: {result['confusion']} · balanced accuracy {result['measures']['Balanced accuracy']:.3f}")
    return result


@task(name="register in MLflow")
def register(key: str, model, X_train, result: dict) -> str:
    import mlflow_tracking

    if not mlflow_tracking.server_up():
        print(f"MLflow server not reachable at {mlflow_tracking.TRACKING_URI}: registration skipped")
        return "skipped"
    run_id = mlflow_tracking.log_training(key, model, X_train)
    mlflow_tracking.log_evaluation(run_id, result)
    return mlflow_tracking.promote(key, run_id)


@task(name="predict incoming files")
def predict_incoming() -> list[dict]:
    """incoming/<key>/*.csv → outputs/<key>/<file>_predictions.csv; rows out of range get the reason instead."""
    done = []
    for path in sorted(INCOMING.glob("D*/*.csv")):
        key = path.parent.name
        if not mp.dataset_card(key)["status"]["deployable"]:
            print(f"{path.name}: {key} is blocked, file left untouched")
            continue
        model, frame = mp.load_model(key), pd.read_csv(path)
        ok = mp.in_range(key, frame)
        out = frame.copy()
        out["risk_percent"], out["answer"], out["refused"] = None, None, None
        if ok.any():
            records = frame[ok].to_dict("records")
            results = mp.predict(model, records)
            for record, result in zip(records, results):
                monitoring.log_prediction(key, record, result, 0.0, "batch")
            out.loc[ok, "risk_percent"] = [r["risk_percent"] for r in results]
            out.loc[ok, "answer"] = [r["answer"] for r in results]
        out.loc[~ok, "refused"] = "value outside the accepted range or unknown category"
        (OUTPUTS / key).mkdir(parents=True, exist_ok=True)
        out.to_csv(OUTPUTS / key / f"{path.stem}_predictions.csv", index=False)
        (path.parent / "done").mkdir(exist_ok=True)
        path.rename(path.parent / "done" / path.name)
        done.append({"file": path.name, "dataset": key, "rows": len(frame), "predicted": int(ok.sum())})
    print(done or "No new file in incoming/")
    return done


@task(name="drift check")
def drift(keys: list[str]) -> list[dict]:
    reports = [monitoring.drift_report(k) for k in keys]
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "drift_report.json").write_text(json.dumps(reports, indent=1), encoding="utf-8")
    for r in reports:
        if r["status"] == "drift":
            print(f"⚠ drift on {r['dataset']}: {', '.join(r['drifted_features'][:5])}")
    return reports


@task(name="clean")
def clean() -> None:
    for folder in ("models", ".pytest_cache", "__pycache__", "tests/__pycache__"):
        shutil.rmtree(ROOT / folder, ignore_errors=True)


@task(name="start API (uvicorn)")
def start_api() -> None:
    # 0.0.0.0: reachable from the Windows browser when the service runs in WSL (Bandit B104, accepted in local dev)
    host = "0.0.0.0"  # nosec B104
    sh(sys.executable, "-m", "uvicorn", "app:app", "--host", host, "--port", "8000")


# ---------- flows ----------
@flow(name="install", log_prints=True)
def flow_install():
    install()


@flow(name="code", log_prints=True)
def flow_code():
    git_pull()
    format_code()
    quality()
    security()
    unit_tests()


@flow(name="prepare", log_prints=True)
def flow_prepare(dataset: str = "all"):
    return {k: [len(part) for part in prepare(k)] for k in keys_of(dataset)}


@flow(name="train", log_prints=True)
def flow_train(dataset: str = "all"):
    decisions = {}
    for key in keys_of(dataset):
        X_train, y_train, X_test, y_test = prepare(key)
        model = train(key, X_train, y_train)
        save(model, key)
        decisions[key] = register(key, model, X_train, evaluate(model, X_test, y_test))
    return decisions


@flow(name="evaluate", log_prints=True)
def flow_evaluate(dataset: str = "all"):
    results = {}
    for key in keys_of(dataset):
        _, _, X_test, y_test = prepare(key)
        results[key] = evaluate(load(key), X_test, y_test)["confusion"]
    return results


@flow(name="predict", log_prints=True)
def flow_predict(dataset: str = "all"):
    predict_incoming()
    return drift(keys_of(dataset))


@flow(name="test", log_prints=True)
def flow_test():
    unit_tests()


@flow(name="clean", log_prints=True)
def flow_clean():
    clean()


@flow(name="api", log_prints=True)
def flow_api():
    start_api()


@flow(name="all", log_prints=True)
def flow_all(dataset: str = "all"):
    flow_code()
    return flow_train(dataset)


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "prepare": flow_prepare,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "test": flow_test,
    "clean": flow_clean,
    "api": flow_api,
    "all": flow_all,
}
DATA_FLOWS = {"prepare", "train", "evaluate", "predict", "all"}


def demo_batch(key: str, n: int = 20) -> Path:
    """Drop n test patients of one dataset in incoming/<key>/ (to try the predict flow).

    The patients are drawn at random, different at each call: always sending the same first rows would repeat the
    same patients in the log, and the drift test would wrongly see a change of population."""
    _, _, X_test, _ = mp.prepare_data(key)
    path = INCOMING / key / f"demo_{datetime.now():%Y%m%d_%H%M%S}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    X_test.sample(n=min(n, len(X_test))).to_csv(path, index=False)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synaptix deployment pipeline (Prefect)")
    parser.add_argument("--flow", required=True, choices=list(FLOWS))
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--demo", metavar="KEY", help="with --flow predict: first drop 20 test patients of KEY")
    args = parser.parse_args(argv)
    if args.demo:
        print(f"demo file: {demo_batch(args.demo)}")
    chosen = FLOWS[args.flow]
    return chosen(dataset=args.dataset) if args.flow in DATA_FLOWS else chosen()


if __name__ == "__main__":
    main()
