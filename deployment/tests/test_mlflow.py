"""MLflow promotion rule, on a local SQLite store (no server needed)."""

import pytest

import model_pipeline as mp

mlflow = pytest.importorskip("mlflow")
import mlflow_tracking as tracking  # noqa: E402


@pytest.fixture
def local_store(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)  # artefacts written in the temporary folder
    return tmp_path


def run_once(key):
    X_train, y_train, X_test, y_test = mp.prepare_data(key)
    model = mp.train_model(key, X_train, y_train)
    run_id = tracking.log_training(key, model, X_train)
    tracking.log_evaluation(run_id, mp.evaluate_model(model, X_test, y_test))
    return tracking.promote(key, run_id)


def test_first_version_becomes_champion_and_same_scores_keep_it(local_store):
    assert run_once("D5") == "champion"
    assert run_once("D5") == "champion"  # same test balanced accuracy and sensitivity: >= rule
    champion = tracking.load_champion("D5")
    assert mp.predict(champion, mp.typical_record("D5"))[0]["dataset"] == "D5"


def test_blocked_dataset_never_becomes_champion(local_store):
    assert run_once("D6") == "blocked"
    with pytest.raises(mlflow.exceptions.MlflowException):
        tracking.load_champion("D6")


def test_flat_params_lists_every_member():
    params = tracking.flat_params(mp.dataset_card("D2"))
    assert params["model"] == "Soft voting (top 3)" and {"member0", "member1", "member2"} <= set(params)
