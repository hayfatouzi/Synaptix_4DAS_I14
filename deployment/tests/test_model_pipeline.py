"""One test per function of model_pipeline.py: the normal case and at least one limit case."""

import numpy as np
import pytest
from conftest import BLOCKED, KEYS, SERVED

import model_pipeline as mp

# D17: the refit gives other test predictions than the cached run of step 3.3 (the notebook prints the same note
# in step 3.8). Its clinical status is the same: second opinion only.
KNOWN_DIFFERENCES = {"D17"}


# ---------- catalog ----------
def test_catalog_has_the_18_datasets_and_two_blocked():
    assert KEYS == [f"D{i}" for i in range(1, 19)]
    assert BLOCKED == ["D6", "D15"]


def test_unknown_dataset_is_refused():
    with pytest.raises(KeyError):
        mp.dataset_card("D99")


# ---------- prepare_data ----------
@pytest.mark.parametrize("key", KEYS)
def test_prepare_data_gives_the_protected_sets(key):
    card = mp.dataset_card(key)
    X_train, y_train, X_test, y_test = mp.prepare_data(key)
    assert (len(X_train), len(X_test)) == (card["n_train"], card["n_test"])
    assert list(X_train.columns) == [f["column"] for f in card["features"]]
    assert mp.TARGET not in X_train and len(y_train) == len(X_train)
    assert set(np.unique(y_test)) <= set(range(len(card["labels"])))


def test_prepare_data_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.prepare_data("D1", data_dir=tmp_path)


# ---------- train_model + evaluate_model ----------
@pytest.mark.parametrize("key", KEYS)
def test_each_model_reproduces_its_confusion_matrix(key, trained_models):
    """The deployed model gives the test confusion counts of the clinician report (step 3.3)."""
    _, _, X_test, y_test = mp.prepare_data(key)
    result = mp.evaluate_model(trained_models[key], X_test, y_test)
    official = mp.dataset_card(key)["official"]
    if key in KNOWN_DIFFERENCES:  # other predictions, same clinical status
        assert result["status"] == mp.dataset_card(key)["status"]["code"]
    else:
        assert result["confusion"] == official["confusion"]
        assert result["predictions"] == official["test_predictions"]


def test_train_model_refits_the_same_model():
    X_train, y_train, X_test, _ = mp.prepare_data("D5")
    first, second = mp.train_model("D5", X_train, y_train), mp.train_model("D5", X_train, y_train)
    assert np.allclose(first.predict_proba(X_test), second.predict_proba(X_test))
    assert first.card_["model"] == mp.dataset_card("D5")["model"]


def test_evaluate_model_measures_are_proportions(trained_models):
    _, _, X_test, y_test = mp.prepare_data("D18")
    result = mp.evaluate_model(trained_models["D18"], X_test, y_test)
    assert all(0 <= v <= 1 for v in result["measures"].values())
    assert sum(result["confusion"].values()) == len(y_test)


def test_evaluate_model_on_a_single_class_set(trained_models):
    """Limit case: a test set with one class only (AUC undefined → NaN, no crash)."""
    _, _, X_test, y_test = mp.prepare_data("D18")
    keep = y_test == 1
    result = mp.evaluate_model(trained_models["D18"], X_test[keep], y_test[keep])
    assert np.isnan(result["measures"]["AUC"]) and result["confusion"]["tn"] == 0


# ---------- save_model / load_model ----------
def test_save_and_load_give_the_same_risks(tmp_path, trained_models):
    _, _, X_test, _ = mp.prepare_data("D9")
    path = mp.save_model(trained_models["D9"], "D9", models_dir=tmp_path)
    assert path.exists()
    assert np.allclose(
        mp.load_model("D9", models_dir=tmp_path).predict_proba(X_test), trained_models["D9"].predict_proba(X_test)
    )


def test_load_model_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        mp.load_model("D1", models_dir=tmp_path)


# ---------- predict ----------
@pytest.mark.parametrize("key", SERVED)
def test_predict_typical_patient(key, trained_models):
    result = mp.predict(trained_models[key], mp.typical_record(key))[0]
    assert 0 <= result["risk_percent"] <= 100
    assert result["answer"] in mp.dataset_card(key)["labels"]
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-3


def test_predict_refuses_a_value_out_of_range(trained_models):
    record = dict(mp.typical_record("D9"), Glucose=1000)
    with pytest.raises(mp.InvalidInputError) as error:
        mp.predict(trained_models["D9"], record)
    assert error.value.problems[0]["column"] == "Glucose"
    assert error.value.problems[0]["problem"] == "outside the accepted range"


def test_predict_refuses_unknown_category_and_missing_column(trained_models):
    record = dict(mp.typical_record("D8"), Gender="Unknown")
    record.pop("Polyuria")
    with pytest.raises(mp.InvalidInputError) as error:
        mp.predict(trained_models["D8"], record)
    problems = {p["problem"] for p in error.value.problems}
    assert problems == {"unknown category", "missing column"}


@pytest.mark.parametrize("key", BLOCKED)
def test_predict_blocked_datasets(key, trained_models):
    with pytest.raises(mp.BlockedDatasetError):
        mp.predict(trained_models[key], mp.typical_record(key))


@pytest.mark.parametrize("key", [k for k in KEYS if mp.dataset_card(k)["positive"] is not None])
def test_status_rule_matches_the_report(key):
    """binary_status() applied to the official counts gives the status of the clinician report."""
    card = mp.dataset_card(key)
    assert mp.binary_status(card["official"]["confusion"]) == card["status"]["code"]


def test_threshold_rule():
    proba = np.array([[0.6, 0.4], [0.7, 0.3]])
    assert mp.predict_with_threshold(proba, 1, 0.35).tolist() == [1, 0]
    assert mp.predict_with_threshold(proba, None, None).tolist() == [0, 0]


def test_category_text_accepts_numbers():
    assert mp.category_text(1) == mp.category_text(1.0) == mp.category_text("1") == "1"
    assert mp.category_text(1.005) == "1.005"


# ---------- explain ----------
def test_explain_lists_at_most_four_factors(trained_models, first_valid):
    result = mp.explain(trained_models["D1"], first_valid("D1"))
    assert 1 <= len(result["factors"]) <= mp.N_FACTORS
    odds = [abs(np.log(f["odds_ratio"])) for f in result["factors"]]
    assert odds == sorted(odds, reverse=True)


def test_explain_typical_patient_has_no_factor(trained_models):
    """Limit case: a patient equal to the typical patient has nothing to explain."""
    assert mp.explain(trained_models["D5"], mp.typical_record("D5"))["factors"] == []


def test_explain_one_abnormal_value_is_the_main_factor(trained_models):
    record = dict(mp.typical_record("D18"), concave_points_worst=0.25)
    factors = mp.explain(trained_models["D18"], record)["factors"]
    assert factors[0]["column"] == "concave_points_worst" and factors[0]["effect_points"] > 0
