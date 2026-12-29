"""Prediction log and drift check."""

import numpy as np

import model_pipeline as mp
import monitoring


def log_rows(tmp_path, key, frame):
    model = mp.load_model(key)
    for record in frame.to_dict("records"):
        result = mp.predict(model, record)[0]
        monitoring.log_prediction(key, record, result, 0.01, "test", log_dir=tmp_path)


def test_not_enough_data(tmp_path):
    assert monitoring.drift_report("D9", log_dir=tmp_path)["status"] == "not enough data"


def test_no_drift_on_patients_like_the_training_ones(tmp_path):
    _, _, X_test, _ = mp.prepare_data("D9")
    log_rows(tmp_path, "D9", X_test[mp.in_range("D9", X_test)].head(60))
    report = monitoring.drift_report("D9", log_dir=tmp_path)
    assert report["n_logged"] == 60 and report["status"] == "ok"


def test_drift_detected_when_values_shift(tmp_path):
    _, _, X_test, _ = mp.prepare_data("D9")
    shifted = X_test[mp.in_range("D9", X_test)].head(60).copy()
    for col in ("Glucose", "BMI", "Age"):
        card = next(f for f in mp.dataset_card("D9")["features"] if f["column"] == col)
        shifted[col] = np.clip(shifted[col] * 1.4, card["low"], card["high"])
    log_rows(tmp_path, "D9", shifted)
    report = monitoring.drift_report("D9", log_dir=tmp_path)
    assert report["status"] == "drift" and "Glucose" in report["drifted_features"]


def test_log_line_has_no_patient_identifier(tmp_path):
    record = mp.typical_record("D5")
    entry = monitoring.log_prediction("D5", record, mp.predict(mp.load_model("D5"), record)[0], 0.0, "test", tmp_path)
    assert set(entry) == {
        "@timestamp",
        "event",
        "dataset",
        "model_source",
        "features",
        "risk_percent",
        "answer",
        "flagged",
        "status",
        "latency_ms",
    }
