"""API tests with FastAPI's TestClient (no server needed)."""

import pytest
from conftest import BLOCKED, SERVED
from fastapi.testclient import TestClient

import app as api
import model_pipeline as mp


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    api.monitoring.LOG_DIR = tmp_path_factory.mktemp("logs")
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["models_loaded"] == len(SERVED)
    assert body["blocked"] == BLOCKED and body["missing"] == []


def test_datasets_lists_the_18_tools(client):
    tools = client.get("/datasets").json()
    assert len(tools) == 18
    assert {t["dataset"] for t in tools if not t["served"]} == set(BLOCKED)


def test_dataset_card_and_unknown_dataset(client):
    card = client.get("/datasets/D5").json()
    assert card["example"] == mp.typical_record("D5") and len(card["features"]) == 6
    assert client.get("/datasets/D99").status_code == 404
    assert client.post("/predict/D99", json={}).status_code == 404


@pytest.mark.parametrize("key", SERVED)
def test_predict_typical_patient(client, key):
    answer = client.post(f"/predict/{key}", json=mp.typical_record(key))
    assert answer.status_code == 200
    assert answer.json()["answer"] in mp.dataset_card(key)["labels"]


def test_out_of_range_value_gives_422(client):
    answer = client.post("/predict/D9", json=dict(mp.typical_record("D9"), Glucose=1000))
    assert answer.status_code == 422
    assert answer.json()["detail"][0]["loc"] == ["body", "Glucose"]


def test_missing_field_unknown_category_wrong_type_give_422(client):
    record = mp.typical_record("D8")
    assert client.post("/predict/D8", json={k: v for k, v in record.items() if k != "Age"}).status_code == 422
    assert client.post("/predict/D8", json=dict(record, Gender="Unknown")).status_code == 422
    assert client.post("/predict/D8", json=dict(record, Age="old")).status_code == 422
    assert client.post("/predict/D8", json=dict(record, extra_field=1)).status_code == 422


@pytest.mark.parametrize("key", BLOCKED)
def test_blocked_datasets_give_403_even_with_a_wrong_body(client, key):
    assert client.post(f"/predict/{key}", json=mp.typical_record(key)).status_code == 403
    assert client.post(f"/predict/{key}", json={"anything": 1}).status_code == 403
    assert client.post(f"/explain/{key}", json=mp.typical_record(key)).status_code == 403


def test_batch_and_explain(client, first_valid):
    records = [mp.typical_record("D18"), first_valid("D18")]
    body = client.post("/predict/D18/batch", json={"records": records}).json()
    assert body["n"] == 2
    explained = client.post("/explain/D18", json=first_valid("D18")).json()
    assert len(explained["factors"]) <= 4
    assert client.post("/predict/D18/batch", json={"records": []}).status_code == 422


def test_categories_sent_as_numbers_are_accepted(client):
    record = dict(mp.typical_record("D1"), sex=1)
    assert client.post("/predict/D1", json=record).status_code == 200


def test_predictions_are_logged_without_identifier(client):
    client.post("/predict/D5", json=mp.typical_record("D5"))
    log = api.monitoring.read_log("D5")
    assert len(log) >= 1
    assert not {"id", "patient_id", "name", "ip", "client"} & set(log.columns)
