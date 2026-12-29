"""GitHub webhook receiver: signature, filtering, start of the Prefect deployment (mocked)."""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

import webhook_receiver as wh

SECRET = "test-secret"


def signed(payload: dict):
    body = json.dumps(payload).encode()
    return body, "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(wh, "SECRET", SECRET)
    started = []

    async def fake_start(sha):
        started.append(sha)
        return "run-1"

    monkeypatch.setattr(wh, "start_flow", fake_start)
    with TestClient(wh.app) as c:
        c.started = started
        yield c


def test_push_on_main_starts_the_code_flow(client):
    body, signature = signed({"ref": "refs/heads/main", "after": "abcdef123"})
    answer = client.post("/webhook", content=body, headers={"X-GitHub-Event": "push", "X-Hub-Signature-256": signature})
    assert answer.status_code == 200 and answer.json()["status"] == "started"
    assert client.started == ["abcdef123"]


def test_bad_signature_is_refused(client):
    body, _ = signed({"ref": "refs/heads/main"})
    answer = client.post(
        "/webhook", content=body, headers={"X-GitHub-Event": "push", "X-Hub-Signature-256": "sha256=0"}
    )
    assert answer.status_code == 401 and client.started == []


def test_other_branch_is_ignored(client):
    body, signature = signed({"ref": "refs/heads/feature"})
    answer = client.post("/webhook", content=body, headers={"X-GitHub-Event": "push", "X-Hub-Signature-256": signature})
    assert answer.json()["status"] == "ignored" and client.started == []


def test_no_secret_configured_refuses_everything():
    assert not wh.valid_signature(b"{}", "sha256=abc", secret="")
