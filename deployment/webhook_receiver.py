"""GitHub webhook receiver (chain of the Prefect instructions, steps 1 to 6).

    GitHub push ──POST──► ngrok (public https URL) ──tunnel──► this receiver (localhost:8001/webhook)
                 ──► Prefect server API (localhost:4200) ──► worker of deploiement_prefect.py runs the flow "code"

The receiver:
    1. checks the signature X-Hub-Signature-256 with the shared secret (GITHUB_WEBHOOK_SECRET): only GitHub knows it;
    2. keeps only "push" events on the watched branch (WATCH_BRANCH, default main);
    3. asks Prefect to start the deployment code/ml-pipeline-code without waiting for it, and answers 200 at once
       (GitHub gives up after 10 s).

Start:  GITHUB_WEBHOOK_SECRET=... uvicorn webhook_receiver:app --host 127.0.0.1 --port 8001
        ngrok http 8001      → paste https://<id>.ngrok-free.app/webhook in GitHub › Settings › Webhooks
"""

import hashlib
import hmac
import json
import os

from fastapi import FastAPI, Header, HTTPException, Request

SECRET = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
WATCH_BRANCH = os.environ.get("WATCH_BRANCH", "main")
DEPLOYMENT = os.environ.get("WEBHOOK_DEPLOYMENT", "code/ml-pipeline-code")

app = FastAPI(title="GitHub webhook → Prefect")


def valid_signature(body: bytes, signature: str | None, secret: str | None = None) -> bool:
    """GitHub signs the raw body with HMAC-SHA256 and the shared secret: 'sha256=<hex>'."""
    secret = SECRET if secret is None else secret
    if not secret or not signature or not signature.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)  # constant time: no timing attack


async def start_flow(sha: str) -> str:
    from prefect.deployments import run_deployment

    run = await run_deployment(name=DEPLOYMENT, timeout=0, tags=["webhook", sha[:7]])  # timeout=0: do not wait
    return str(run.id)


@app.post("/webhook")
async def webhook(
    request: Request,
    x_github_event: str = Header(default=""),
    x_hub_signature_256: str | None = Header(default=None),
):
    body = await request.body()
    if not valid_signature(body, x_hub_signature_256):
        raise HTTPException(status_code=401, detail="invalid signature")
    if x_github_event == "ping":
        return {"status": "pong"}
    payload = json.loads(body or b"{}")
    if x_github_event != "push" or payload.get("ref") != f"refs/heads/{WATCH_BRANCH}":
        return {"status": "ignored", "event": x_github_event, "ref": payload.get("ref")}
    sha = payload.get("after", "")
    run_id = await start_flow(sha)
    return {"status": "started", "deployment": DEPLOYMENT, "flow_run": run_id, "commit": sha[:7]}


@app.get("/health")
def health():
    return {"status": "ok", "secret_configured": bool(SECRET), "branch": WATCH_BRANCH}
