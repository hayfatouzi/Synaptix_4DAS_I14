"""REST API of the 18 DSO3 decision-support tools (Atelier 4).

Routes
    GET  /health                   service up, models loaded, where they come from (file or MLflow @champion)
    GET  /datasets                 the 18 tools: disease, model, status of step 3.8, threshold, test sensitivity
    GET  /datasets/{key}           one tool: predictors with clinical names, accepted ranges, categories, example
    POST /predict/{key}            one patient  -> risk of the condition, answer of the tool, status
    POST /predict/{key}/batch      several patients (CSV converted to JSON by the interface)
    POST /explain/{key}            one patient  -> risk + the 4 values that moved it most (what-if of step 3.8)
    GET  /report                   the clinician report of step 3.8 (HTML)

Errors
    404  unknown dataset            422  missing field, wrong type, unknown category or value out of range
    403  dataset blocked by the clinical review of step 3.8 (D6, D15)
    503  model not loaded (train it first: python main.py --dataset all)

Start:  uvicorn app:app --reload --host 0.0.0.0 --port 8000      then open http://127.0.0.1:8000/docs
"""

import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, create_model
from typing_extensions import Annotated

import model_pipeline as mp
import monitoring

MODEL_SOURCE = os.environ.get("MODEL_SOURCE", "file")  # "file" = models/<key>.joblib, "mlflow" = registry @champion
REPORT_PATH = mp.ROOT / "reports" / "DSO3_clinician_report.html"
MAX_BATCH = 1000
ml = {}  # models loaded once at start-up (never inside a route)


def load_models():
    """Load the model of every deployable dataset. Blocked datasets are not loaded at all."""
    models, missing = {}, []
    for key in mp.all_keys():
        if not mp.dataset_card(key)["status"]["deployable"]:
            continue
        try:
            if MODEL_SOURCE == "mlflow":
                import mlflow_tracking

                models[key] = mlflow_tracking.load_champion(key)
            else:
                models[key] = mp.load_model(key)
        except Exception as error:  # a missing model must not stop the other 15 tools
            missing.append({"dataset": key, "error": str(error)[:200]})
    return models, missing


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml["models"], ml["missing"] = load_models()
    print(f"✔ {len(ml['models'])} models loaded from {MODEL_SOURCE} · missing: {len(ml['missing'])}")
    yield
    ml.clear()


app = FastAPI(
    title="Synaptix · chronic-disease decision-support API",
    description="The 18 DSO3 tools of the TDSP project. Each answer is decision support: the physician decides.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- input schemas, one per dataset, generated from catalog.json ----------
def patient_schema(key: str) -> type[BaseModel]:
    """Pydantic schema of one patient: one field per predictor, with its accepted range (ge/le) or categories."""
    fields = {}
    for i, f in enumerate(mp.dataset_card(key)["features"]):
        if f["kind"] == "categorical":
            annotation = Annotated[Literal[tuple(f["values"])], BeforeValidator(mp.category_text)]
            info = Field(alias=f["column"], description=f["label"], examples=[f["typical"]])
        else:
            annotation = float
            info = Field(
                alias=f["column"],
                ge=f["low"],
                le=f["high"],
                description=f"{f['label']} · accepted range {f['low']:.4g} to {f['high']:.4g} (training patients "
                f"{f['min']:.4g} to {f['max']:.4g})",
                examples=[f["typical"]],
            )
        fields[f"f{i}"] = (annotation, info)
    example = mp.typical_record(key)
    config = ConfigDict(extra="forbid", populate_by_name=True, json_schema_extra={"examples": [example]})
    return create_model(f"Patient{key}", __config__=config, **fields)


def batch_schema(key: str, patient: type[BaseModel]) -> type[BaseModel]:
    return create_model(f"Batch{key}", records=(list[patient], Field(min_length=1, max_length=MAX_BATCH)))


def deployable(key: str):
    """Dependency run BEFORE the body is validated: a blocked dataset answers 403 whatever is sent."""

    def check():
        try:
            mp.check_deployable(key)
        except mp.BlockedDatasetError as error:
            raise HTTPException(status_code=403, detail=str(error))
        if key not in ml.get("models", {}):
            raise HTTPException(status_code=503, detail=f"Model {key} not loaded: python main.py --dataset {key}")
        return ml["models"][key]

    return check


def serve(key: str, model, records: list[dict], explain: bool = False):
    start = time.perf_counter()
    try:
        results = [mp.explain(model, records[0])] if explain else mp.predict(model, records)
    except mp.InvalidInputError as error:  # second line of defence (the schema already checks the ranges)
        raise HTTPException(status_code=422, detail=error.problems)
    seconds = (time.perf_counter() - start) / len(records)
    for record, result in zip(records, results):
        monitoring.log_prediction(key, record, result, seconds, MODEL_SOURCE)
    return results


def add_routes(key: str):
    card = mp.dataset_card(key)
    patient, tag = patient_schema(key), f"{key} · {card['disease']}"
    batch = batch_schema(key, patient)
    summary = f"{card['condition']} ({card['status']['code']})"

    def predict_one(body: patient, model=Depends(deployable(key))):
        return serve(key, model, [body.model_dump(by_alias=True)])[0]

    def predict_batch(body: batch, model=Depends(deployable(key))):
        results = serve(key, model, [r.model_dump(by_alias=True) for r in body.records])
        return {"dataset": key, "n": len(results), "results": results}

    def explain_one(body: patient, model=Depends(deployable(key))):
        return serve(key, model, [body.model_dump(by_alias=True)], explain=True)[0]

    app.add_api_route(f"/predict/{key}", predict_one, methods=["POST"], tags=[tag], summary=f"Risk of {summary}")
    app.add_api_route(f"/predict/{key}/batch", predict_batch, methods=["POST"], tags=[tag], summary="Several patients")
    app.add_api_route(f"/explain/{key}", explain_one, methods=["POST"], tags=[tag], summary="Risk + 4 main factors")


# ---------- general routes ----------
@app.get("/health", tags=["service"])
def health():
    loaded = sorted(ml.get("models", {}), key=lambda k: int(k[1:]))
    blocked = [k for k in mp.all_keys() if not mp.dataset_card(k)["status"]["deployable"]]
    return {
        "status": "ok" if loaded else "degraded",
        "model_source": MODEL_SOURCE,
        "models_loaded": len(loaded),
        "datasets_served": loaded,
        "blocked": blocked,
        "missing": ml.get("missing", []),
    }


def short_card(key: str) -> dict:
    card = mp.dataset_card(key)
    c = card["official"]["confusion"]
    return {
        "dataset": key,
        "disease": card["disease"],
        "name": card["name"],
        "condition": card["condition"],
        "model": card["model"],
        "status": card["status"]["code"],
        "verdict": card["status"]["verdict"],
        "served": card["status"]["deployable"] and key in ml.get("models", {}),
        "threshold_percent": None if card["focus_threshold"] is None else round(100 * card["focus_threshold"]),
        "test_sensitivity_percent": round(100 * c["tp"] / max(c["tp"] + c["fn"], 1), 1),
        "test_specificity_percent": round(100 * c["tn"] / max(c["tn"] + c["fp"], 1), 1),
        "n_predictors": len(card["features"]),
    }


@app.get("/datasets", tags=["service"])
def datasets():
    return [short_card(k) for k in mp.all_keys()]


@app.get("/datasets/{key}", tags=["service"])
def dataset(key: str):
    try:
        card = mp.dataset_card(key)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown dataset {key}")
    return {
        **short_card(key),
        "labels": card["labels"],
        "unit": card["unit"],
        "limits": card["limits"],
        "features": card["features"],
        "example": mp.typical_record(key),
        "official_test_results": {k: v for k, v in card["official"].items() if k != "test_predictions"},
    }


@app.get("/report", tags=["service"], response_class=FileResponse)
def report():
    if not REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="Clinician report not exported (notebook cell IV.1)")
    return FileResponse(REPORT_PATH, media_type="text/html")


for _key in mp.all_keys():
    add_routes(_key)
