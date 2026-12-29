"""Web interface for physicians (Atelier 4 bis): Streamlit talks to the FastAPI service, never to the models.

    browser ──► Streamlit (:8501) ──► FastAPI (:8000) ──► model of the chosen dataset

Start:  streamlit run streamlit_app.py      (the API must be running: uvicorn app:app --port 8000)
"""

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
WIDE = 30  # above this number of predictors, the form is replaced by a CSV upload (D17: 753 voice features)
STATUS_STYLE = {
    "reliable": ("success", "Reliable both ways"),
    "rule_out": ("info", "Useful to rule out: a negative answer is reassuring"),
    "confirm": ("info", "Useful to confirm: a positive answer is convincing"),
    "second_opinion": ("warning", "Moderate: use as a second opinion only"),
    "blocked": ("error", "Blocked by the clinical review: not for clinical use"),
}


def call(method: str, path: str, **kwargs):
    """One request to the API; returns (status code, JSON) and never crashes the page."""
    try:
        answer = requests.request(method, f"{API_URL}{path}", timeout=30, **kwargs)
        return answer.status_code, answer.json()
    except requests.RequestException as error:
        return None, {"detail": str(error)}
    except ValueError:
        return answer.status_code, {"detail": answer.text}


def show_error(code, body):
    detail = body.get("detail", body)
    if code == 422 and isinstance(detail, list):
        st.error("Some values are not accepted (outside the range seen in training, or unknown category):")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "field": " › ".join(map(str, d.get("loc", [])[1:])),
                        "problem": d.get("msg"),
                        "value sent": d.get("input"),
                    }
                    for d in detail
                ]
            ),
            hide_index=True,
        )
    elif code == 403:
        st.error(f"Blocked: {detail}")
    else:
        st.error(f"API error {code}: {detail}")


def show_result(result: dict, card: dict):
    st.metric(
        f"Estimated risk of {card['condition']}",
        f"{result['risk_percent']:.0f} %",
        help="Probability estimated by the model for the condition explained in the clinician report",
    )
    if result["threshold_percent"] is not None:
        verdict = "flags" if result["flagged"] else "does not flag"
        st.write(
            f"The tool **{verdict}** this patient: it answers *{result['answer']}* "
            f"(threshold {result['threshold_percent']} %)."
        )
    else:
        st.write(f"Most probable category: **{result['answer']}**")
        st.bar_chart(pd.Series(result["probabilities"], name="probability"))
    if result.get("factors"):
        st.subheader("What moved this patient's risk")
        st.caption(
            "Each value is put back to a typical value (training median). Effect = points of risk that "
            "this value adds; odds × 2 = this value doubles the odds."
        )
        st.dataframe(pd.DataFrame(result["factors"]).drop(columns="column"), hide_index=True)
    st.caption("Decision support only: the final decision stays with the physician.")


st.set_page_config(page_title="Synaptix · decision support", page_icon="🩺", layout="wide")
st.title("Chronic-disease decision-support tools")

with st.sidebar:
    code, health = call("GET", "/health")
    if code == 200:
        st.success(f"API online · {health['models_loaded']} tools served ({health['model_source']})")
    else:
        st.error(f"API unreachable at {API_URL}")
        st.stop()
    code, tools = call("GET", "/datasets")
    choices = {f"{t['dataset']} · {t['disease']} · {t['name']}": t["dataset"] for t in tools}
    key = choices[st.selectbox("Disease and dataset", list(choices))]
    st.link_button("Clinician report (HTML)", f"{API_URL}/report")

code, card = call("GET", f"/datasets/{key}")
kind, words = STATUS_STYLE[card["status"]]
getattr(st, kind)(f"**{key} · {card['model']}** — {words}")
left, right = st.columns(2)
left.metric("Sensitivity on the test set", f"{card['test_sensitivity_percent']:.0f} %")
right.metric("Specificity on the test set", f"{card['test_specificity_percent']:.0f} %")
for limit in card["limits"]:
    st.caption(f"Limit: {limit}")
if not card["served"]:
    st.stop()

one, many = st.tabs(["One patient", "CSV file (several patients)"])
with one:
    if len(card["features"]) > WIDE:
        st.info(f"{len(card['features'])} predictors: use the CSV tab (one column per predictor).")
    else:
        with st.form("patient"):
            record = {}
            columns = st.columns(2)
            for i, f in enumerate(card["features"]):
                box = columns[i % 2]
                if f["kind"] == "categorical":
                    values = f["values"]
                    typical = str(f["typical"])
                    record[f["column"]] = box.selectbox(
                        f["label"], values, index=values.index(typical) if typical in values else 0
                    )
                else:
                    record[f["column"]] = box.number_input(
                        f["label"],
                        min_value=float(f["low"]),
                        max_value=float(f["high"]),
                        value=float(f["typical"]),
                        help=f"Training patients: {f['min']:g} to {f['max']:g}",
                    )
            explain = st.checkbox("Explain the answer (4 main factors)", value=True)
            sent = st.form_submit_button("Estimate the risk")
        if sent:
            code, body = call("POST", f"/{'explain' if explain else 'predict'}/{key}", json=record)
            show_result(body, card) if code == 200 else show_error(code, body)

with many:
    st.write("One row per patient, one column per predictor, same names as below. No patient identifier.")
    template = pd.DataFrame([card["example"]])
    st.download_button("Download a template (typical patient)", template.to_csv(index=False), f"{key}_template.csv")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        frame = pd.read_csv(upload)
        code, body = call("POST", f"/predict/{key}/batch", json={"records": frame.to_dict("records")})
        if code == 200:
            results = pd.DataFrame(body["results"])[["risk_percent", "answer", "flagged"]]
            st.dataframe(pd.concat([results, frame], axis=1), hide_index=True)
            st.download_button("Download the predictions", results.to_csv(index=False), f"{key}_predictions.csv")
        else:
            show_error(code, body)
