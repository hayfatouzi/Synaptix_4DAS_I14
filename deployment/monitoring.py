"""Monitoring of the deployed models (S7): prediction log + drift check per dataset.

Every prediction served by the API is appended to logs/predictions.jsonl, one JSON object per line (the format that
Filebeat / Logstash read for ELK). The log never contains a patient identifier, a name or the caller's address:
only the dataset, the clinical values sent, the answer and the latency.

drift_report(key) compares the values received in production with the training patients of the same dataset:
    numeric     : two-sample Kolmogorov–Smirnov test (p < 0.01 → drift) + mean shift in training SDs;
    categorical : total-variation distance between the category shares (> 0.20 → drift);
    answers     : share of patients flagged vs the share of the condition in the test set.

Usage:  python monitoring.py --dataset all
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import model_pipeline as mp

LOG_DIR = Path(os.environ.get("SYNAPTIX_LOG_DIR", mp.ROOT / "logs"))
LOG_FILE = "predictions.jsonl"
MIN_ROWS = 30  # below this, a drift test says nothing
P_DRIFT = 0.01
TVD_DRIFT = 0.20


def log_prediction(key: str, record: dict, result: dict, seconds: float, source: str, log_dir: Path | None = None):
    """Append one prediction to the JSON log (no patient identifier)."""
    folder = Path(log_dir or LOG_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    entry = {
        "@timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": "prediction",
        "dataset": key,
        "model_source": source,
        "features": {k: mp.plain(v) for k, v in record.items()},
        "risk_percent": result["risk_percent"],
        "answer": result["answer"],
        "flagged": result["flagged"],
        "status": result["status"],
        "latency_ms": round(1000 * seconds, 2),
    }
    with open(folder / LOG_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_log(key: str | None = None, log_dir: Path | None = None) -> pd.DataFrame:
    path = Path(log_dir or LOG_DIR) / LOG_FILE
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frame = pd.DataFrame(rows)
    return frame[frame["dataset"] == key].reset_index(drop=True) if key and len(frame) else frame


def drift_report(key: str, log_dir: Path | None = None, min_rows: int = MIN_ROWS) -> dict:
    """Compare the logged values of one dataset with its training patients."""
    log = read_log(key, log_dir)
    summary = {"dataset": key, "n_logged": int(len(log)), "drifted_features": [], "features": []}
    if len(log) < min_rows:
        summary["status"] = "not enough data"
        return summary
    X_train, _, _, y_test = mp.prepare_data(key)
    received = mp.cast_columns(key, pd.DataFrame(list(log["features"])))
    for f in mp.dataset_card(key)["features"]:
        col = f["column"]
        if f["kind"] == "numeric":
            p_value = float(ks_2samp(X_train[col], received[col]).pvalue)
            sd = float(X_train[col].std()) or 1.0
            row = {
                "feature": col,
                "test": "KS",
                "p_value": p_value,
                "mean_shift_sd": float((received[col].mean() - X_train[col].mean()) / sd),
                "drift": p_value < P_DRIFT,
            }
        else:
            shares = pd.concat(
                [X_train[col].value_counts(normalize=True), received[col].value_counts(normalize=True)], axis=1
            ).fillna(0)
            tvd = float(0.5 * np.abs(shares.iloc[:, 0] - shares.iloc[:, 1]).sum())
            row = {"feature": col, "test": "TVD", "distance": tvd, "drift": tvd > TVD_DRIFT}
        summary["features"].append(row)
        if row["drift"]:
            summary["drifted_features"].append(col)
    card = mp.dataset_card(key)
    summary["flagged_share_production"] = float(log["flagged"].mean())
    summary["condition_share_test"] = float(np.mean(np.asarray(y_test) == card["focus"]))
    # a few drifting predictors out of hundreds (D17) can happen by chance: drift = more than 10 % of them
    summary["status"] = "drift" if len(summary["drifted_features"]) > max(1, 0.1 * len(card["features"])) else "ok"
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Drift check of the deployed models")
    parser.add_argument("--dataset", default="all")
    args = parser.parse_args(argv)
    keys = mp.all_keys() if args.dataset == "all" else [args.dataset]
    rows = []
    for key in keys:
        report = drift_report(key)
        rows.append(
            {
                "dataset": key,
                "logged": report["n_logged"],
                "status": report["status"],
                "drifted": ", ".join(report["drifted_features"][:5]),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    return rows


if __name__ == "__main__":
    main()
