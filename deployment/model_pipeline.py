"""Model pipeline of the deployment (Atelier 2): the DSO3 models retained in step 3.3, for the 18 datasets.

The functions follow the order of a run:
    prepare_data(key)          -> X_train, y_train, X_test, y_test   (protected sets exported in step IV.1)
    train_model(key, X, y)     -> DeployedModel                      (same members and hyperparameters as step 3.3)
    evaluate_model(model, X, y)-> seven measures + confusion counts  (held-out test set)
    save_model / load_model    -> models/<key>.joblib
    predict(model, records)    -> risk of the condition, answer, threshold, status
    explain(model, record)     -> the values that moved this patient's risk (what-if of step 3.8)

Everything that is specific to a dataset (columns, classes, threshold, status) comes from catalog.json, written by
the notebook (cell IV.1). Nothing here is fitted on the test set.
"""

from __future__ import annotations

import json
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
CATALOG_PATH = ROOT / "catalog.json"
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
TARGET = "target"
SEED = 42
N_FACTORS = 4  # values listed for one patient in explain()


class BlockedDatasetError(Exception):
    """The clinical status of step 3.8 forbids serving this dataset (D6, D15)."""


class InvalidInputError(ValueError):
    """A record has a missing column, an unknown category or a value outside the accepted range."""

    def __init__(self, problems):
        super().__init__(f"{len(problems)} invalid value(s)")
        self.problems = problems


# ---------- catalog ----------
@lru_cache(maxsize=1)
def load_catalog(path: str | None = None) -> dict:
    """catalog.json of step IV.1 (read once)."""
    return json.loads(Path(path or CATALOG_PATH).read_text(encoding="utf-8"))


def dataset_card(key: str) -> dict:
    datasets = load_catalog()["datasets"]
    if key not in datasets:
        raise KeyError(f"Unknown dataset {key!r}; available: {', '.join(datasets)}")
    return datasets[key]


def all_keys() -> list[str]:
    return list(load_catalog()["datasets"])


# ---------- building blocks copied from the notebook (cells III.1.0 and III.3.0) ----------
def feature_types(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    return numeric, [col for col in X if col not in numeric]


class ArticlePreprocessor(BaseEstimator, TransformerMixin):
    """Label encoding of the categories + standardisation (fitted on the training patients only)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.numeric_, self.categorical_ = feature_types(X)
        self.columns_ = list(X.columns)
        if self.categorical_:
            self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
                X[self.categorical_].astype(str).to_numpy()
            )
        self.scaler_ = StandardScaler().fit(self._encode(X))
        return self

    def _encode(self, X):
        parts = [X[self.numeric_].to_numpy(dtype=float)] if self.numeric_ else []
        if self.categorical_:
            parts.append(self.encoder_.transform(X[self.categorical_].astype(str).to_numpy()))
        return np.nan_to_num(np.hstack(parts))

    def transform(self, X):
        return self.scaler_.transform(self._encode(pd.DataFrame(X)[self.columns_]))


class ImportanceSelector(BaseEstimator, TransformerMixin):
    """Keep the `keep` share of the features ranked by Extra-Trees importance (fitted on the training set)."""

    def __init__(self, keep=1.0, random_state=SEED):
        self.keep, self.random_state = keep, random_state

    def fit(self, X, y):
        X = np.asarray(X)
        n = max(1, int(round(self.keep * X.shape[1])))
        if n >= X.shape[1]:
            self.support_ = np.arange(X.shape[1])
        else:
            forest = ExtraTreesClassifier(n_estimators=200, random_state=self.random_state, n_jobs=1).fit(X, y)
            self.support_ = np.sort(np.argsort(forest.feature_importances_)[::-1][:n])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]


def calibrated_svm(class_weight=None):
    return CalibratedClassifierCV(SVC(class_weight=class_weight, random_state=SEED), method="sigmoid", cv=5)


BUILDERS = {  # the improved candidates of step 3.3 (the grids are not needed: the best parameters are in the catalog)
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
    "Balanced Random Forest": lambda: RandomForestClassifier(
        class_weight="balanced_subsample", random_state=SEED, n_jobs=1
    ),
    "Balanced Extra Trees": lambda: ExtraTreesClassifier(
        class_weight="balanced_subsample", random_state=SEED, n_jobs=1
    ),
    "Balanced CatBoost": lambda: CatBoostClassifier(
        auto_class_weights="Balanced", random_seed=SEED, verbose=0, thread_count=1, allow_writing_files=False
    ),
    "Logistic Regression": lambda: LogisticRegression(class_weight="balanced", max_iter=5000),
    "SVM (RBF)": lambda: calibrated_svm("balanced"),
}


def aligned_proba(model, X, classes):
    """predict_proba with one column per class of the full problem (a sub-model may have seen fewer)."""
    proba = np.zeros((len(X), len(classes)))
    proba[:, np.searchsorted(classes, model.classes_)] = model.predict_proba(X)
    return proba


def predict_with_threshold(proba, positive, threshold):
    """Binary: positive class when its probability reaches the threshold of step 3.3. Multiclass: most probable."""
    if positive is None or threshold is None:
        return proba.argmax(axis=1)
    return np.where(proba[:, positive] >= threshold, positive, 1 - positive)


def build_member(name: str, params: dict) -> Pipeline:
    """Preprocessing → feature selection → model, with the hyperparameters chosen by the random search."""
    pipe = Pipeline([("prep", ArticlePreprocessor()), ("select", ImportanceSelector()), ("model", BUILDERS[name]())])
    pipe.set_params(**{(f"select__{k}" if k == "keep" else f"model__{k}"): v for k, v in params.items()})
    return pipe


class DeployedModel(BaseEstimator, ClassifierMixin):
    """The model retained in step 3.3 for one dataset. Soft voting = mean of the probabilities of its members.

    The object carries its own card (labels, positive class, threshold, predictors, status), so a model loaded from
    MLflow or from a file is self-describing."""

    def __init__(self, key: str):
        self.key = key

    def fit(self, X, y):
        card = dataset_card(self.key)
        self.card_ = card
        self.columns_ = [f["column"] for f in card["features"]]
        self.classes_ = np.arange(len(card["labels"]))
        self.positive_, self.focus_, self.threshold_ = card["positive"], card["focus"], card["threshold"]
        X = X[self.columns_]
        self.pipelines_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for member in card["members"]:
                self.pipelines_.append(build_member(member["name"], member["params"]).fit(X, y))
        return self

    def predict_proba(self, X):
        X = pd.DataFrame(X)[self.columns_]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.mean([aligned_proba(p, X, self.classes_) for p in self.pipelines_], axis=0)

    def predict(self, X):
        return predict_with_threshold(self.predict_proba(X), self.positive_, self.threshold_)


# ---------- Atelier 2 functions ----------
def category_text(value) -> str:
    """Categories are text in the model ("1", "Male"): 1, 1.0 and "1" all mean the category "1"."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    return str(plain(value))


def cast_columns(key: str, X: pd.DataFrame) -> pd.DataFrame:
    """Same types as in the notebook: categories as text, numbers as float/int, columns in the training order."""
    X = X.copy()
    for f in dataset_card(key)["features"]:
        col = f["column"]
        if f["kind"] == "categorical":
            X[col] = X[col].map(category_text)
        elif f["dtype"] == "int":
            X[col] = pd.to_numeric(X[col]).astype("int64")
        else:
            X[col] = pd.to_numeric(X[col]).astype(float)
    return X[[f["column"] for f in dataset_card(key)["features"]]]


def prepare_data(key: str, data_dir: Path = DATA_DIR):
    """Protected train/test sets of step II.2.12, exported by cell IV.1 (already imputed on train only)."""
    sets = []
    for part in ("train", "test"):
        categorical = [f["column"] for f in dataset_card(key)["features"] if f["kind"] == "categorical"]
        frame = pd.read_csv(data_dir / f"{key}_{part}.csv", dtype={c: str for c in categorical})
        sets += [cast_columns(key, frame.drop(columns=TARGET)), frame[TARGET].to_numpy()]
    return tuple(sets)


def train_model(key: str, X_train: pd.DataFrame, y_train) -> DeployedModel:
    """Refit the retained model of step 3.3 on the training patients (no new search: parameters from the catalog)."""
    return DeployedModel(key).fit(X_train, y_train)


def counts_for(y_true, y_pred, cls):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "tp": int(((y_true == cls) & (y_pred == cls)).sum()),
        "fn": int(((y_true == cls) & (y_pred != cls)).sum()),
        "fp": int(((y_true != cls) & (y_pred == cls)).sum()),
        "tn": int(((y_true != cls) & (y_pred != cls)).sum()),
    }


def seven_measures(y_true, y_pred, proba, positive):
    """The six measures of the article + balanced accuracy (same definitions as the notebook)."""
    y_true = np.asarray(y_true)
    if positive is not None:
        truth, score = (y_true == positive), proba[:, positive]
        both = truth.any() and (~truth).any()
        measures = {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(truth, y_pred == positive, zero_division=0),
            "Recall": recall_score(truth, y_pred == positive, zero_division=0),
            "F1": f1_score(truth, y_pred == positive, zero_division=0),
            "AUC": roc_auc_score(truth, score) if both else float("nan"),
            "AUPRC": average_precision_score(truth, score) if truth.any() else float("nan"),
        }
    else:
        present = np.unique(y_true)
        ovr = [(y_true == c, proba[:, c]) for c in present if 0 < (y_true == c).sum() < len(y_true)]
        measures = {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
            "Recall": recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
            "F1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
            "AUC": float(np.mean([roc_auc_score(t, s) for t, s in ovr])),
            "AUPRC": float(np.mean([average_precision_score(t, s) for t, s in ovr])),
        }
    measures["Balanced accuracy"] = balanced_accuracy_score(y_true, y_pred)
    return {k: float(v) for k, v in measures.items()}


def binary_status(counts: dict) -> str:
    """Rule of step 3.8 (verdict), from the test counts of the class explained: reliable / rule_out / confirm /
    blocked / second_opinion. Used to check that a retrained model keeps the clinical status of the report."""
    tp, fn, fp, tn = (counts[c] for c in ("tp", "fn", "fp", "tn"))
    sens, spec = 100 * tp / max(tp + fn, 1), 100 * tn / max(tn + fp, 1)
    ppv, npv = 100 * tp / max(tp + fp, 1), 100 * tn / max(tn + fn, 1)
    if sens >= 85 and spec >= 85:
        return "reliable"
    if sens >= 90 and npv >= 90:
        return "rule_out"
    if spec >= 90 and ppv >= 90:
        return "confirm"
    if sens < 70:
        return "blocked"
    return "second_opinion"


def evaluate_model(model: DeployedModel, X_test: pd.DataFrame, y_test) -> dict:
    """Seven measures + counts for the class explained to the physician, on the held-out test set."""
    proba = model.predict_proba(X_test)
    pred = predict_with_threshold(proba, model.positive_, model.threshold_)
    focus = model.focus_
    counts = counts_for(y_test, pred, focus)
    sensitivity = counts["tp"] / max(counts["tp"] + counts["fn"], 1)
    specificity = counts["tn"] / max(counts["tn"] + counts["fp"], 1)
    return {
        "measures": seven_measures(y_test, pred, proba, model.positive_),
        "confusion": counts,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "status": binary_status(counts) if model.positive_ is not None else model.card_["status"]["code"],
        "predictions": pred.tolist(),
    }


def model_path(key: str, models_dir: Path = MODELS_DIR) -> Path:
    return models_dir / f"{key}.joblib"


def save_model(model: DeployedModel, key: str | None = None, models_dir: Path = MODELS_DIR) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = model_path(key or model.key, models_dir)
    joblib.dump(model, path)
    return path


def load_model(key: str, models_dir: Path = MODELS_DIR) -> DeployedModel:
    # Only files written by save_model() (models/ of this project) are loaded: joblib must never read untrusted files.
    return joblib.load(model_path(key, models_dir))


# ---------- serving: checks, prediction, explanation ----------
def check_deployable(key: str) -> None:
    status = dataset_card(key)["status"]
    if not status["deployable"]:
        raise BlockedDatasetError(f"{key} is blocked by the clinical review of step 3.8: {status['verdict']}")


def validate_records(key: str, records: pd.DataFrame) -> list[dict]:
    """Problems that make a prediction unsafe: missing column, empty value, unknown category, value out of range."""
    problems = []
    for f in dataset_card(key)["features"]:
        col = f["column"]
        if col not in records:
            problems.append({"row": None, "column": col, "problem": "missing column"})
            continue
        for row, value in records[col].items():
            if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
                problems.append({"row": int(row), "column": col, "problem": "missing value"})
            elif f["kind"] == "categorical":
                if category_text(value) not in f["values"]:
                    problems.append(
                        {
                            "row": int(row),
                            "column": col,
                            "value": str(value),
                            "problem": "unknown category",
                            "allowed": f["values"],
                        }
                    )
            else:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    problems.append({"row": int(row), "column": col, "value": str(value), "problem": "not a number"})
                    continue
                if not f["low"] <= number <= f["high"]:
                    problems.append(
                        {
                            "row": int(row),
                            "column": col,
                            "value": number,
                            "problem": "outside the accepted range",
                            "allowed": [f["low"], f["high"]],
                        }
                    )
    return problems


def in_range(key: str, X: pd.DataFrame) -> np.ndarray:
    """Rows that the API would accept (every value inside the accepted range, known categories)."""
    bad = {p["row"] for p in validate_records(key, X.reset_index(drop=True))}
    return np.array([i not in bad for i in range(len(X))])


def to_frame(key: str, records) -> pd.DataFrame:
    """List of dicts (or one dict, or a DataFrame) → checked DataFrame in the training column order."""
    if isinstance(records, dict):
        records = [records]
    frame = pd.DataFrame(records).reset_index(drop=True)
    problems = validate_records(key, frame)
    if problems:
        raise InvalidInputError(problems)
    return cast_columns(key, frame)


def predict(model: DeployedModel, records) -> list[dict]:
    """Risk of the condition explained (as in the clinician report), answer of the tool and its status."""
    key, card = model.key, model.card_
    check_deployable(key)
    X = to_frame(key, records)
    proba = model.predict_proba(X)
    answers = predict_with_threshold(proba, model.positive_, model.threshold_)
    labels, focus = card["labels"], card["focus"]
    results = []
    for p, answer in zip(proba, answers):
        results.append(
            {
                "dataset": key,
                "condition": card["condition"],
                "risk_percent": round(100 * float(p[focus]), 1),
                "threshold_percent": None if card["focus_threshold"] is None else round(100 * card["focus_threshold"]),
                "answer": labels[int(answer)],
                "flagged": bool(int(answer) == focus),
                "probabilities": {label: round(float(v), 4) for label, v in zip(labels, p)},
                "status": card["status"]["code"],
                "verdict": card["status"]["verdict"],
            }
        )
    return results


def plain(value):
    """numpy scalar → Python value (JSON-serialisable)."""
    return value.item() if hasattr(value, "item") else value


def typical_record(key: str) -> dict:
    """Typical patient of the training set (median or most frequent value): the example shown in /docs."""
    return {f["column"]: f["typical"] for f in dataset_card(key)["features"]}


def explain(model: DeployedModel, record: dict, n_factors: int = N_FACTORS) -> dict:
    """What-if of step 3.8: each value is put back to its typical value, one at a time; the change of risk is the
    effect of that value. Ranked on the odds ratio, which stays informative near 0 % or 100 %."""
    key, card = model.key, model.card_
    result = predict(model, record)[0]
    patient = to_frame(key, record)
    focus, typical = card["focus"], typical_record(key)
    changed = [f for f in card["features"] if str(patient.at[0, f["column"]]) != str(typical[f["column"]])]
    factors = []
    if changed:
        what_if = patient.loc[[0] * len(changed)].reset_index(drop=True)  # a copy, one row per value changed
        for i, f in enumerate(changed):
            what_if.at[i, f["column"]] = typical[f["column"]]
        what_if = cast_columns(key, what_if)
        base = float(model.predict_proba(patient)[0, focus])
        others = model.predict_proba(what_if)[:, focus]

        def odds(r):
            r = float(np.clip(r, 1e-4, 1 - 1e-4))
            return r / (1 - r)

        for f, other in zip(changed, others):
            factors.append(
                {
                    "factor": f["label"],
                    "column": f["column"],
                    "patient": plain(patient.at[0, f["column"]]),
                    "typical": typical[f["column"]],
                    "effect_points": round(100 * (base - float(other)), 1),
                    "odds_ratio": round(odds(base) / odds(other), 3),
                }
            )
        factors.sort(key=lambda r: abs(np.log(r["odds_ratio"])), reverse=True)
    result["factors"] = factors[:n_factors]
    result["how_to_read"] = (
        "effect_points = how many points the risk would drop if this value were typical; "
        "odds_ratio 2 = this value doubles the odds, 0.5 = it halves them"
    )
    return result


def train_all(keys=None, models_dir: Path = MODELS_DIR) -> dict:
    """Prepare, train, evaluate and save every dataset (blocked ones too: kept for traceability, never served)."""
    report = {}
    for key in keys or all_keys():
        X_train, y_train, X_test, y_test = prepare_data(key)
        model = train_model(key, X_train, y_train)
        save_model(model, key, models_dir)
        report[key] = evaluate_model(model, X_test, y_test)
    return report
