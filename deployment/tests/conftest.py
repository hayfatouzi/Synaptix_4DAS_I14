"""Shared fixtures: the deployment folder on sys.path, trained models (trained once if models/ is empty)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model_pipeline as mp  # noqa: E402

KEYS = mp.all_keys()
SERVED = [k for k in KEYS if mp.dataset_card(k)["status"]["deployable"]]
BLOCKED = [k for k in KEYS if not mp.dataset_card(k)["status"]["deployable"]]


@pytest.fixture(scope="session", autouse=True)
def trained_models():
    """The API tests need models/<key>.joblib: train the missing ones (about 30 s for the 18)."""
    missing = [k for k in KEYS if not mp.model_path(k).exists()]
    if missing:
        mp.train_all(missing)
    return {k: mp.load_model(k) for k in KEYS}


@pytest.fixture
def first_valid():
    """First test patient of a dataset that is inside the accepted ranges (as a dict)."""

    def pick(key):
        _, _, X_test, _ = mp.prepare_data(key)
        return X_test[mp.in_range(key, X_test)].head(1).to_dict("records")[0]

    return pick
