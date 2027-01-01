"""Training several times from data that the core prepared once."""

import json

import numpy as np
import pytest
from hboost import HBoost, _core


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 12, 2)).astype(np.float32)
    return X, X[:, -4:, 0] * 2 + rng.normal(size=(200, 4))


def recorded(monkeypatch):
    """The arguments of every preparation that follows."""
    calls = []
    real = _core.prepare

    def prepare(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(_core, "prepare", prepare)
    return calls


def test_a_budget_prepares_once(data, monkeypatch):
    calls = recorded(monkeypatch)
    HBoost(max_leaves=4).fit(*data, budget=0.2)
    assert len(calls) == 1


def test_one_preparation_serves_fits_with_other_trees(data, monkeypatch):
    calls = recorded(monkeypatch)
    HBoost(n_estimators=3, early_stopping_rounds=0).fit(*data)
    params, *rest, n_jobs = calls[0]
    prepared = _core.prepare(params, *rest, n_jobs)
    for leaves in (4, 8):
        changed = json.dumps(json.loads(params) | {"max_leaves": leaves})
        shared = _core.fit(changed, prepared, 0, lambda *_: True)
        own = _core.fit(changed, _core.prepare(changed, *rest, n_jobs), 0, lambda *_: True)
        assert shared.to_json() == own.to_json()
    with pytest.raises(ValueError, match="max_bins"):
        _core.fit(json.dumps(json.loads(params) | {"max_bins": 16}), prepared, 0, lambda *_: True)
