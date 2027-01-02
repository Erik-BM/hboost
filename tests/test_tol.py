import numpy as np
import pytest

from hboost import HBoost

SMALL = dict(n_estimators=60, learning_rate=0.3, max_leaves=7, min_samples_leaf=5, seed=1)
PATIENCE = 5


def data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6, 2)).astype(np.float32)
    y = np.stack([X[:, -1, 1] + X[:, -2, 1], X[:, -1, 1]], 1)[..., None] + rng.normal(size=(n, 2, 1))
    return X, (100.0 * y).astype(np.float32)


def fit(**params):
    return HBoost(early_stopping_rounds=PATIENCE, **SMALL | params).fit(*data(), eval_set=data(1))


def best_round(start, losses, tol):
    """The last round that improved by more than ``tol``, and how many rounds that takes to find."""
    best, at = start, 0
    for round, loss in enumerate(losses, 1):
        if loss < best - tol:
            best, at = loss, round
        if round - at >= PATIENCE:
            return at, round
    return at, len(losses)


@pytest.mark.parametrize("normalize", ["none", "mean"])
def test_only_an_improvement_of_more_than_tol_counts(normalize):
    plain = fit(normalize=normalize)
    losses = plain.evals_result_["eval"]
    tol = 0.02 * losses[0]
    model = fit(normalize=normalize, tol=tol)
    at, trained = best_round(model._start_loss, model.evals_result_["eval"], tol)
    assert (model.n_rounds_, len(model.evals_result_["eval"])) == (at, trained)
    assert 0 < at < plain.n_rounds_


def test_a_tol_that_no_round_reaches_keeps_no_trees():
    assert fit(tol=1e12).n_rounds_ == 0
    assert fit(tol=1e12, early_stopping_per_output=True).n_rounds_ == 0


@pytest.mark.parametrize("tol", [-1.0, float("nan"), float("inf")])
def test_a_tol_that_is_not_a_finite_number_from_zero_is_refused(tol):
    with pytest.raises(ValueError, match="invalid parameter|tol must"):
        fit(tol=tol)


def test_models_saved_without_tol_load(tmp_path):
    model = fit()
    state = model.__getstate__()
    del state["tol"]
    old = HBoost.__new__(HBoost)
    old.__setstate__(state)
    assert old.tol == 0.0
