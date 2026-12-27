import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, HBoostExceedance, Thief

BLOCKS = ["a"] * 12 + ["b"] * 12


def windows():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 48, 2)).astype(np.float32)
    return X, X[:, -24:, 0] + 0.1 * rng.normal(size=(200, 24)).astype(np.float32)


def small(**params):
    return HBoost(n_estimators=5, min_samples_leaf=5, **params)


@pytest.mark.parametrize("model", [Thief(small(normalize="mean"), BLOCKS), Ensembler(small(), BLOCKS)])
def test_a_refit_that_fails_leaves_the_model_as_it_was(model):
    X, y = windows()
    want = model.fit(X, y).predict(X[:5])
    with pytest.raises(ValueError, match="eval y has shape"):
        model.fit(10 * X + 3, 10 * y + 3, eval_set=(X, y[:, :12]))
    np.testing.assert_array_equal(model.predict(X[:5]), want)
    with pytest.raises(ValueError, match="eval y has shape"):
        model.fit(X[:, :, :1], y, eval_set=(X[:, :, :1], y[:, :12]))
    np.testing.assert_array_equal(model.predict(X[:5]), want)


def test_a_classifier_keeps_its_classes_when_a_refit_is_aborted():
    X, y = windows()
    labels = np.digitize(y, [-0.5, 0.5])
    model = HBoostClassifier(n_estimators=5).fit(X, labels)
    want = model.predict_proba(X[:5])

    def abort(*_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        model.fit(X, labels > 0, callback=abort)
    np.testing.assert_array_equal(model.predict_proba(X[:5]), want)
    assert model.classes_.tolist() == [0, 1, 2]


def test_exceedance_keeps_its_forecasts_when_a_refit_is_aborted():
    X, y = windows()
    model = HBoostExceedance([-0.5, 0.5], n_estimators=5).fit(X, y)
    want = model.predict(X[:5])
    with pytest.raises(ZeroDivisionError):
        model.fit(X, np.where(y > 1, 0, y), callback=lambda *_: 1 / 0)
    np.testing.assert_array_equal(model.predict(X[:5]), want)
