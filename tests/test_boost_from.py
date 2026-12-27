import numpy as np
import pytest
from hboost import HBoost, HBoostClassifier, HBoostExceedance, Thief, tune

# Mean 3.5, median 1.5, and 0 is the value that comes back most often.
VALUES = np.array([0.0, 0, 0, 1, 2, 3, 4, 18])
PEAK = [0] * 8 + [1] * 12 + [0] * 4


def start(y, **params):
    """The forecast before the first tree, for one window."""
    X = np.ones((len(y), 4, 1))
    return HBoost(n_estimators=0, **params).fit(X, y).predict(X)[0]


@pytest.mark.parametrize(
    ("boost_from", "want"),
    [("auto", 3.5), ("mean", 3.5), ("median", 1.0), ("mode", 0.0), ("zero", 0.0), (2.5, 2.5), (-1, -1.0)],
)
def test_training_starts_from_the_chosen_constant(boost_from, want):
    # Of two middle values the lower one counts, as for the L1 loss.
    np.testing.assert_allclose(start(VALUES[:, None], boost_from=boost_from), want)


def test_the_default_start_is_the_best_constant_for_the_loss():
    y = VALUES[:, None]
    assert start(y) == start(y, boost_from="mean") == 3.5
    assert start(y, objective="l1") == start(y, objective="l1", boost_from="median") == 1.0
    assert start(y, objective="l1", boost_from="mean") == 3.5


def test_every_step_and_target_has_its_own_start_but_steps_share_it_when_they_share_rows():
    y = np.stack([VALUES, VALUES + 5], axis=1)
    np.testing.assert_allclose(start(y, boost_from="mode"), [0, 5])
    np.testing.assert_allclose(start(y, boost_from="mean", strategy="step"), [6, 6])
    np.testing.assert_allclose(start(y[:, None], boost_from="mode"), [[0, 5]])
    np.testing.assert_allclose(start(y[:, None] * [1, 100], boost_from=2.0), [[2, 2]])


def test_every_quantile_starts_from_the_same_constant():
    params = dict(objective="quantile", quantiles=[0.1, 0.5, 0.9])
    np.testing.assert_allclose(start(VALUES[:, None], boost_from="zero", **params), [[0, 0, 0]])
    np.testing.assert_allclose(start(VALUES[:, None], boost_from="mean", **params), [[3.5] * 3])


def test_a_mode_without_values_that_repeat_is_the_median():
    y = np.array([9.0, 1, 4, 7, 2])[:, None]
    assert start(y, boost_from="mode") == start(y, boost_from="median") == 4


def test_weights_and_missing_targets_count():
    X, y = np.zeros((6, 4, 1)), np.array([0.0, 0, 0, 7, 7, np.nan])[:, None]
    fit = lambda how: HBoost(n_estimators=0, boost_from=how).fit(X, y, sample_weight=[1, 1, 1, 2, 2, 9])  # noqa: E731
    assert fit("mode").predict(X)[0] == 7
    assert fit("mean").predict(X)[0] == 4


def test_zeros_need_no_trees_when_training_starts_there():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 6, 1))
    y = np.where(X[:, -1] > -0.5, 10.0, 0.0)  # The median is 10.
    fit = lambda how: HBoost(objective="l1", boost_from=how, n_estimators=100).fit(X, y).predict(X)[:, 0]  # noqa: E731
    zeros, tens = X[:, -1, 0] < -0.7, X[:, -1, 0] > -0.3
    assert (fit("auto")[zeros] > 0.01).all()
    assert (fit("zero")[zeros] == 0).all()
    np.testing.assert_allclose(fit("zero")[tens], 10, atol=0.1)


def test_a_number_is_in_the_units_of_the_target():
    y, log = np.exp(VALUES / 9)[:, None], (np.log, np.exp)
    np.testing.assert_allclose(start(y, boost_from=2.0, transform=log), 2, rtol=1e-6)
    with pytest.raises(ValueError, match="transform has no finite value"), np.errstate(divide="ignore"):
        start(y, boost_from="zero", transform=log)


def test_with_a_baseline_it_is_the_usual_deviation():
    X = np.arange(8.0)[:, None, None] + np.zeros((8, 4, 1))
    y = X[:, -1] + VALUES[:, None]
    for how, want in (("zero", 0), ("mode", 0), ("median", 1), (2, 2)):
        pred = HBoost(n_estimators=0, baseline="last", boost_from=how).fit(X, y).predict(X)
        np.testing.assert_allclose(pred, X[:, -1] + want)


def test_normalising_allows_only_what_moves_with_the_window():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 12, 1)) + 5
    fit = lambda how: HBoost(n_estimators=2, normalize="mean", boost_from=how).fit(X, X[:, -1])  # noqa: E731
    fit("mean"), fit("median")
    for how in ("zero", "mode", 3.0):
        with pytest.raises(ValueError, match="normalize"):
            fit(how)


@pytest.mark.parametrize("wrong", ["average", None, np.nan, np.inf, True, [0]])
def test_unknown_starts_are_refused(wrong):
    with pytest.raises(ValueError, match="boost_from"):
        start(VALUES[:, None], boost_from=wrong)


def test_it_cannot_go_with_starting_values():
    X, y = np.zeros((8, 4, 1)), VALUES[:, None]
    with pytest.raises(ValueError, match="boost_from"):
        HBoost(boost_from="zero").fit(X, y, init_score=y)
    with pytest.raises(ValueError, match="boost_from"):
        HBoostClassifier(boost_from="majority").fit(X, y > 0, init_score=np.zeros((8, 1, 2)))


LABELS = np.array(["b"] * 6 + ["c"] * 3 + ["a"])


def shares(y=LABELS, weight=None, **params):
    X = np.zeros((len(y), 4, 1))
    model = HBoostClassifier(n_estimators=0, **params).fit(X, y[:, None], sample_weight=weight)
    return model.predict_proba(X)[0, 0]


def test_classes_start_from_their_shares_or_from_the_most_or_least_common_one():
    np.testing.assert_allclose(shares(), [0.1, 0.6, 0.3], rtol=1e-5)
    np.testing.assert_array_equal(shares(boost_from="prior"), shares())
    sure = [1 / 1.002, 0.001 / 1.002]
    np.testing.assert_allclose(shares(boost_from="majority"), [sure[1], sure[0], sure[1]], rtol=1e-4)
    np.testing.assert_allclose(shares(boost_from="minority"), [sure[0], sure[1], sure[1]], rtol=1e-4)


def test_the_most_and_least_common_class_depend_on_sample_weights_but_not_on_class_weights():
    weight = np.where(LABELS == "c", 5.0, 1.0)
    assert shares(boost_from="majority", weight=weight).argmax() == 2
    for how, want in (("majority", 1), ("minority", 0)):
        assert shares(boost_from=how, class_weight="balanced").argmax() == want
        assert shares(boost_from=how, class_weight={"a": 100}).argmax() == want


def test_a_class_that_never_occurs_is_not_the_minority():
    assert shares(boost_from="minority", classes=["a", "b", "c", "d"]).argmax() == 0


@pytest.mark.parametrize("boost_from", ["majority", "minority"])
@pytest.mark.parametrize("objective", ["log_loss", "focal", "opposite_penalty", "wrong_side"])
def test_classes_are_learnt_from_any_start(boost_from, objective):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1500, 6, 1))
    y = np.digitize(X[:, -1], [-1.0, 0.8]) - 1
    model = HBoostClassifier(objective=objective, boost_from=boost_from, n_estimators=150, learning_rate=0.1)
    assert (model.fit(X[:1200], y[:1200]).predict(X[1200:]) == y[1200:]).mean() > 0.95


def test_numbers_and_classes_have_starts_of_their_own():
    X, y = np.zeros((8, 4, 1)), VALUES[:, None]
    for how in ("prior", "majority", "minority"):
        with pytest.raises(ValueError, match="boost_from"):
            HBoost(boost_from=how).fit(X, y)
    for how in ("auto", "zero", "mean", 1.0, None):
        with pytest.raises(ValueError, match="boost_from"):
            HBoostClassifier(boost_from=how).fit(X, y > 0)


def test_classifiers_keep_it(tmp_path):
    X, y = np.random.default_rng(5).normal(size=(60, 4, 1)), np.resize([0, 1, 1], 60)[:, None]
    for model in (
        HBoostClassifier(n_estimators=2, normalize="mean", boost_from="minority"),
        HBoostExceedance([0.5], n_estimators=2, boost_from="majority"),
    ):
        model.fit(X, y).save(tmp_path / "m.json")
        copy = type(model).load(tmp_path / "m.json")
        assert copy.boost_from == model.boost_from
        assert "boost_from" in repr(model)
        np.testing.assert_array_equal(copy.predict_proba(X), model.predict_proba(X))
    old = HBoostClassifier(n_estimators=2).fit(X, y)
    state = old._state()
    del state["boost_from"]
    assert HBoostClassifier._from_state(state).fit(X, y).boost_from == "prior"


def test_saved_models_keep_it_and_older_ones_load(tmp_path):
    X, y = np.zeros((8, 4, 1)), VALUES[:, None]
    model = HBoost(n_estimators=0, boost_from=2.5).fit(X, y)
    model.save(tmp_path / "m.json")
    copy = HBoost.load(tmp_path / "m.json")
    assert copy.boost_from == 2.5
    np.testing.assert_array_equal(copy.predict(X), model.predict(X))
    state = model._state()
    del state["boost_from"]
    core = state["_model"]
    assert '"boost_from":{"value":2.5},' in core
    state["_model"] = core.replace('"boost_from":{"value":2.5},', "")
    old = HBoost._from_state(state)
    assert old.boost_from == "auto"
    np.testing.assert_array_equal(old.predict(X), model.predict(X))


def test_the_levels_of_a_thief_add_up_to_the_start():
    rng = np.random.default_rng(2)
    X, y = np.zeros((40, 48, 1)), rng.normal(size=(40, 24)) + 5
    transform = (lambda v: v + 100, lambda v: v - 100)
    for extra in ({}, dict(transform=transform)):
        for how, want in (("zero", 0), (3.0, 3)):
            thief = Thief(HBoost(n_estimators=0, boost_from=how, **extra), PEAK).fit(X, y)
            np.testing.assert_allclose(thief.predict(X), want, atol=1e-4)
            assert thief.models_["blocks"].boost_from == thief.models_["steps"].boost_from == "zero"
    with pytest.raises(ValueError, match="normalize"):
        Thief(HBoost(boost_from="zero", normalize="mean"), PEAK).fit(X, y)
    with pytest.raises(ValueError, match="normalize"):
        Thief(HBoost(normalize="mean"), PEAK, levels={"direct": {"boost_from": "zero"}}).fit(X, y)


def test_tuning_it_needs_a_metric_when_targets_are_balanced():
    pytest.importorskip("sklearn")
    X = np.random.default_rng(3).normal(size=(200, 6, 2))
    space = {"boost_from": ["auto", "zero"]}
    model = HBoost(n_estimators=2)
    tune(model, X, X[:, -1:, :1], method="grid", space=space, cv=2)
    with pytest.raises(ValueError, match="scoring"):
        tune(model, X, X[:, -1:], method="grid", space=space, cv=2)
