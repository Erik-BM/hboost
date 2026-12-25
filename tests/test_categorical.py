import pickle

import numpy as np
import pytest
from hboost import Ensembler, HBoost, HBoostClassifier, Thief, make_windows
from hboost._encode import Encoders
from hboost._windows import compact

PEAK = [0] * 8 + [1] * 12 + [0] * 4
EFFECT = np.random.default_rng(5).permutation(np.linspace(-5, 5, 30))


def shops(n=900, seed=0):
    """Targets that depend on a category without any order, once in the past and once ahead."""
    rng = np.random.default_rng(seed)
    X = np.dstack([rng.normal(size=(n, 24)), np.repeat(rng.integers(0, 30, (n, 1)), 24, 1)])
    F = np.dstack([rng.normal(size=(n, 24)), np.repeat(rng.integers(0, 30, (n, 1)), 24, 1)])
    y = EFFECT[X[:, -1:, 1].astype(int)] + 0.5 * EFFECT[F[:, :, 1].astype(int)] + F[:, :, 0]
    return X.astype(np.float32), y[:, :, None], F.astype(np.float32)


def small(cls=HBoost, **params):
    return cls(**dict(strategy="step", n_estimators=40, learning_rate=0.2, max_leaves=8) | params)


def both(encoding, **params):
    return dict(categorical={1: encoding}, categorical_future={1: encoding}) | params


def error(model, data):
    X, y, F = data
    model.fit(X[:600], y[:600], X_future=F[:600])
    return np.abs(model.predict(X[600:], X_future=F[600:]) - y[600:]).mean()


def test_encodings_beat_reading_the_codes_as_numbers():
    data = shops()
    plain = error(small(), data)
    assert error(small(**both("fourier", fourier_dim=16)), data) < 0.8 * plain
    assert error(small(**both(lambda c: EFFECT[c.astype(int)])), data) < 0.4 * plain


def test_fourier_features_have_the_chosen_size_and_tell_categories_apart():
    X, y, F = shops()
    model = small(**both("fourier", fourier_dim=512))
    enc = Encoders.fit(model, X, F)
    table = np.array(enc.past[0]["table"])
    assert table.shape == (30, 512)
    # The products approximate a kernel: 1 for the same category, exp(-1) for any other.
    product = table @ table.T
    np.testing.assert_allclose(np.diag(product), 1, atol=0.2)
    np.testing.assert_allclose(product[~np.eye(30, dtype=bool)].mean(), np.exp(-1), atol=0.05)
    again = Encoders.fit(model, X, F)
    np.testing.assert_array_equal(again.past[0]["table"], table)
    other = Encoders.fit(small(**both("fourier", fourier_dim=512, seed=1)), X, F)
    assert not np.allclose(other.past[0]["table"], table)
    assert enc.apply(X, F)[0].shape == (900, 24, 2 + 511)


def test_what_each_encoding_puts_in_the_columns():
    X = np.array([5, 2, 2, np.nan, 9, 2], np.float32).reshape(6, 1, 1)
    get = lambda how, X_new=X: (  # noqa: E731
        Encoders.fit(HBoost(categorical={0: how}), X, None).apply(X_new, None)[0][:, 0]
    )
    nan = np.nan
    np.testing.assert_array_equal(get("ordinal")[:, 0], [1, 0, 0, nan, 2, 0])
    np.testing.assert_allclose(get("count")[:, 0], [0.2, 0.6, 0.6, nan, 0.2, 0.6])
    np.testing.assert_array_equal(
        get("onehot"), [[0, 1, 0], [1, 0, 0], [1, 0, 0], [nan] * 3, [0, 0, 1], [1, 0, 0]]
    )
    np.testing.assert_array_equal(get(lambda c: np.stack([c, -c], 1))[0], [5, -5])
    # A category that training never saw counts as missing.
    assert np.isnan(get("onehot", X + 1)).all()


def test_other_features_keep_their_numbers():
    X, y, F = shops()
    swap = X[:, :, ::-1]
    model = small(
        categorical={0: "onehot"}, categorical_future={1: "fourier"}, target_features=[1],
        normalize="mean", normalize_future={0: 1}, monotone_future={0: -1},
    ).fit(swap, y, X_future=F)  # fmt: skip
    up = F.copy()
    up[:, :, 0] += 1
    # The target rises with this input, so only the constraint keeps the forecast from rising.
    assert (model.predict(swap, X_future=up) <= model.predict(swap, X_future=F) + 1e-4).all()
    found = model.feature_importances()
    past = [f for f in found if f["kind"] == "past"]
    assert {f["feature"] for f in found if "feature" in f} <= {0, 1}
    assert past and all(("encoding" in f) == (f["feature"] == 0) for f in past)
    assert max(f["encoding"] for f in past if "encoding" in f) > 0


def test_encoded_columns_are_not_normalised():
    X, y, F = shops()
    model = small(**both("onehot", normalize="median"))
    model.fit(X, y, X_future=F)
    X2, F2 = model._encoders.apply(X, F)
    scaled, _ = model._scaled_inputs(model._scaler, model._scaler.levels(X2), X2, F2, 24)
    np.testing.assert_array_equal(scaled[:, :, 1:], X2[:, :, 1:])
    assert not np.allclose(scaled[:, :, 0], X2[:, :, 0])


def test_overlapping_windows_stay_shared():
    series = np.column_stack([np.arange(500.0), np.arange(500) // 24 % 7])
    w = make_windows(series, 48, 24, stride=6, targets=[0], future=series[:, 1:])
    model = HBoost(categorical=[1], categorical_future=[0], fourier_dim=4)
    X, F = Encoders.fit(model, w.X, w.X_future).apply(w.X, w.X_future)
    assert compact(X)[4] == compact(F)[4] == 6 and X.shape[2] == 5
    model = small(categorical=[1], early_stopping_rounds=5).fit(w.X, w.y)
    # Copies hide their spacing, which would drop 23 windows.
    assert model.n_train_ == len(w.X) - model.n_validation_ - 3


@pytest.mark.parametrize("wrap", [lambda m: m, lambda m: Thief(m, PEAK), lambda m: Ensembler(m, PEAK)])
def test_wrappers_saving_and_pickling(wrap, tmp_path):
    X, y, F = shops(300)
    for how in ("fourier", np.negative):
        model = wrap(small(**both(how, n_estimators=10))).fit(X, y, X_future=F)
        want = model.predict(X, X_future=F)
        assert want.shape == y.shape
        model.save(tmp_path / "model.json")
        for copy in (type(model).load(tmp_path / "model.json"), pickle.loads(pickle.dumps(model))):
            np.testing.assert_array_equal(copy.predict(X, X_future=F), want)


def test_the_classifier_takes_categories_too():
    X, y, F = shops()
    label = np.sign(y).astype(int)
    model = small(HBoostClassifier, **both("fourier", fourier_dim=16)).fit(
        X[:600], label[:600], X_future=F[:600]
    )
    assert (model.predict(X[600:], X_future=F[600:]) == label[600:]).mean() > 0.8


@pytest.mark.parametrize(
    "params, message",
    [
        (dict(categorical={5: "onehot"}), "categorical names"),
        (dict(categorical={1: "hash"}), "unknown encoding"),
        (dict(categorical=[1], fourier_dim=0), "fourier_dim"),
        (dict(categorical={1: lambda c: c[:2]}), "one row for each"),
        (dict(categorical={1: lambda c: c / 0}), "finite"),
        (dict(categorical=[1], monotone={1: 1}), "monotone"),
        (dict(categorical=[0], baseline="last"), "target"),
        (dict(categorical=[0], normalize="mean"), "target"),
        (dict(categorical=[1], normalize="mean", normalize_future={0: 1}), "normalize_future"),
        (dict(categorical_future=[1], normalize="mean", normalize_future={1: 0}), "normalize_future"),
    ],
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_settings_that_do_not_fit_are_rejected(params, message):
    X, y, F = shops(100)
    with pytest.raises(ValueError, match=message):
        small(**params).fit(X, y, X_future=F)
    with pytest.raises(ValueError, match="expected 2"):
        small(categorical=[1]).fit(X, y).predict(X[:, :, :1])


def test_constraints_may_be_an_array():
    X, y, F = shops()
    given = [
        small(**both("onehot"), n_estimators=5, monotone=kind([1, 0]), monotone_future=kind([1, 0]))
        .fit(X, y, X_future=F)
        .predict(X, X_future=F)
        for kind in (list, np.array)
    ]
    np.testing.assert_array_equal(*given)
