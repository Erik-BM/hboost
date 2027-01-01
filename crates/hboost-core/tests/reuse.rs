mod common;

use common::noise;
use hboost_core::*;

const LENGTH: usize = 24;
const HORIZON: usize = 6;

/// Overlapping windows of two inputs with a known one, and targets that depend on them.
struct Series {
    x: Windows,
    future: Windows,
    y: Vec<f32>,
}

impl Series {
    fn new(n: usize, seed: u64) -> Self {
        let past = noise((n + LENGTH - 1) * 2, seed);
        let known = noise(n + HORIZON - 1, seed + 1);
        let y = (0..n)
            .flat_map(|i| (0..HORIZON).map(move |h| (i, h)))
            .map(|(i, h)| past[(i + LENGTH - 1 - h) * 2] + 2.0 * known[i + h])
            .collect();
        Self {
            x: Windows::new(past, 2, n, LENGTH, 1).unwrap(),
            future: Windows::new(known, 1, n, HORIZON, 1).unwrap(),
            y,
        }
    }

    fn data(&self) -> FitData<'_> {
        FitData {
            x: &self.x,
            future: Some(&self.future),
            y: &self.y,
            weight: None,
            init: None,
            horizon: HORIZON,
            n_targets: 1,
        }
    }
}

fn small() -> Params {
    Params {
        n_estimators: 25,
        learning_rate: 0.3,
        max_leaves: 6,
        min_samples_leaf: 5,
        rolling_windows: vec![6],
        early_stopping_rounds: 5,
        ..Params::default()
    }
}

fn cases() -> Vec<Params> {
    let step = Params {
        strategy: Strategy::Step,
        seasonal_lags: vec![12],
        ..small()
    };
    vec![
        small(),
        Params {
            strategy: Strategy::Causal,
            n_estimators: 8,
            ..small()
        },
        step.clone(),
        Params {
            neighbors: (1, 2),
            ..step
        },
        Params {
            linear_leaves: false,
            ..small()
        },
    ]
}

/// Changes nothing that shapes preparation.
fn other_trees(p: &Params) -> Params {
    Params {
        max_leaves: 12,
        learning_rate: 0.1,
        subsample: 0.8,
        colsample: 0.7,
        sketch_dim: 2,
        early_stopping_rounds: 0,
        ..p.clone()
    }
}

#[test]
fn fits_from_one_prepared_equal_separate_fits() {
    let (train, eval) = (Series::new(300, 1), Series::new(80, 5));
    let (train, eval) = (train.data(), eval.data());
    for params in cases() {
        let prepared = Prepared::new(&params, &train, Some(&eval)).unwrap();
        // The first again at the end: training leaves the prepared data as it was.
        for p in [&params, &other_trees(&params), &params] {
            let shared = fit_prepared(p, &prepared, &train, Some(&eval), &mut |_| true).unwrap();
            let own = fit(p, &train, Some(&eval), &mut |_| true).unwrap();
            assert_eq!(shared.to_json(), own.to_json(), "{p:?}");
        }
    }
}

#[test]
fn what_depends_on_the_targets_is_found_in_every_fit() {
    let mut series = Series::new(200, 2);
    let params = Params {
        early_stopping_rounds: 0,
        ..small()
    };
    let prepared = Prepared::new(&params, &series.data(), None).unwrap();
    series.y.iter_mut().for_each(|y| *y = 3.0 * *y + 10.0);
    let p = Params {
        balance: 1,
        boost_from: BoostFrom::Median,
        ..params
    };
    let shared = fit_prepared(&p, &prepared, &series.data(), None, &mut |_| true).unwrap();
    let own = fit(&p, &series.data(), None, &mut |_| true).unwrap();
    assert_eq!(shared.to_json(), own.to_json());
}

#[test]
fn a_fit_that_would_prepare_other_data_is_refused() {
    let series = Series::new(100, 3);
    let params = Params {
        strategy: Strategy::Step,
        early_stopping_rounds: 0,
        ..small()
    };
    let prepared = Prepared::new(&params, &series.data(), None).unwrap();
    type Change = (&'static str, fn(&mut Params));
    let changes: [Change; 10] = [
        ("max_bins", |p| p.max_bins = 32),
        ("seed", |p| p.seed = 1),
        ("strategy", |p| p.strategy = Strategy::Trajectory),
        ("rolling_windows", |p| p.rolling_windows = vec![12]),
        ("rolling_stats", |p| p.rolling_stats = vec![Stat::Max]),
        ("seasonal_lags", |p| p.seasonal_lags = vec![12]),
        ("neighbors", |p| p.neighbors = (1, 0)),
        ("linear_leaves", |p| p.linear_leaves = false),
        ("objective", |p| p.objective = Objective::L1),
        ("objective", |p| {
            p.objective = Objective::Quantile(vec![0.5])
        }),
    ];
    for (name, change) in changes {
        let mut p = params.clone();
        change(&mut p);
        let refused = fit_prepared(&p, &prepared, &series.data(), None, &mut |_| true);
        let message = refused.unwrap_err().0;
        assert!(message.contains(name), "{name}: {message}");
    }
}

#[test]
fn data_of_another_shape_is_refused() {
    let (series, longer, eval) = (Series::new(100, 3), Series::new(101, 3), Series::new(40, 4));
    let params = Params {
        early_stopping_rounds: 0,
        ..small()
    };
    let (train, eval) = (series.data(), eval.data());
    let prepared = Prepared::new(&params, &train, Some(&eval)).unwrap();
    let without_future = FitData {
        future: None,
        ..train
    };
    let shorter_horizon = FitData {
        horizon: 3,
        n_targets: 2,
        ..train
    };
    let others = [
        (longer.data(), Some(eval)),
        (without_future, Some(eval)),
        (shorter_horizon, Some(eval)),
        (train, Some(train)),
        (train, None),
    ];
    for (train, eval) in others {
        let refused = fit_prepared(&params, &prepared, &train, eval.as_ref(), &mut |_| true);
        assert!(refused.unwrap_err().0.contains("prepared"));
    }
}
