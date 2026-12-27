//! `colsample_gain`: most rounds only look at the columns that gained the most so far.

mod common;

use common::noise;
use hboost_core::*;

const SCREENED: f64 = 0.2;

fn data<'a>(x: &'a Windows, y: &'a [f32], horizon: usize) -> FitData<'a> {
    FitData {
        x,
        future: None,
        y,
        weight: None,
        init: None,
        horizon,
        n_targets: 1,
    }
}

fn train(p: &Params, d: &FitData) -> Model {
    fit(p, d, None, &mut |_| true).unwrap()
}

/// `n` windows of `t` lags of noise.
fn windows(n: usize, t: usize, seed: u64) -> (Vec<f32>, Windows) {
    let raw = noise(n * t, seed);
    (raw.clone(), Windows::new(raw, 1, n, t, t).unwrap())
}

/// How many splits each column has after `rounds` rounds.
fn splits(p: &Params, d: &FitData, rounds: usize) -> Vec<(Feature, usize)> {
    let p = Params {
        n_estimators: rounds,
        ..p.clone()
    };
    let importance = train(&p, d).importance();
    importance.iter().map(|i| (i.feature, i.splits)).collect()
}

/// The columns that the trees of round `round` split on. Later rounds leave earlier ones alone.
fn columns_of(p: &Params, d: &FitData, round: usize) -> Vec<Feature> {
    let before = splits(p, d, round - 1);
    let mut after = splits(p, d, round);
    after.retain(|(f, n)| !before.contains(&(*f, *n)));
    after.into_iter().map(|(f, _)| f).collect()
}

fn lag(feature: &Feature) -> usize {
    match feature {
        Feature::Past { lag, .. } => *lag,
        _ => panic!("not a lag: {feature:?}"),
    }
}

/// Every setup in which a round grows more than one tree or trees see different rows.
fn setups() -> Vec<Params> {
    let base = Params {
        n_estimators: 25,
        learning_rate: 0.2,
        max_leaves: 6,
        min_samples_leaf: 5,
        colsample_gain: SCREENED,
        ..Params::default()
    };
    let step = Params {
        strategy: Strategy::Step,
        seasonal_lags: vec![3],
        ..base.clone()
    };
    vec![
        base.clone(),
        step.clone(),
        Params {
            neighbors: (1, 1),
            ..step.clone()
        },
        Params {
            colsample: 0.5,
            colsample_split: 0.8,
            subsample: 0.7,
            random_strength: 1.0,
            ..step
        },
        Params {
            strategy: Strategy::Causal,
            ..base
        },
    ]
}

#[test]
fn only_every_tenth_round_sees_all_columns() {
    let (n, t) = (400, 50);
    let (_, x) = windows(n, t, 1);
    let y = noise(n, 2);
    let d = data(&x, &y, 1);
    let p = Params {
        max_leaves: 40,
        min_samples_leaf: 2,
        colsample_gain: SCREENED,
        ..Params::default()
    };
    let used = |round| columns_of(&p, &d, round).len();
    for round in [1, 11] {
        assert!(used(round) > 15, "round {round}: {}", used(round));
    }
    for round in [2, 3, 10, 12] {
        assert!((1..=10).contains(&used(round)), "{round}: {}", used(round));
    }
}

#[test]
fn it_does_not_thin_out_columns_that_colsample_already_left_out() {
    let (n, t) = (400, 50);
    let (_, x) = windows(n, t, 1);
    let y = noise(n, 2);
    let d = data(&x, &y, 1);
    let with = |colsample, colsample_gain| Params {
        n_estimators: 15,
        max_leaves: 40,
        min_samples_leaf: 2,
        colsample,
        colsample_gain,
        ..Params::default()
    };
    // A fifth of all 50 columns, not of the 25 drawn for the tree.
    let used = columns_of(&with(0.5, SCREENED), &d, 2).len();
    assert!((6..=10).contains(&used), "{used}");
    // With no more columns than that to begin with, none is left out.
    let forecast = |p: &Params| train(p, &d).predict(&x, None).unwrap();
    assert_eq!(forecast(&with(0.2, SCREENED)), forecast(&with(0.2, 1.0)));
}

#[test]
fn columns_that_gained_the_most_stay_available() {
    // Three of 60 lags matter. Drawn at random, a tree would see all three once in 150 rounds.
    let (n, t) = (500, 60);
    let (raw, x) = windows(n, t, 3);
    let strong = [7, 31, 52];
    let y: Vec<f32> = raw
        .chunks(t)
        .map(|w| strong.iter().map(|l| w[t - 1 - l]).sum())
        .collect();
    let d = data(&x, &y, 1);
    let p = Params {
        colsample_gain: SCREENED,
        ..Params::default()
    };
    for round in 2..=10 {
        let used: Vec<usize> = columns_of(&p, &d, round).iter().map(lag).collect();
        assert!(strong.iter().all(|l| used.contains(l)), "{round}: {used:?}");
    }
}

#[test]
fn some_columns_are_drawn_at_random() {
    // Nothing but noise, so a column can only get in by chance once ten others have gained.
    let (n, t) = (300, 100);
    let (_, x) = windows(n, t, 4);
    let y = noise(n, 5);
    let d = data(&x, &y, 1);
    let p = Params {
        max_leaves: 40,
        min_samples_leaf: 2,
        colsample_gain: SCREENED,
        ..Params::default()
    };
    let known: Vec<Feature> = splits(&p, &d, 1).into_iter().map(|s| s.0).collect();
    let new = |round| columns_of(&p, &d, round).iter().any(|f| !known.contains(f));
    assert!((2..=10).any(new));
}

#[test]
fn a_round_without_splits_does_not_hide_the_columns_it_left_out() {
    // One tree settles the first lag, after which only another one, not known to matter, is left.
    let (n, t) = (200, 60);
    for seed in 0..5 {
        let (raw, x) = windows(n, t, 10 + seed);
        let on = |w: &[f32], lag: usize| f32::from(w[t - 1 - lag] > 0.5);
        let y: Vec<f32> = raw
            .chunks(t)
            .map(|w| 10.0 * on(w, 20) + on(w, 40))
            .collect();
        let p = Params {
            n_estimators: 100,
            learning_rate: 1.0,
            lambda_l2: 0.0,
            max_leaves: 2,
            max_bins: 254,
            linear_leaves: false,
            min_split_gain: 12.0,
            colsample_gain: 0.05,
            seed,
            ..Params::default()
        };
        let m = train(&p, &data(&x, &y, 1));
        let pred = m.predict(&x, None).unwrap();
        let worst = (pred.iter().zip(&y)).fold(0.0f32, |a, (p, y)| a.max((p - y).abs()));
        assert!(worst < 0.2, "seed {seed}: {worst}");
        // Once no column at all is left to split on, training ends.
        assert!(m.n_rounds() < 12, "seed {seed}: {} rounds", m.n_rounds());
    }
}

#[test]
fn causal_steps_do_not_learn_which_columns_later_steps_use() {
    let (n, t, h) = (150, 30, 3);
    let (raw, x) = windows(n, t, 21);
    let e = noise(n * h, 22);
    let y: Vec<f32> = (0..n * h)
        .map(|i| (1 + i % h) as f32 * raw[i / h * t + 5 * (i % h)] + e[i])
        .collect();
    let p = Params {
        strategy: Strategy::Causal,
        n_estimators: 15,
        min_samples_leaf: 5,
        colsample_gain: SCREENED,
        ..Params::default()
    };
    let early = |steps: usize| -> Vec<f32> {
        let y: Vec<f32> = y.chunks(h).flat_map(|w| w[..steps].to_vec()).collect();
        let pred = train(&p, &data(&x, &y, steps)).predict(&x, None).unwrap();
        pred.chunks(steps).map(|w| w[0]).collect()
    };
    // Sums over more outputs round differently.
    let differ = |(a, b): (&f32, &f32)| (a - b).abs() > 1e-5;
    assert!(!early(1).iter().zip(&early(3)).any(differ));
}

#[test]
fn models_do_not_depend_on_the_number_of_threads() {
    let (n, t, h) = (300, 40, 4);
    let (_, x) = windows(n, t, 31);
    let y = noise(n * h, 32);
    for p in setups() {
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let pool = pool.build().unwrap();
            pool.install(|| train(&p, &data(&x, &y, h)).to_json())
        };
        let one = run(1);
        assert!(one == run(3) && one == run(8), "{:?}", p.strategy);
    }
}

#[test]
fn saved_models_forecast_the_same() {
    let (n, t, h) = (200, 40, 4);
    let (_, x) = windows(n, t, 41);
    let y = noise(n * h, 42);
    for p in setups() {
        let mut last = 0.0;
        let d = data(&x, &y, h);
        let m = fit(&p, &d, Some(&d), &mut |s| {
            last = s.eval_loss.unwrap();
            true
        });
        let m = m.unwrap();
        let again = Model::from_json(&m.to_json()).unwrap();
        let pred = m.predict(&x, None).unwrap();
        assert_eq!(pred, again.predict(&x, None).unwrap());
        let sse: f64 = pred
            .iter()
            .zip(&y)
            .map(|(p, y)| ((p - y) as f64).powi(2))
            .sum();
        assert!((sse / y.len() as f64 - last).abs() < 1e-6);
    }
}

#[test]
fn it_is_off_by_default_and_in_models_saved_without_it() {
    let (n, t, h) = (200, 40, 4);
    let (_, x) = windows(n, t, 51);
    let y = noise(n * h, 52);
    for p in setups() {
        let off = Params {
            colsample_gain: Params::default().colsample_gain,
            ..p.clone()
        };
        let m = train(&off, &data(&x, &y, h));
        assert_ne!(m.to_json(), train(&p, &data(&x, &y, h)).to_json());
        let json = m.to_json();
        let old = json.replace("\"colsample_gain\":1.0,", "");
        assert_ne!(json, old);
        assert_eq!(Model::from_json(&old).unwrap().to_json(), json);
    }
}

#[test]
fn fractions_outside_zero_to_one_are_refused() {
    let (_, x) = windows(20, 4, 61);
    let y = noise(20, 62);
    for colsample_gain in [0.0, -0.1, 1.1, f64::NAN] {
        let p = Params {
            colsample_gain,
            ..Params::default()
        };
        let e = fit(&p, &data(&x, &y, 1), None, &mut |_| true).unwrap_err();
        assert!(e.to_string().contains("colsample_gain"), "{e}");
    }
}
