//! Bids: targets and forecasts are logarithms of prices, and a bid earns itself if it is accepted.

mod common;

use common::noise;
use hboost_core::*;

const N: usize = 600;
const S: f32 = 0.15;

/// Logarithms of `n` log-normal prices with these medians.
fn thresholds(median: impl Fn(usize) -> f32, n: usize, seed: u64) -> Vec<f32> {
    let (a, b) = (noise(n, seed), noise(n, seed + 100));
    (0..n)
        .map(|i| {
            let normal = (-2.0 * (1.0 - a[i]).ln()).sqrt() * (std::f32::consts::TAU * b[i]).cos();
            median(i).ln() + 0.3 * normal
        })
        .collect()
}

/// Windows of one step and one feature.
fn windows(x: Vec<f32>) -> Windows {
    let n = x.len();
    Windows::new(x, 1, n, 1, 1).unwrap()
}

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

fn bids() -> Params {
    Params {
        objective: Objective::Bid(S),
        ..Params::default()
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// The smoothed revenue of the bid `exp(p)` at the threshold `exp(y)`.
fn revenue(p: f64, y: f64) -> f64 {
    p.exp() * sigmoid((y - p) / S as f64)
}

/// The logarithm of the multiple of the reference prices that earns the most.
fn best_multiple(y: &[f32], reference: &[f32], weight: &[f32]) -> f64 {
    let total = |f: f64| -> f64 {
        (0..y.len())
            .map(|i| {
                let r = reference[i] as f64;
                weight[i] as f64 * revenue(r.ln() + f, y[i] as f64)
            })
            .sum()
    };
    let grid = (-3000..4000).map(|i| i as f64 / 1000.0);
    grid.max_by(|&a, &b| total(a).total_cmp(&total(b))).unwrap()
}

#[test]
fn a_leaf_takes_a_newton_step() {
    let x = windows(vec![0.0; N]);
    let y = thresholds(|i| if i % 2 == 0 { 1.0 } else { 4.0 }, N, 1);
    let weight: Vec<f32> = (0..N).map(|i| 1.0 + (i % 2 * 2 + i % 3) as f32).collect();
    let (start, rate) = (0.5_f32.ln(), 0.5);
    let p = Params {
        n_estimators: 1,
        learning_rate: rate,
        lambda_l2: 0.0,
        linear_leaves: false,
        boost_from: BoostFrom::Value(start),
        ..bids()
    };
    let d = FitData {
        weight: Some(&weight),
        ..data(&x, &y, 1)
    };
    let got = fit(&p, &d, None, &mut |_| true).unwrap();
    let got = got.predict(&x, None).unwrap();

    let (mut g, mut h) = (0.0, 0.0);
    for (&y, &w) in y.iter().zip(&weight) {
        let (p, s, w) = (start as f64, S as f64, w as f64);
        let (b, sigma) = (p.exp(), sigmoid((y as f64 - p) / s));
        let q = sigma * (1.0 - sigma);
        g += w * -b * (sigma - q / s);
        h += w * (-b * (sigma - 2.0 * q / s + q * (1.0 - 2.0 * sigma) / (s * s))).max(b);
    }
    let want = start as f64 - g / h * rate as f64;
    for got in got {
        assert!((got as f64 - want).abs() < 1e-4, "{got} {want}");
    }
}

#[test]
fn training_starts_from_the_best_constant_bid() {
    let x = windows(vec![0.0; N]);
    // The mean price and the median are far from the best bid.
    let y = thresholds(|i| if i % 5 < 3 { 1.0 } else { 4.0 }, N, 2);
    let weight: Vec<f32> = (0..N).map(|i| 1.0 + (i % 3) as f32).collect();
    let p = Params {
        n_estimators: 0,
        ..bids()
    };
    let d = FitData {
        weight: Some(&weight),
        ..data(&x, &y, 1)
    };
    let m = fit(&p, &d, None, &mut |_| true).unwrap();
    let got = m.predict(&x, None).unwrap()[0] as f64;
    let want = best_multiple(&y, &vec![1.0; N], &weight);
    assert!((got - want).abs() < 0.02, "{got} {want}");
}

/// Reference prices of 1 and 20, and thresholds that are a large multiple of the low ones and a
/// small multiple of the high ones. Without counting the reference price, the large one would win.
fn referenced() -> (Vec<f32>, Vec<f32>) {
    let reference: Vec<f32> = (0..N)
        .map(|i| if i % 2 == 0 { 1.0 } else { 20.0 })
        .collect();
    let y = thresholds(|i| if i % 2 == 0 { 4.0 } else { 20.0 }, N, 3);
    (reference, y)
}

#[test]
fn with_a_baseline_training_starts_from_the_best_multiple() {
    let (reference, y) = referenced();
    let x = windows(reference.iter().map(|r| r.ln()).collect());
    let p = Params {
        n_estimators: 0,
        baseline: Baseline::Last,
        target_features: vec![0],
        ..bids()
    };
    let m = fit(&p, &data(&x, &y, 1), None, &mut |_| true).unwrap();
    let got = m.predict(&x, None).unwrap();
    let want = best_multiple(&y, &reference, &vec![1.0; N]);
    assert!(want < 0.5, "{want}");
    for (got, r) in got.iter().zip(&reference) {
        let got = (got - r.ln()) as f64;
        assert!((got - want).abs() < 0.02, "{got} {want}");
    }
}

#[test]
fn with_an_init_score_training_starts_from_the_best_multiple() {
    let x = windows(vec![0.0; N]);
    let (reference, y) = referenced();
    // The second reference is far above every threshold.
    for reference in [reference, vec![200.0; N]] {
        let init: Vec<f32> = reference.iter().map(|r| r.ln()).collect();
        let p = Params {
            n_estimators: 0,
            ..bids()
        };
        let d = FitData {
            init: Some(&init),
            ..data(&x, &y, 1)
        };
        let m = fit(&p, &d, None, &mut |_| true).unwrap();
        let got = m.predict_from(&x, None, Some(&init)).unwrap();
        let want = best_multiple(&y, &reference, &vec![1.0; N]);
        for (got, init) in got.iter().zip(&init) {
            let got = (got - init) as f64;
            assert!((got - want).abs() < 0.02, "{got} {want}");
        }
    }
}

#[test]
fn every_strategy_lowers_the_loss() {
    let horizon = 3;
    let feature: Vec<f32> = (0..N).map(|i| (i % 2) as f32).collect();
    let x = windows(feature);
    let median = |at: usize| {
        if (at / horizon).is_multiple_of(2) {
            10.0
        } else {
            40.0
        }
    };
    let mut y = thresholds(median, N * horizon, 4);
    y[4] = f32::NAN;
    let weight: Vec<f32> = (0..N * horizon).map(|i| 1.0 + (i % 3) as f32).collect();
    // Minus the weighted mean revenue of these forecasts.
    let loss = |pred: &[f32]| -> f64 {
        let seen = (0..y.len()).filter(|&at| !y[at].is_nan());
        let (sum, total) = seen.fold((0.0, 0.0), |(sum, total), at| {
            let w = weight[at] as f64;
            (sum - w * revenue(pred[at] as f64, y[at] as f64), total + w)
        });
        sum / total
    };
    let d = FitData {
        weight: Some(&weight),
        ..data(&x, &y, horizon)
    };
    for strategy in [Strategy::Trajectory, Strategy::Step, Strategy::Causal] {
        let p = Params {
            strategy,
            n_estimators: 60,
            learning_rate: 0.2,
            max_leaves: 4,
            ..bids()
        };
        let none = Params {
            n_estimators: 0,
            ..p.clone()
        };
        let start = fit(&none, &d, None, &mut |_| true).unwrap();
        let start = loss(&start.predict(&x, None).unwrap());
        let mut seen = vec![];
        let m = fit(&p, &d, None, &mut |r| {
            seen.push(r.train_loss);
            true
        })
        .unwrap();
        let last = *seen.last().unwrap();
        let got = loss(&m.predict(&x, None).unwrap());
        assert!(
            (last - got).abs() < 1e-3 * got.abs(),
            "{strategy:?}: {last} {got}"
        );
        assert!(
            start < 0.0 && last < 1.1 * start,
            "{strategy:?}: {start} {last}"
        );
    }
}

#[test]
fn training_ends_when_nothing_moves() {
    let x = windows(vec![0.0; N]);
    let y = thresholds(|i| if i % 2 == 0 { 1.0 } else { 4.0 }, N, 5);
    let p = Params {
        n_estimators: 500,
        learning_rate: 0.2,
        ..bids()
    };
    let mut seen = vec![];
    let m = fit(&p, &data(&x, &y, 1), None, &mut |r| {
        seen.push(r.train_loss);
        true
    })
    .unwrap();
    assert!(seen.iter().all(|&l| l < 0.0), "{seen:?}");
    assert!(m.n_rounds() < 500, "{} rounds", m.n_rounds());
}

#[test]
fn settings_that_mean_nothing_for_bids_are_refused() {
    let x = windows(vec![0.0; N]);
    let y = thresholds(|_| 2.0, N, 6);
    let error = |p: Params| {
        fit(&p, &data(&x, &y, 1), None, &mut |_| true)
            .unwrap_err()
            .0
    };
    for s in [0.0, 1.0, -0.1, 1.5, f32::NAN] {
        let p = Params {
            objective: Objective::Bid(s),
            ..Params::default()
        };
        assert!(error(p).contains("smoothing of bids"), "{s}");
    }
    let p = Params {
        balance: 1,
        ..bids()
    };
    assert!(error(p).contains("logarithms"));
}
