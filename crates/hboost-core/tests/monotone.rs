mod common;

use common::noise;
use hboost_core::*;

const T: usize = 4;
const H: usize = 3;
const N: usize = 500;

/// Windows of two features (the second with gaps) and one future feature.
struct Inputs {
    past: Vec<f32>,
    future: Vec<f32>,
}

impl Inputs {
    fn new(n: usize, seed: u64) -> Self {
        let mut past = noise(n * T * 2, seed);
        for v in past.iter_mut().skip(1).step_by(2) {
            if *v > 0.9 {
                *v = f32::NAN;
            }
        }
        let future = noise(n * H, seed + 1);
        Self { past, future }
    }

    fn windows(&self) -> (Windows, Windows) {
        let n = self.future.len() / H;
        (
            Windows::new(self.past.clone(), 2, n, T, T).unwrap(),
            Windows::new(self.future.clone(), 1, n, H, H).unwrap(),
        )
    }

    /// Wavy in the last value of the first feature and in the future one, so that a free model
    /// goes up and down; every step and the gappy feature have effects of their own.
    fn wavy(&self) -> Vec<f32> {
        let e = noise(self.future.len(), 9);
        (0..self.future.len())
            .map(|at| {
                let (i, h) = (at / H, at % H);
                let last = &self.past[i * T * 2 + (T - 1) * 2..][..2];
                let gap = if last[1].is_nan() { 1.0 } else { last[1] };
                let f = self.future[at];
                (9.0 * last[0]).sin() * (1.0 + h as f32) + 2.0 * last[0] + 3.0 * gap * f
                    - (8.0 * f).cos()
                    + 0.3 * e[at]
            })
            .collect()
    }

    /// Raises (or lowers) one kind of input a little everywhere.
    fn shifted(&self, future: bool, by: f32) -> Self {
        let mut out = Self {
            past: self.past.clone(),
            future: self.future.clone(),
        };
        if future {
            out.future.iter_mut().for_each(|v| *v += by);
        } else {
            out.past.iter_mut().step_by(2).for_each(|v| *v += by);
        }
        out
    }
}

fn train(p: &Params, inputs: &Inputs, y: &[f32]) -> Result<Model> {
    let (x, future) = inputs.windows();
    let d = FitData {
        x: &x,
        future: Some(&future),
        y,
        weight: None,
        init: None,
        horizon: H,
        n_targets: 1,
    };
    fit(p, &d, None, &mut |_| true)
}

fn base() -> Params {
    Params {
        n_estimators: 40,
        learning_rate: 0.2,
        max_leaves: 12,
        min_samples_leaf: 8,
        max_bins: 48,
        ..Params::default()
    }
}

/// Largest move against `sign` when the constrained input rises step by step, also beyond the
/// training range.
fn worst(m: &Model, future: bool, sign: f32) -> f32 {
    let probe = Inputs::new(60, 77);
    let at = |by: f32| {
        let (x, f) = probe.shifted(future, by).windows();
        m.predict(&x, Some(&f)).unwrap()
    };
    let grid: Vec<Vec<f32>> = (-30..=30).map(|k| at(k as f32 * 0.05)).collect();
    grid.windows(2)
        .flat_map(|w| w[0].iter().zip(&w[1]).map(|(a, b)| sign * (a - b)))
        .fold(0.0, f32::max)
}

fn setups() -> Vec<(&'static str, Params)> {
    let quantiles = Objective::Quantile(vec![0.1, 0.5, 0.9]);
    let rolling = vec![Stat::Mean, Stat::Std, Stat::Min, Stat::Max, Stat::Diff];
    let mut out = vec![];
    for (linear_leaves, extrapolate, line_trim) in [
        (false, false, 0.0),
        (false, true, 0.0),
        (true, false, 0.0),
        (true, true, 0.0),
        (true, false, 0.05),
        (true, true, 0.05),
    ] {
        let p = Params {
            linear_leaves,
            extrapolate,
            line_trim,
            ..base()
        };
        let step = Params {
            strategy: Strategy::Step,
            seasonal_lags: vec![2],
            ..p.clone()
        };
        out.extend([
            ("trajectory", p.clone()),
            (
                "trajectory, one-dimensional sketch",
                Params {
                    sketch_dim: 1,
                    rolling_windows: vec![3],
                    rolling_stats: rolling.clone(),
                    ..p.clone()
                },
            ),
            (
                "causal",
                Params {
                    strategy: Strategy::Causal,
                    objective: Objective::L1,
                    ..p
                },
            ),
            ("step", step.clone()),
            (
                "step, quantiles",
                Params {
                    objective: quantiles.clone(),
                    ..step.clone()
                },
            ),
            (
                "step, neighbours",
                Params {
                    neighbors: (1, 1),
                    ..step
                },
            ),
        ]);
    }
    out
}

#[test]
fn constrained_forecasts_never_move_the_wrong_way() {
    let inputs = Inputs::new(N, 5);
    let y = inputs.wavy();
    for (name, p) in setups() {
        let what = format!(
            "{name}, linear {}, extrapolate {}, line_trim {}",
            p.linear_leaves, p.extrapolate, p.line_trim
        );
        let free = train(&p, &inputs, &y).unwrap();
        for sign in [1i8, -1] {
            let s = sign as f32;
            assert!(worst(&free, false, s) > 0.1, "{what}: the test is too easy");
            assert!(worst(&free, true, s) > 0.1, "{what}: the test is too easy");
            let p = Params {
                monotone: vec![sign, 0],
                monotone_future: vec![-sign],
                ..p.clone()
            };
            let m = train(&p, &inputs, &y).unwrap();
            let (past, future) = (worst(&m, false, s), worst(&m, true, -s));
            assert!(
                past < 2e-5 && future < 2e-5,
                "{what}, {sign}: {past} {future}"
            );
        }
    }
}

#[test]
fn constraints_that_hold_in_the_data_cost_little_accuracy() {
    let inputs = Inputs::new(N, 6);
    let e = noise(N * H, 8);
    let y: Vec<f32> = (0..N * H)
        .map(|at| {
            let last = inputs.past[at / H * T * 2 + (T - 1) * 2];
            let f = inputs.future[at];
            4.0 * last * last - 3.0 * f + 2.0 * last * f + 0.2 * e[at]
        })
        .collect();
    let new = Inputs::new(300, 60);
    let (x, future) = new.windows();
    // One leaf of a trajectory settles all steps, so there constraints bind more often.
    for (strategy, limit) in [(Strategy::Step, 1.2), (Strategy::Trajectory, 1.7)] {
        for linear_leaves in [false, true] {
            let error = |monotone: Vec<i8>, monotone_future: Vec<i8>| {
                let p = Params {
                    strategy,
                    linear_leaves,
                    monotone,
                    monotone_future,
                    ..base()
                };
                let pred = train(&p, &inputs, &y).unwrap().predict(&x, Some(&future));
                let truth = (0..300 * H).map(|at| {
                    let last = new.past[at / H * T * 2 + (T - 1) * 2];
                    let f = new.future[at];
                    4.0 * last * last - 3.0 * f + 2.0 * last * f + 0.1
                });
                let sum: f32 = pred
                    .unwrap()
                    .iter()
                    .zip(truth)
                    .map(|(p, t)| (p - t).abs())
                    .sum();
                sum / (300 * H) as f32
            };
            let (free, held) = (error(vec![], vec![]), error(vec![1, 0], vec![-1]));
            assert!(
                held < limit * free,
                "{strategy:?} {linear_leaves}: {held} vs {free}"
            );
        }
    }
}

#[test]
fn impossible_constraints_are_rejected() {
    let inputs = Inputs::new(100, 7);
    let y = inputs.wavy();
    let refuses = |p: Params| train(&p, &inputs, &y).is_err();
    assert!(refuses(Params {
        monotone: vec![1],
        ..base()
    }));
    assert!(refuses(Params {
        monotone_future: vec![1, 0],
        ..base()
    }));
    assert!(refuses(Params {
        monotone: vec![2, 0],
        ..base()
    }));
    // The baseline itself rises with the target's history.
    let falling = Params {
        monotone: vec![-1, 0],
        target_features: vec![0],
        ..base()
    };
    assert!(train(&falling, &inputs, &y).is_ok());
    assert!(refuses(Params {
        baseline: Baseline::Last,
        ..falling
    }));
}

#[test]
fn constraints_hold_when_gaps_are_cut_off() {
    let n = 200;
    let (mut x, mut y) = (vec![], vec![]);
    for a in noise(n, 91).iter().map(|v| 10.0 * v) {
        x.extend([5.0, a, 6.0]);
        y.extend([5.0, a.max(5.0), a.max(5.0) + 1.0]);
    }
    let x = Windows::new(x, 3, n, 1, 1).unwrap();
    let p = Params {
        n_estimators: 1,
        learning_rate: 1.0,
        chain: true,
        gap_sign: 1,
        baseline: Baseline::Last,
        target_features: vec![0, 1, 2],
        monotone: vec![0, 1, 0],
        ..Params::default()
    };
    let d = FitData {
        x: &x,
        future: None,
        y: &y,
        weight: None,
        init: None,
        horizon: 1,
        n_targets: 3,
    };
    let m = fit(&p, &d, None, &mut |_| true).unwrap();
    let raised = (0..50).flat_map(|a| [5.0, a as f32 / 5.0, 6.0]).collect();
    let pred = m
        .predict(&Windows::new(raised, 3, 50, 1, 1).unwrap(), None)
        .unwrap();
    for (i, pair) in pred.windows(6).step_by(3).enumerate() {
        for t in 0..3 {
            assert!(pair[t + 3] >= pair[t], "target {t} falls after input {i}");
        }
    }
    for step in pred.chunks(3) {
        assert!(step[0] <= step[1] && step[1] <= step[2]);
    }
}
