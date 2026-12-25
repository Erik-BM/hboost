//! Weights have the layout of the targets: one per window, step and target.

mod common;

use common::noise;
use hboost_core::*;

const N: usize = 240;
const H: usize = 3;
const K: usize = 2;

/// Past values with two targets that follow them over three steps.
fn data() -> (Windows, Vec<f32>) {
    let raw = noise(N * 4, 1);
    let extra = noise(N * H * K, 2);
    let y = (0..N * H * K)
        .map(|at| {
            let (i, s, k) = (at / (H * K), at / K % H, at % K);
            (1 + s) as f32 * raw[i * 4 + 3 - k] + 0.3 * extra[at]
        })
        .collect();
    (Windows::new(raw, 1, N, 4, 4).unwrap(), y)
}

fn data_with<'a>(x: &'a Windows, y: &'a [f32], weight: Option<&'a [f32]>) -> FitData<'a> {
    FitData {
        x,
        future: None,
        y,
        weight,
        init: None,
        horizon: H,
        n_targets: K,
    }
}

/// Forecasts, and the losses in training and on the same data held out.
fn run(p: &Params, d: &FitData) -> (Vec<f32>, Vec<f64>) {
    let mut losses = vec![];
    let m = fit(p, d, Some(d), &mut |p| {
        losses.extend([p.train_loss, p.eval_loss.unwrap()]);
        true
    });
    (m.unwrap().predict(d.x, None).unwrap(), losses)
}

fn small(strategy: Strategy, objective: Objective) -> Params {
    Params {
        strategy,
        objective,
        n_estimators: 12,
        learning_rate: 0.3,
        max_leaves: 6,
        ..Params::default()
    }
}

#[test]
fn a_target_without_weight_counts_as_missing() {
    let (x, y) = data();
    let hidden: Vec<bool> = noise(y.len(), 3).iter().map(|v| *v < 0.3).collect();
    let weight: Vec<f32> = hidden.iter().map(|&h| f32::from(!h)).collect();
    for strategy in [Strategy::Trajectory, Strategy::Step, Strategy::Causal] {
        for objective in [
            Objective::L2,
            Objective::L1,
            Objective::Quantile(vec![0.2, 0.7]),
            Objective::Classes {
                loss: ClassLoss::LogLoss,
                weights: vec![1.0, 2.0],
            },
        ] {
            let y: Vec<f32> = match objective {
                Objective::Classes { .. } => y.iter().map(|v| f32::from(*v > 1.0)).collect(),
                _ => y.clone(),
            };
            let gaps: Vec<f32> = (y.iter().zip(&hidden))
                .map(|(&y, &h)| if h { f32::NAN } else { y })
                .collect();
            let p = small(strategy, objective);
            let got = run(&p, &data_with(&x, &y, Some(&weight)));
            let want = run(&p, &data_with(&x, &gaps, None));
            assert_eq!(got, want, "{strategy:?} {:?}", p.objective);
        }
    }
}

#[test]
fn every_target_has_its_own_weight() {
    let x = Windows::new(vec![0.0; 2], 1, 2, 1, 1).unwrap();
    let p = small(Strategy::Trajectory, Objective::L2);
    let y = [0., 0., 0., 0., 0., 0., 4., 4., 4., 4., 4., 4.];
    let weight = [1., 1., 1., 1., 1., 1., 0., 1., 3., 1., 1., 7.];
    let (got, losses) = run(&p, &data_with(&x, &y, Some(&weight)));
    for (got, want) in got.iter().zip([0., 2., 3., 2., 2., 3.5]) {
        assert!((got - want).abs() < 1e-6, "{got} instead of {want}");
    }
    let errors = 3.0 * 8.0 + 4.0 * 0.75 * 4.0 + 8.0 * 0.875 * 0.125 * 16.0;
    assert!((losses[0] - errors / 19.0).abs() < 1e-6, "{}", losses[0]);
    assert_eq!(losses[0], losses[1]);
}

#[test]
fn weights_need_the_layout_of_the_targets() {
    let (x, y) = data();
    let p = small(Strategy::Trajectory, Objective::L2);
    let short = vec![1.0; N];
    let error = fit(&p, &data_with(&x, &y, Some(&short)), None, &mut |_| true);
    assert_eq!(error.unwrap_err().0, "expected 1440 weights, got 240");
}
