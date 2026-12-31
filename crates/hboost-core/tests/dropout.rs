mod common;

use common::noise;
use hboost_core::*;

const N: usize = 300;
const T: usize = 4;

/// Targets that follow the inputs, with enough noise that many rounds overfit.
fn series(seed: u64) -> (Windows, Vec<f32>) {
    let raw = noise(N * T, seed);
    let error = noise(N * 3, seed + 100);
    let x = Windows::new(raw.clone(), 1, N, T, T).unwrap();
    let y = (0..N)
        .flat_map(|i| {
            let v = &raw[i * T..][..T];
            let e = &error[i * 3..][..3];
            [v[3] + v[0] + e[0], v[2] * 2.0 + e[1], v[1] - v[3] + e[2]]
        })
        .collect();
    (x, y)
}

fn data<'a>(x: &'a Windows, y: &'a [f32]) -> FitData<'a> {
    FitData {
        x,
        future: None,
        y,
        weight: None,
        init: None,
        horizon: 3,
        n_targets: 1,
    }
}

fn params(drop_rate: f32, strategy: Strategy) -> Params {
    Params {
        n_estimators: 30,
        learning_rate: 0.3,
        rolling_stats: vec![],
        strategy,
        drop_rate,
        ..Params::default()
    }
}

fn mse(model: &Model, x: &Windows, y: &[f32]) -> f64 {
    let pred = model.predict(x, None).unwrap();
    let sum: f64 = pred
        .iter()
        .zip(y)
        .map(|(p, y)| (*p as f64 - *y as f64).powi(2))
        .sum();
    sum / y.len() as f64
}

/// The reported losses and those of the forecasts of the saved trees differ by the same factor in
/// every model, whatever the objective calls its loss.
#[test]
fn reported_losses_are_those_of_the_finished_model() {
    let (x, y) = series(3);
    let (eval_x, eval_y) = series(9);
    for strategy in [Strategy::Trajectory, Strategy::Step, Strategy::Causal] {
        for max_drop in [0, 3] {
            let p = Params {
                max_drop,
                ..params(0.3, strategy)
            };
            let plain = Params {
                drop_rate: 0.0,
                ..p.clone()
            };
            let ratio = |p: &Params| {
                let mut last = 0.0;
                let model = fit(p, &data(&x, &y), None, &mut |r| {
                    last = r.train_loss;
                    true
                })
                .unwrap();
                last / mse(&model, &x, &y)
            };
            let (a, b) = (ratio(&p), ratio(&plain));
            assert!(
                (a - b).abs() < 1e-4 * b,
                "{strategy:?}, {max_drop}: {a} vs {b}"
            );

            // Early stopping restores what the trees weighed in the best round.
            let p = Params {
                early_stopping_rounds: 200,
                n_estimators: 200,
                ..p
            };
            let mut best = f64::INFINITY;
            let model = fit(&p, &data(&x, &y), Some(&data(&eval_x, &eval_y)), &mut |r| {
                best = best.min(r.eval_loss.unwrap());
                true
            })
            .unwrap();
            assert!(
                model.n_rounds() < 200,
                "{strategy:?}: every round was the best one so far"
            );
            let kept = mse(&model, &eval_x, &eval_y) * b;
            assert!(
                (best - kept).abs() < 1e-4 * best,
                "{strategy:?}, {max_drop}: {best} vs {kept}"
            );
        }
    }
}

#[test]
fn dropout_changes_the_model_and_the_seed_fixes_it() {
    let (x, y) = series(3);
    let forecast = |p: &Params| {
        let model = fit(p, &data(&x, &y), None, &mut |_| true).unwrap();
        model.predict(&x, None).unwrap()
    };
    let p = params(0.3, Strategy::Trajectory);
    assert_eq!(forecast(&p), forecast(&p));
    assert_ne!(forecast(&p), forecast(&params(0.0, Strategy::Trajectory)));
    assert!(
        mse(
            &fit(&p, &data(&x, &y), None, &mut |_| true).unwrap(),
            &x,
            &y
        ) < 0.2
    );
}

#[test]
fn drop_rates_and_combinations_that_cannot_work_are_refused() {
    let (x, y) = series(3);
    let refused = |p: Params| {
        fit(&p, &data(&x, &y), None, &mut |_| true)
            .unwrap_err()
            .to_string()
    };
    for rate in [-0.1, 1.0, f32::NAN] {
        assert!(refused(params(rate, Strategy::Trajectory)).contains("drop_rate"));
    }
    let neighbors = Params {
        neighbors: (1, 1),
        ..params(0.1, Strategy::Step)
    };
    assert!(refused(neighbors).contains("neighbors"));
}
