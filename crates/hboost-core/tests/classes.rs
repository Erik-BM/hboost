use hboost_core::{fit, ClassLoss, FitData, Model, Objective, Params, Strategy, Windows};

const N: usize = 900;

/// A small pseudo-random stream, so that the tests need no crate for it.
fn noise(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Windows of one step and two features in 0..1, whose first one sets the chances of the classes.
fn data(chances: impl Fn(f32) -> [f32; 3]) -> (Windows, Vec<f32>, Vec<f32>) {
    let mut next = noise(7);
    let (mut x, mut y) = (vec![], vec![]);
    for _ in 0..N {
        let (a, b, u) = (next(), next(), next());
        x.extend([a, b]);
        let p = chances(a);
        y.push(if u < p[0] {
            0.0
        } else if u < p[0] + p[1] {
            1.0
        } else {
            2.0
        });
    }
    (Windows::new(x.clone(), 2, N, 1, 1).unwrap(), y, x)
}

fn train(params: &Params, x: &Windows, y: &[f32]) -> Result<Model, String> {
    let d = FitData {
        x,
        future: None,
        y,
        weight: None,
        init: None,
        horizon: 1,
        n_targets: 1,
    };
    fit(params, &d, None, &mut |_| true).map_err(|e| e.0)
}

fn params(loss: ClassLoss, weights: Vec<f32>) -> Params {
    Params {
        objective: Objective::Classes { loss, weights },
        n_estimators: 60,
        learning_rate: 0.1,
        max_leaves: 6,
        ..Params::default()
    }
}

fn even(loss: ClassLoss) -> Params {
    params(loss, vec![1.0; 3])
}

#[test]
fn probabilities_match_the_chances() {
    let chances = |a: f32| match a < 0.5 {
        true => [0.8, 0.1, 0.1],
        false => [0.2, 0.2, 0.6],
    };
    let (x, y, raw) = data(chances);
    for linear_leaves in [false, true] {
        let p = Params {
            linear_leaves,
            n_estimators: 30,
            max_leaves: 2,
            ..even(ClassLoss::LogLoss)
        };
        let p = train(&p, &x, &y).unwrap().predict(&x, None).unwrap();
        assert_eq!(p.len(), 3 * N);
        for (i, p) in p.chunks(3).enumerate() {
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            let a = raw[2 * i];
            if (0.1..0.4).contains(&a) || (0.6..0.9).contains(&a) {
                for (p, want) in p.iter().zip(chances(a)) {
                    assert!((p - want).abs() < 0.12, "{p} instead of {want} at {a}");
                }
            }
        }
    }
}

#[test]
fn every_loss_falls_and_beats_the_class_shares() {
    let (_, y, raw) = data(|a| [a, (1.0 - a) / 2.0, (1.0 - a) / 2.0]);
    for loss in [
        ClassLoss::LogLoss,
        ClassLoss::Focal(2.0),
        ClassLoss::OppositePenalty(3.0),
        ClassLoss::WrongSide(3.0),
    ] {
        for strategy in [Strategy::Trajectory, Strategy::Step, Strategy::Causal] {
            let (horizon, n) = (3, N / 3);
            // Three steps that share the inputs of their window.
            let x = Windows::new((0..n * 2).map(|i| raw[i]).collect(), 2, n, 1, 1);
            let x = x.unwrap();
            let mut y: Vec<f32> = (0..n * horizon).map(|i| y[i / horizon]).collect();
            y[4] = f32::NAN;
            let p = Params {
                strategy,
                ..even(loss)
            };
            let d = FitData {
                x: &x,
                future: None,
                y: &y,
                weight: None,
                init: None,
                horizon,
                n_targets: 1,
            };
            let mut seen = vec![];
            fit(&p, &d, None, &mut |r| {
                seen.push(r.train_loss);
                true
            })
            .unwrap();
            assert!(
                seen.windows(2).all(|w| w[1] <= w[0] + 1e-6),
                "{loss:?} {strategy:?}"
            );
            assert!(seen.last().unwrap() < &(0.97 * seen[0]));
        }
    }
}

#[test]
fn the_opposite_penalty_moves_doubt_to_the_middle() {
    // Up and down are equally likely wherever the middle is not.
    let (x, y, raw) = data(|a| match a < 0.5 {
        true => [0.42, 0.16, 0.42],
        false => [0.05, 0.05, 0.9],
    });
    let share = |mu: f32, from: f32| {
        let p = train(&even(ClassLoss::OppositePenalty(mu)), &x, &y).unwrap();
        let p = p.predict(&x, None).unwrap();
        let rows: Vec<&[f32]> = p
            .chunks(3)
            .enumerate()
            .filter(|(i, _)| (from..from + 0.4).contains(&raw[2 * i]))
            .map(|(_, p)| p)
            .collect();
        (0..3)
            .map(|c| rows.iter().map(|p| p[c]).sum::<f32>() / rows.len() as f32)
            .collect::<Vec<f32>>()
    };
    let (plain, some, strong) = (share(0.0, 0.05), share(1.0, 0.05), share(6.0, 0.05));
    assert!(plain[1] < 0.25);
    assert!(
        some[1] > plain[1] + 0.03 && strong[1] > some[1] + 0.1,
        "{plain:?} {some:?} {strong:?}"
    );
    assert!(strong[1] > strong[0] && strong[1] > strong[2]);
    // A clear direction stays one.
    assert!(share(6.0, 0.55)[2] > 0.7);
}

#[test]
fn the_wrong_side_loss_reaches_its_minimum() {
    // Two groups of windows, which hold every class in these numbers.
    let groups = [[42, 16, 42], [10, 30, 60]];
    let mut rows = vec![];
    for (g, counts) in groups.iter().enumerate() {
        for (c, &n) in counts.iter().enumerate() {
            rows.extend(vec![(g as f32, c as f32); n]);
        }
    }
    let y: Vec<f32> = rows.iter().map(|r| r.1).collect();
    let x = Windows::new(rows.iter().map(|r| r.0).collect(), 1, 200, 1, 1).unwrap();
    for mu in [1.0f32, 5.0, 50.0] {
        let p = Params {
            n_estimators: 400,
            lambda_l2: 0.0,
            ..even(ClassLoss::WrongSide(mu))
        };
        let p = train(&p, &x, &y).unwrap().predict(&x, None).unwrap();
        for (g, counts) in groups.iter().enumerate() {
            let [down, flat, up] = counts.map(|n| n as f64);
            let loss = |d: f64, u: f64| {
                let wrong = mu as f64 * (down * (1.0 - u).ln() + up * (1.0 - d).ln());
                -(down * d.ln() + flat * (1.0 - d - u).ln() + up * u.ln() + wrong)
            };
            let grid = || (1..1000).map(|i| i as f64 / 1000.0);
            let pairs = grid().flat_map(|d| grid().map(move |u| (d, u)));
            let best = pairs
                .filter(|(d, u)| d + u < 0.9995)
                .min_by(|a, b| loss(a.0, a.1).total_cmp(&loss(b.0, b.1)))
                .unwrap();
            let got = &p[g * 300..][..3];
            for (got, want) in [(got[0], best.0), (got[2], best.1)] {
                assert!((got as f64 - want).abs() < 3e-3, "{mu} {g}: {got} {want}");
            }
        }
    }
}

#[test]
fn the_wrong_side_loss_survives_a_forecast_that_is_sure_and_wrong() {
    let (x, y, _) = data(|a| [a, 0.0, 1.0 - a]);
    // Scores that start as far as possible on the wrong side.
    let init: Vec<f32> = (y.iter())
        .flat_map(|&y| [200.0 * (y - 1.0), 0.0, -200.0 * (y - 1.0)])
        .collect();
    let d = FitData {
        x: &x,
        future: None,
        y: &y,
        weight: None,
        init: Some(&init),
        horizon: 1,
        n_targets: 1,
    };
    let p = Params {
        n_estimators: 20,
        ..even(ClassLoss::WrongSide(20.0))
    };
    let mut seen = vec![];
    let m = fit(&p, &d, None, &mut |r| {
        seen.push(r.train_loss);
        true
    });
    let p = m.unwrap().predict_from(&x, None, Some(&init)).unwrap();
    assert!(p.iter().all(|p| p.is_finite()));
    assert!(seen.iter().all(|l| l.is_finite()), "{seen:?}");
}

#[test]
fn a_penalty_of_zero_leaves_the_log_loss() {
    let (x, y, _) = data(|a| [a, 0.0, 1.0 - a]);
    let run = |loss| {
        train(&even(loss), &x, &y)
            .unwrap()
            .predict(&x, None)
            .unwrap()
    };
    assert_eq!(
        run(ClassLoss::OppositePenalty(0.0)),
        run(ClassLoss::LogLoss)
    );
    assert_eq!(run(ClassLoss::WrongSide(0.0)), run(ClassLoss::LogLoss));
    let focal = run(ClassLoss::Focal(0.0));
    for (a, b) in focal.iter().zip(run(ClassLoss::LogLoss)) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn class_weights_count_like_repeated_windows() {
    let (x, y, _) = data(|_| [0.2, 0.3, 0.5]);
    let one = Params {
        n_estimators: 1,
        ..params(ClassLoss::LogLoss, vec![5.0, 1.0, 1.0])
    };
    let p = train(&one, &x, &y).unwrap().predict(&x, None).unwrap();
    let mean = p.iter().step_by(3).sum::<f32>() / N as f32;
    assert!((mean - 1.0 / 1.8).abs() < 0.05, "{mean}");
}

#[test]
fn settings_and_labels_that_do_not_fit_are_rejected() {
    let (x, y, _) = data(|_| [0.3, 0.3, 0.4]);
    let error = |p: &Params, y: &[f32]| train(p, &x, y).err().unwrap();
    let good = even(ClassLoss::LogLoss);
    let mut wrong = y.clone();
    wrong[3] = 3.0;
    assert!(error(&good, &wrong).contains("class numbers"));
    wrong[3] = 0.5;
    assert!(error(&good, &wrong).contains("class numbers"));
    assert!(error(&params(ClassLoss::LogLoss, vec![]), &y).contains("one class"));
    assert!(error(&params(ClassLoss::OppositePenalty(1.0), vec![1.0; 4]), &y).contains("three"));
    assert!(error(&even(ClassLoss::OppositePenalty(-1.0)), &y).contains("mu"));
    assert!(error(&params(ClassLoss::WrongSide(1.0), vec![1.0; 4]), &y).contains("three"));
    assert!(error(&even(ClassLoss::WrongSide(-1.0)), &y).contains("mu"));
    assert!(error(&even(ClassLoss::Focal(f32::NAN)), &y).contains("gamma"));
    let monotone = Params {
        monotone: vec![1, 0],
        ..good
    };
    assert!(error(&monotone, &y).contains("monotone"));
}
