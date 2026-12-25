//! What plain tables, one row per sample, need from a model that replaces other libraries.

mod common;

use common::noise;
use hboost_core::*;

/// The same in steps of 0.05, so that bins separate all values.
fn coarse(n: usize, seed: u64) -> Vec<f32> {
    noise(n, seed)
        .iter()
        .map(|v| (v * 20.0).floor() / 20.0)
        .collect()
}

fn table(values: &[f32], features: usize) -> Windows {
    Windows::new(values.to_vec(), features, values.len() / features, 1, 1).unwrap()
}

fn data<'a>(x: &'a Windows, y: &'a [f32]) -> FitData<'a> {
    FitData {
        x,
        future: None,
        y,
        weight: None,
        init: None,
        horizon: 1,
        n_targets: 1,
    }
}

fn train(p: &Params, d: &FitData) -> Model {
    fit(p, d, None, &mut |_| true).unwrap()
}

fn one_tree() -> Params {
    Params {
        linear_leaves: false,
        n_estimators: 1,
        learning_rate: 1.0,
        lambda_l2: 0.0,
        min_samples_leaf: 1,
        max_bins: 254,
        ..Params::default()
    }
}

fn error(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / a.len() as f32
}

fn importance(m: &Model, wanted: usize) -> f64 {
    let own =
        |i: &&Importance| matches!(i.feature, Feature::Past { feature, .. } if feature == wanted);
    m.importance().iter().filter(own).map(|i| i.gain).sum()
}

/// Forecast of the constant model for `y`.
fn constant(objective: Objective, y: &[f32]) -> f32 {
    let x = table(&vec![0.0; y.len()], 1);
    let p = Params {
        objective,
        ..one_tree()
    };
    train(&p, &data(&x, y)).predict(&x, None).unwrap()[0]
}

#[test]
fn mape_weighs_errors_by_the_size_of_the_target() {
    // Being off by one costs 1 at the targets up to one and 1/100 at a hundred.
    assert_eq!(constant(Objective::L1, &[0.5, 100.0, 100.0]), 100.0);
    assert_eq!(constant(Objective::Mape, &[0.5, 100.0, 100.0]), 0.5);
    assert_eq!(constant(Objective::Mape, &[-0.5, -100.0, -100.0]), -0.5);

    let (x, y) = (table(&[0.0, 1.0, 2.0], 1), [0.5, 100.0, -200.0]);
    let p = Params {
        objective: Objective::Mape,
        learning_rate: 1e-9, // Loss is only reported for rounds that grow a tree.
        ..one_tree()
    };
    let mut loss = 0.0;
    fit(&p, &data(&x, &y), None, &mut |p| {
        loss = p.train_loss;
        true
    })
    .unwrap();
    // The forecast is 0.5.
    let want = (0.0 + 99.5 / 100.0 + 200.5 / 200.0) / 3.0;
    assert!((loss - want).abs() < 1e-6, "{loss} {want}");
}

#[test]
fn lambda_l1_takes_a_fixed_pull_off_every_leaf() {
    let x = table(&[0., 0., 0., 0., 1., 1., 1., 1.], 1);
    let y = [-3., -3., -3., -3., 3., 3., 3., 3.];
    let at = |lambda_l1, lambda_l2| {
        let p = Params {
            lambda_l1,
            lambda_l2,
            ..one_tree()
        };
        train(&p, &data(&x, &y)).predict(&x, None).unwrap()[7]
    };
    assert_eq!(at(0.0, 0.0), 3.0);
    // The gradients of a leaf add up to 12.
    assert!((at(2.0, 0.0) - 10.0 / 4.0).abs() < 1e-6);
    assert!((at(2.0, 1.0) - 10.0 / 5.0).abs() < 1e-6);
    assert_eq!(at(12.0, 0.0), 0.0);
}

#[test]
fn lambda_l1_solves_the_penalised_median_exactly() {
    let y = [-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    // Starting values leave the model without a constant, so that the leaf is what counts. It
    // takes a second leaf for the tree to exist.
    let mut side = vec![0.0; 7];
    side.extend([1.0; 21]);
    let x = table(&side, 1);
    let mut targets = y.to_vec();
    targets.extend(vec![-9.0; 21]);
    for (alpha, objective) in [0.0, 1.5, 3.5, 6.0]
        .into_iter()
        .flat_map(|a| [(a, Objective::L1), (a, Objective::Quantile(vec![0.7]))])
    {
        let p = Params {
            objective: objective.clone(),
            lambda_l1: alpha,
            ..one_tree()
        };
        let init = vec![0.0; 28];
        let d = FitData {
            init: Some(&init),
            ..data(&x, &targets)
        };
        let got = train(&p, &d).predict_from(&x, None, Some(&init)).unwrap()[0];
        let cost = |v: f32| {
            let loss = |r: f32| match objective {
                Objective::L1 => r.abs(),
                _ => (-0.7 * r).max(0.3 * r),
            };
            y.iter().map(|y| loss(v - y)).sum::<f32>() + alpha as f32 * v.abs()
        };
        let best = (-10..=60)
            .map(|v| cost(v as f32 / 10.0))
            .fold(f32::MAX, f32::min);
        assert!(cost(got) <= best + 1e-4, "{objective:?} {alpha}: {got}");
    }
}

#[test]
fn leaves_need_their_minimum_weight() {
    let raw = noise(200, 3);
    let x = table(&raw, 1);
    let y: Vec<f32> = raw.iter().map(|v| f32::from(*v > 0.95)).collect();
    let splits = |min_leaf_weight, weight: f32| {
        let p = Params {
            min_leaf_weight,
            max_leaves: 2,
            ..one_tree()
        };
        let weight = vec![weight; 200];
        let d = FitData {
            weight: Some(&weight),
            ..data(&x, &y)
        };
        let m = train(&p, &d);
        let f = m.predict(&x, None).unwrap();
        f.iter()
            .filter(|v| **v == f[0])
            .count()
            .min(200 - f.iter().filter(|v| **v == f[0]).count())
    };
    let rare = y.iter().filter(|y| **y > 0.0).count();
    assert_eq!(splits(0.0, 1.0), rare);
    assert!(splits(40.0, 1.0) >= 40);
    assert!(splits(40.0, 0.5) >= 80);
}

#[test]
fn symmetric_trees_ask_one_question_per_level() {
    let n = 600;
    let raw = coarse(n * 3, 5);
    let x = table(&raw, 3);
    let y: Vec<f32> = raw
        .chunks(3)
        .map(|r| 4.0 * f32::from(r[0] > 0.5) + 2.0 * f32::from(r[1] > 0.3) + f32::from(r[2] > 0.6))
        .collect();
    let p = Params {
        grow_policy: GrowPolicy::Symmetric,
        max_depth: 3,
        ..one_tree()
    };
    let m = train(&p, &data(&x, &y));
    assert!(error(&m.predict(&x, None).unwrap(), &y) < 1e-6);
    // One node at the top, two below it, then four: each level has a feature of its own.
    let splits: Vec<usize> = m.importance().iter().map(|i| i.splits).collect();
    assert_eq!(splits, [1, 2, 4]);
}

#[test]
fn symmetric_trees_agree_on_a_question_where_free_ones_do_not() {
    // Which of two features matters depends on the first one.
    let n = 400;
    let raw = coarse(n * 3, 6);
    let x = table(&raw, 3);
    let y: Vec<f32> = raw
        .chunks(3)
        .map(|r| 9.0 * f32::from(r[0] > 0.5) + r[if r[0] > 0.5 { 1 } else { 2 }].round())
        .collect();
    let fitted = |grow_policy| {
        let p = Params {
            grow_policy,
            max_depth: 2,
            ..one_tree()
        };
        let m = train(&p, &data(&x, &y));
        (
            error(&m.predict(&x, None).unwrap(), &y),
            m.importance().len(),
        )
    };
    assert!(fitted(GrowPolicy::Leafwise).0 < 1e-6);
    let (error, features) = fitted(GrowPolicy::Symmetric);
    assert!(error > 0.05);
    assert_eq!(features, 2);
}

#[test]
fn symmetric_trees_handle_gaps_small_leaves_and_signs() {
    let n = 500;
    let mut raw = noise(n * 2, 7);
    let y: Vec<f32> = raw
        .chunks(2)
        .map(|r| r[0] - r[1] + 0.2 * (30.0 * r[0]).sin())
        .collect();
    raw.iter_mut().step_by(7).for_each(|v| *v = f32::NAN);
    let x = table(&raw, 2);
    let p = Params {
        grow_policy: GrowPolicy::Symmetric,
        max_depth: 5,
        min_samples_leaf: 25,
        n_estimators: 40,
        learning_rate: 0.2,
        monotone: vec![1, 0],
        ..one_tree()
    };
    let m = train(&p, &data(&x, &y));
    assert!(error(&m.predict(&x, None).unwrap(), &y) < 0.06);
    let line: Vec<f32> = (0..50).flat_map(|i| [i as f32 / 50.0, 0.5]).collect();
    let f = m.predict(&table(&line, 2), None).unwrap();
    assert!(f.windows(2).all(|w| w[1] >= w[0]));
    let p = Params {
        n_estimators: 1,
        monotone: vec![],
        learning_rate: 1.0,
        ..p
    };
    let f = train(&p, &data(&x, &y)).predict(&x, None).unwrap();
    for v in &f {
        assert!(f.iter().filter(|o| *o == v).count() >= 25);
    }
}

#[test]
fn no_limit_on_leaves_fills_the_depth() {
    let raw = noise(1000, 8);
    let x = table(&raw, 1);
    let leaves = |max_leaves| {
        let p = Params {
            max_leaves,
            max_depth: 6,
            ..one_tree()
        };
        let mut f = train(&p, &data(&x, &raw)).predict(&x, None).unwrap();
        f.sort_unstable_by(f32::total_cmp);
        f.dedup();
        f.len()
    };
    assert_eq!(leaves(31), 31);
    assert_eq!(leaves(0), 64);
}

/// Two equally good features and a weaker one.
fn twins(n: usize) -> (Windows, Vec<f32>) {
    let raw = noise(n * 3, 9);
    let y = raw.chunks(3).map(|r| r[0] + r[1] + 0.3 * r[2]).collect();
    (table(&raw, 3), y)
}

#[test]
fn every_split_draws_columns_of_its_own() {
    let (x, y) = twins(500);
    for grow_policy in [GrowPolicy::Leafwise, GrowPolicy::Symmetric] {
        let used = |colsample, colsample_split| {
            let p = Params {
                colsample,
                colsample_split,
                grow_policy,
                max_depth: 5,
                min_samples_leaf: 10,
                ..one_tree()
            };
            let m = train(&p, &data(&x, &y));
            assert_eq!(
                m.to_json(),
                train(&p, &data(&x, &y)).to_json(),
                "same seed, same model"
            );
            m.importance().len()
        };
        // One column for the whole tree, or one for every split.
        assert_eq!(used(0.3, 1.0), 1);
        assert_eq!(used(1.0, 0.3), 3);
    }
}

#[test]
fn random_strength_varies_the_choice_between_similar_splits() {
    let (x, y) = twins(500);
    for grow_policy in [GrowPolicy::Leafwise, GrowPolicy::Symmetric] {
        let model = |random_strength, seed, max_depth, n_estimators| {
            let p = Params {
                random_strength,
                seed,
                grow_policy,
                max_depth,
                n_estimators,
                learning_rate: 0.1,
                ..one_tree()
            };
            train(&p, &data(&x, &y))
        };
        // How often each feature is the first one that a model splits on.
        let first = |random_strength| {
            let mut count = [0; 3];
            for seed in 0..40 {
                let m = model(random_strength, seed, 1, 1);
                (0..3).for_each(|f| count[f] += usize::from(importance(&m, f) > 0.0));
            }
            count
        };
        let calm = first(0.0);
        assert!(calm == [40, 0, 0] || calm == [0, 40, 0], "{calm:?}");
        let noisy = first(2.0);
        assert!(noisy[0] >= 8 && noisy[1] >= 8, "{noisy:?}");
        assert!(noisy[2] < noisy[0].min(noisy[1]), "{noisy:?}");
        assert_eq!(model(2.0, 1, 3, 9).to_json(), model(2.0, 1, 3, 9).to_json());
        let f = model(2.0, 1, 3, 100).predict(&x, None).unwrap();
        assert!(error(&f, &y) < 0.01);
    }
}

#[test]
fn bagging_temperature_reweighs_the_rows_of_every_tree() {
    let (x, y) = twins(400);
    let model = |bagging_temperature, seed| {
        let p = Params {
            bagging_temperature,
            seed,
            n_estimators: 60,
            learning_rate: 0.1,
            max_depth: 3,
            ..one_tree()
        };
        train(&p, &data(&x, &y)).predict(&x, None).unwrap()
    };
    assert_eq!(model(0.0, 1), model(0.0, 2));
    assert_eq!(model(1.0, 1), model(1.0, 1));
    assert_ne!(model(1.0, 1), model(1.0, 2));
    assert!(error(&model(1.0, 1), &y) < 0.01);
}

#[test]
fn training_continues_from_the_forecast_of_every_row() {
    let n = 300;
    let raw = noise(n * 2, 11);
    let x = table(&raw, 2);
    // The second feature only shows in the starting point, which the model gets as is.
    let init: Vec<f32> = raw.chunks(2).map(|r| 100.0 * r[1]).collect();
    let y: Vec<f32> = raw
        .chunks(2)
        .zip(&init)
        .map(|(r, i)| i + f32::from(r[0] > 0.5))
        .collect();
    let d = FitData {
        init: Some(&init),
        ..data(&x, &y)
    };
    let p = Params {
        max_leaves: 2,
        ..one_tree()
    };
    let m = train(&p, &d);
    assert!(error(&m.predict_from(&x, None, Some(&init)).unwrap(), &y) < 1e-6);
    let zero = vec![0.0; n];
    let alone = m.predict_from(&x, None, Some(&zero)).unwrap();
    assert!(alone.iter().all(|v| *v == 0.0 || (*v - 1.0).abs() < 1e-4));

    assert!(
        m.predict(&x, None).is_err(),
        "the starting point is missing"
    );
    assert!(train(&p, &data(&x, &y))
        .predict_from(&x, None, Some(&zero))
        .is_err());
    let short = FitData {
        init: Some(&init[1..]),
        ..data(&x, &y)
    };
    assert!(fit(&p, &short, None, &mut |_| true).is_err());
    let plain = data(&x, &y);
    assert!(fit(&p, &d, Some(&plain), &mut |_| true).is_err());
}

#[test]
fn classes_learn_on_top_of_the_starting_scores() {
    let n = 200;
    let a: Vec<f32> = (0..n).map(|i| (i % 2) as f32).collect();
    let x = table(&a, 1);
    // A quarter of the rows are of class 1, more often where the feature is 1.
    let y: Vec<f32> = (0..n)
        .map(|i| f32::from(i % 8 == 1 || i % 8 == 3))
        .collect();
    let p = Params {
        objective: Objective::Classes {
            loss: ClassLoss::LogLoss,
            weights: vec![1.0; 2],
        },
        ..one_tree()
    };
    let plain = train(&p, &data(&x, &y)).predict(&x, None).unwrap();
    assert!((plain[1] - plain[3]).abs() > 0.1, "the tree must split");
    // Without scores, a model starts from the logarithms of the shares.
    let init = [0.75f32.ln(), 0.25f32.ln()].repeat(n);
    let d = FitData {
        init: Some(&init),
        ..data(&x, &y)
    };
    let f = train(&p, &d).predict_from(&x, None, Some(&init)).unwrap();
    for (f, want) in f.iter().zip(&plain) {
        assert!((f - want).abs() < 1e-5, "{f} vs {want}");
    }
}

#[test]
fn classes_start_from_the_scores_of_every_row() {
    let n = 200;
    let x = table(&vec![0.0; n], 1);
    let init: Vec<f32> = (0..n).flat_map(|i| [0.0, (i % 3) as f32]).collect();
    let y: Vec<f32> = (0..n).map(|i| (i % 2) as f32).collect();
    let p = Params {
        objective: Objective::Classes {
            loss: ClassLoss::LogLoss,
            weights: vec![1.0; 2],
        },
        ..one_tree()
    };
    let d = FitData {
        init: Some(&init),
        ..data(&x, &y)
    };
    let f = train(&p, &d).predict_from(&x, None, Some(&init)).unwrap();
    for (i, p) in f.chunks(2).enumerate() {
        let want = 1.0 / (1.0 + (-((i % 3) as f32)).exp());
        assert!((p[1] - want).abs() < 1e-5);
    }
}

#[test]
fn a_single_class_is_certain() {
    let raw = noise(100, 12);
    let x = table(&raw, 1);
    let y = vec![0.0; 100];
    let classes = |n: usize| {
        let p = Params {
            objective: Objective::Classes {
                loss: ClassLoss::LogLoss,
                weights: vec![1.0; n],
            },
            ..Params::default()
        };
        train(&p, &data(&x, &y)).predict(&x, None).unwrap()
    };
    assert_eq!(classes(1), vec![1.0; 100]);
    let three = classes(3);
    assert!(three
        .chunks(3)
        .all(|p| p[0] > 0.99 && p[1] > 0.0 && p[2] > 0.0));
}

#[test]
fn a_constant_target_is_learnt() {
    let raw = noise(100, 13);
    let x = table(&raw, 1);
    let y = vec![7.0; 100];
    for objective in [
        Objective::L2,
        Objective::Mape,
        Objective::Quantile(vec![0.1, 0.9]),
    ] {
        let p = Params {
            objective,
            ..Params::default()
        };
        let f = train(&p, &data(&x, &y)).predict(&x, None).unwrap();
        assert!(f.iter().all(|v| (v - 7.0).abs() < 1e-5));
    }
}

#[test]
fn impossible_settings_are_refused() {
    let (x, y) = twins(50);
    let d = data(&x, &y);
    let default = Params::default;
    for p in [
        Params {
            max_leaves: 1,
            ..default()
        },
        Params {
            max_leaves: 0,
            ..default()
        },
        Params {
            lambda_l1: -1.0,
            ..default()
        },
        Params {
            min_leaf_weight: f64::NAN,
            ..default()
        },
        Params {
            colsample_split: 0.0,
            ..default()
        },
        Params {
            random_strength: -1.0,
            ..default()
        },
        Params {
            bagging_temperature: f64::INFINITY,
            ..default()
        },
        Params {
            grow_policy: GrowPolicy::Symmetric,
            max_depth: 17,
            ..default()
        },
    ] {
        assert!(fit(&p, &d, None, &mut |_| true).is_err(), "{p:?}");
    }
}
