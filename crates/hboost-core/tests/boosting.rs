mod common;

use common::noise;
use hboost_core::*;

fn one_tree() -> Params {
    Params {
        linear_leaves: false,
        n_estimators: 1,
        learning_rate: 1.0,
        lambda_l2: 0.0,
        min_samples_leaf: 1,
        max_bins: 254,
        rolling_stats: vec![],
        ..Params::default()
    }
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

fn quiet() -> impl FnMut(Progress) -> bool {
    |_| true
}

fn assert_close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).abs() <= tol, "index {i}: {a} vs {b}");
    }
}

#[test]
fn a_leaf_holds_a_different_value_for_every_step() {
    let (n, t) = (60, 6);
    let raw = noise(n * t, 1);
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    // Lag 2 decides between a rising and a falling trajectory.
    let y: Vec<f32> = (0..n)
        .flat_map(|i| {
            if raw[i * t + t - 3] > 0.5 {
                [1., 2., 3.]
            } else {
                [-1., 0., 5.]
            }
        })
        .collect();
    let p = Params {
        max_leaves: 2,
        ..one_tree()
    };
    let m = fit(&p, &data(&x, &y, 3), None, &mut quiet()).unwrap();
    assert_close(&m.predict(&x, None).unwrap(), &y, 1e-5);
    assert_eq!(
        m.importance()[0].feature,
        Feature::Past {
            feature: 0,
            stat: Stat::Raw,
            window: 1,
            lag: 2
        }
    );
}

#[test]
fn every_split_is_the_best_available_one() {
    // Two leaves: compare with an exhaustive search over all lags and thresholds.
    let (n, t) = (80, 4);
    let raw = noise(n * t, 7);
    let y = noise(n, 8);
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    let sse = |idx: &[usize]| {
        let m = idx.iter().map(|&i| y[i] as f64).sum::<f64>() / idx.len() as f64;
        idx.iter().map(|&i| (y[i] as f64 - m).powi(2)).sum::<f64>()
    };
    let best_of = |rows: &[usize]| {
        let mut best = f64::INFINITY;
        for lag in 0..t {
            let v = |i: usize| raw[i * t + t - 1 - lag];
            for &j in rows {
                let (l, r): (Vec<_>, Vec<_>) = rows.iter().partition(|&&i| v(i) <= v(j));
                if l.len() >= 5 && r.len() >= 5 {
                    best = best.min(sse(&l) + sse(&r));
                }
            }
        }
        best
    };
    let all: Vec<usize> = (0..n).collect();
    let loss = |leaves| {
        let p = Params {
            max_leaves: leaves,
            min_samples_leaf: 5,
            ..one_tree()
        };
        let m = fit(&p, &data(&x, &y, 1), None, &mut quiet()).unwrap();
        m.predict(&x, None).unwrap()
    };
    let total = |pred: &[f32]| -> f64 {
        pred.iter()
            .zip(&y)
            .map(|(p, y)| (*p as f64 - *y as f64).powi(2))
            .sum()
    };
    let two = loss(2);
    assert!((total(&two) - best_of(&all)).abs() < 1e-3);

    // Third leaf: best single split of either child, which exercises histogram subtraction.
    let (l, r): (Vec<usize>, Vec<usize>) = all.iter().partition(|&&i| two[i] == two[0]);
    let want = (best_of(&l) + sse(&r)).min(sse(&l) + best_of(&r));
    assert!((total(&loss(3)) - want).abs() < 1e-3);
}

fn copies(series: &[f32], n: usize, t: usize, stride: usize) -> Windows {
    let rows = (0..n)
        .flat_map(|i| series[i * stride..][..t].to_vec())
        .collect();
    Windows::new(rows, 1, n, t, t).unwrap()
}

#[test]
fn overlapping_and_independent_windows_give_identical_models() {
    let (n, t, h) = (400, 12, 4);
    // Ten levels, all present at every lag, so both storage layouts see the same bins.
    let mut series: Vec<f32> = noise(n - 1 + t, 3)
        .iter()
        .map(|v| (v * 10.0).floor())
        .collect();
    series[31] = f32::NAN;
    let shared = Windows::new(series.clone(), 1, n, t, 1).unwrap();
    let dense = copies(&series, n, t, 1);
    let y = noise(n * h, 4);
    let p = Params {
        n_estimators: 10,
        rolling_windows: vec![3],
        rolling_stats: vec![Stat::Min, Stat::Max],
        ..Params::default()
    };
    let run = |x: &Windows| {
        fit(&p, &data(x, &y, h), None, &mut quiet())
            .unwrap()
            .predict(x, None)
            .unwrap()
    };
    assert_eq!(run(&shared), run(&dense));
}

/// Even positions lie in [0, 1), odd ones in [100, 101).
fn two_scales(rows: usize) -> Vec<f32> {
    noise(rows, 41)
        .iter()
        .enumerate()
        .map(|(i, v)| v + 100.0 * (i % 2) as f32)
        .collect()
}

#[test]
fn bins_adapt_to_what_each_lag_actually_sees() {
    // With stride 2 every lag sees one scale only, so two bins suffice for a median split.
    let (n, t) = (200, 4);
    let series = two_scales((n - 1) * 2 + t);
    let x = Windows::new(series.clone(), 1, n, t, 2).unwrap();
    for lag in [0, 1] {
        let v: Vec<f32> = (0..n).map(|i| series[i * 2 + t - 1 - lag]).collect();
        let mut sorted = v.clone();
        sorted.sort_by(f32::total_cmp);
        let y: Vec<f32> = v.iter().map(|&v| f32::from(v >= sorted[n / 2])).collect();
        let p = Params {
            max_leaves: 2,
            max_bins: 2,
            lags: Some(vec![lag]),
            ..one_tree()
        };
        for x in [&x, &copies(&series, n, t, 2)] {
            let m = fit(&p, &data(x, &y, 1), None, &mut quiet()).unwrap();
            // Bins of lags 0 and 2 pool two shifted samples, so the cut may miss by a window.
            let wrong = m
                .predict(x, None)
                .unwrap()
                .iter()
                .zip(&y)
                .filter(|(a, b)| (*a - *b).abs() > 0.25)
                .count();
            assert!(wrong <= 1, "lag {lag}: {wrong} windows on the wrong side");
        }
    }
}

#[test]
fn forecasts_do_not_depend_on_how_new_windows_are_stored() {
    let (n, t, h) = (150, 8, 2);
    let series = two_scales((n - 1) * 2 + t);
    let x = Windows::new(series.clone(), 1, n, t, 2).unwrap();
    let y: Vec<f32> = (0..n * h)
        .map(|j| series[j / h * 2 + 5] + series[j / h * 2 + 2])
        .collect();
    let p = Params {
        n_estimators: 15,
        strategy: Strategy::Step,
        seasonal_lags: vec![2, 4],
        rolling_windows: vec![3],
        max_bins: 16,
        ..Params::default()
    };
    let m = fit(&p, &data(&x, &y, h), None, &mut quiet()).unwrap();
    // Strides that match training, clash with it, and hide it altogether.
    for stride in [2, 1, 3, 4] {
        let n = 40;
        let view = Windows::new(series[..(n - 1) * stride + t].to_vec(), 1, n, t, stride).unwrap();
        let a = m.predict(&view, None).unwrap();
        let b = m.predict(&copies(&series, n, t, stride), None).unwrap();
        assert_eq!(a, b, "stride {stride}");
        let one = Windows::new(series[stride * 7..][..t].to_vec(), 1, 1, t, t).unwrap();
        assert_eq!(
            a[7 * h..8 * h],
            m.predict(&one, None).unwrap()[..],
            "stride {stride}"
        );
    }
}

#[test]
fn step_strategy_uses_the_future_input_of_its_own_step() {
    let (n, h) = (40, 5);
    let x = Windows::new(vec![0.; n * 2], 1, n, 2, 2).unwrap();
    let f = noise(n * h, 5);
    let y: Vec<f32> = f
        .iter()
        .map(|&v| if v > 0.5 { 10. } else { -10. })
        .collect();
    let future = Windows::new(f, 1, n, h, h).unwrap();
    let p = Params {
        strategy: Strategy::Step,
        max_leaves: 2,
        ..one_tree()
    };
    let d = FitData {
        future: Some(&future),
        ..data(&x, &y, h)
    };
    let m = fit(&p, &d, None, &mut quiet()).unwrap();
    assert_eq!(
        m.importance()[0].feature,
        Feature::FutureAligned { feature: 0 }
    );
    // The per-step bias is removed by several rounds rather than one split.
    let p = Params {
        n_estimators: 60,
        learning_rate: 0.5,
        max_leaves: 8,
        ..p
    };
    let m = fit(&p, &d, None, &mut quiet()).unwrap();
    assert_close(&m.predict(&x, Some(&future)).unwrap(), &y, 0.05);
}

#[test]
fn trajectory_strategy_can_split_on_a_future_step() {
    let (n, h) = (40, 3);
    let x = Windows::new(vec![0.; n], 1, n, 1, 1).unwrap();
    let f = noise(n * h, 6);
    let y: Vec<f32> = (0..n)
        .flat_map(|i| [f32::from(f[i * h + 1] > 0.5); 3])
        .collect();
    let future = Windows::new(f, 1, n, h, h).unwrap();
    let d = FitData {
        future: Some(&future),
        ..data(&x, &y, h)
    };
    let m = fit(
        &Params {
            max_leaves: 2,
            ..one_tree()
        },
        &d,
        None,
        &mut quiet(),
    )
    .unwrap();
    assert_eq!(
        m.importance()[0].feature,
        Feature::Future {
            feature: 0,
            step: 1
        }
    );
    assert_close(&m.predict(&x, Some(&future)).unwrap(), &y, 1e-5);
}

#[test]
fn seasonal_lag_reads_the_same_phase_one_season_back() {
    // Season 2, horizon 4: steps 0..4 map to window lags 1, 0, 1, 0.
    let (n, t, h) = (60, 4, 4);
    let raw = noise(n * t, 9);
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    let y: Vec<f32> = (0..n)
        .flat_map(|i| [1usize, 0, 1, 0].map(|lag| f32::from(raw[i * t + t - 1 - lag] > 0.5)))
        .collect();
    let p = Params {
        strategy: Strategy::Step,
        seasonal_lags: vec![2],
        n_estimators: 60,
        learning_rate: 0.5,
        max_leaves: 4,
        ..one_tree()
    };
    let m = fit(&p, &data(&x, &y, h), None, &mut quiet()).unwrap();
    assert_eq!(
        m.importance()[0].feature,
        Feature::Seasonal {
            feature: 0,
            season: 2
        }
    );
    assert_close(&m.predict(&x, None).unwrap(), &y, 0.02);
}

fn no_trees(objective: Objective, y: &[f32], weight: Option<&[f32]>) -> Vec<f32> {
    let n = y.len();
    let x = Windows::new(vec![0.; n], 1, n, 1, 1).unwrap();
    let p = Params {
        objective,
        ..one_tree()
    };
    let m = fit(
        &p,
        &FitData {
            weight,
            ..data(&x, y, 1)
        },
        None,
        &mut quiet(),
    )
    .unwrap();
    let nq = m.predict(&x, None).unwrap().len() / n;
    m.predict(&x, None).unwrap()[..nq].to_vec()
}

#[test]
fn constant_forecast_minimises_each_loss() {
    let y = [0., 1., 2., 3., 100.];
    assert_close(&no_trees(Objective::L2, &y, None), &[21.2], 1e-4);
    assert_close(&no_trees(Objective::L1, &y, None), &[2.0], 1e-6);
    let q = no_trees(Objective::Quantile(vec![0.1, 0.5, 0.9]), &y, None);
    assert_close(&q, &[0.0, 2.0, 100.0], 1e-6);
}

#[test]
fn boosting_starts_from_the_chosen_constant() {
    let y = [0., 0., 5., 6., 100.];
    let x = Windows::new(vec![0.; 5], 1, 5, 1, 1).unwrap();
    let start = |boost_from, weight: Option<&[f32]>| {
        let p = Params {
            boost_from,
            objective: Objective::Quantile(vec![0.1, 0.9]),
            ..one_tree()
        };
        let d = FitData {
            weight,
            ..data(&x, &y, 1)
        };
        let p = Params {
            n_estimators: 0,
            ..p
        };
        let m = fit(&p, &d, None, &mut quiet()).unwrap();
        m.predict(&x, None).unwrap()[..2].to_vec()
    };
    assert_close(&start(BoostFrom::Auto, None), &[0.0, 100.0], 1e-6);
    assert_close(&start(BoostFrom::Mean, None), &[22.2; 2], 1e-4);
    assert_close(&start(BoostFrom::Median, None), &[5.0; 2], 1e-6);
    assert_close(&start(BoostFrom::Mode, None), &[0.0; 2], 1e-6);
    assert_close(&start(BoostFrom::Value(-3.0), None), &[-3.0; 2], 1e-6);
    let weight = [1., 1., 1., 5., 1.];
    assert_close(&start(BoostFrom::Mode, Some(&weight)), &[6.0; 2], 1e-6);
}

#[test]
fn missing_targets_and_zero_weights_are_ignored() {
    assert_close(
        &no_trees(Objective::L2, &[1., f32::NAN, 3.], None),
        &[2.0],
        1e-6,
    );
    assert_close(
        &no_trees(Objective::L2, &[1., 50., 3.], Some(&[1., 0., 3.])),
        &[2.5],
        1e-6,
    );
}

#[test]
fn quantile_forecasts_have_the_requested_coverage_and_never_cross() {
    let (n, t) = (2000, 3);
    let raw = noise(n * t, 11);
    let e = noise(n, 12);
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    let y: Vec<f32> = (0..n)
        .map(|i| raw[i * t + 2] * 5.0 + e[i] * (1.0 + raw[i * t]))
        .collect();
    let p = Params {
        objective: Objective::Quantile(vec![0.1, 0.5, 0.9]),
        n_estimators: 80,
        learning_rate: 0.1,
        max_leaves: 8,
        ..Params::default()
    };
    let pred = fit(&p, &data(&x, &y, 1), None, &mut quiet())
        .unwrap()
        .predict(&x, None)
        .unwrap();
    for (j, q) in [0.1f32, 0.5, 0.9].iter().enumerate() {
        let below = (0..n).filter(|&i| y[i] <= pred[i * 3 + j]).count() as f32 / n as f32;
        assert!((below - q).abs() < 0.05, "quantile {q} covers {below}");
    }
    assert!(pred.chunks(3).all(|c| c[0] <= c[1] && c[1] <= c[2]));
}

#[test]
fn missing_inputs_get_their_own_branch() {
    let n = 40;
    let v: Vec<f32> = (0..n)
        .map(|i| if i % 4 == 0 { f32::NAN } else { i as f32 })
        .collect();
    let y: Vec<f32> = v.iter().map(|v| f32::from(v.is_nan())).collect();
    let x = Windows::new(v, 1, n, 1, 1).unwrap();
    let m = fit(
        &Params {
            max_leaves: 2,
            ..one_tree()
        },
        &data(&x, &y, 1),
        None,
        &mut quiet(),
    )
    .unwrap();
    assert_close(&m.predict(&x, None).unwrap(), &y, 1e-6);
}

#[test]
fn random_projection_still_finds_the_informative_lag() {
    let (n, t, h) = (300, 10, 48);
    let raw = noise(n * t, 13);
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    let e = noise(n * h, 14);
    let y: Vec<f32> = (0..n * h)
        .map(|j| {
            (raw[j / h * t + 4] > 0.5) as u8 as f32 * ((j % h) as f32 * 0.3).sin() + 0.2 * e[j]
        })
        .collect();
    let m = fit(
        &Params {
            max_leaves: 2,
            ..one_tree()
        },
        &data(&x, &y, h),
        None,
        &mut quiet(),
    )
    .unwrap();
    assert!(matches!(
        m.importance()[0].feature,
        Feature::Past { lag: 5, .. }
    ));
}

#[test]
fn last_value_baseline_follows_levels_never_seen_in_training() {
    let n = 100;
    let ramp = |from: usize| {
        Windows::new((from..from + n + 2).map(|v| v as f32).collect(), 1, n, 3, 1).unwrap()
    };
    // Window i ends at i + 2; the two targets continue the ramp.
    let y: Vec<f32> = (0..n)
        .flat_map(|i| [i as f32 + 3., i as f32 + 4.])
        .collect();
    let p = Params {
        baseline: Baseline::Last,
        target_features: vec![0],
        n_estimators: 5,
        ..Params::default()
    };
    let m = fit(&p, &data(&ramp(0), &y, 2), None, &mut quiet()).unwrap();
    let pred = m.predict(&ramp(1000), None).unwrap();
    assert_close(&pred[..2], &[1003.0, 1004.0], 1e-3);
}

#[test]
fn seasonal_and_mean_baselines_use_the_window() {
    let x = Windows::new(vec![1., 2., 3., 4., f32::NAN, 6.], 1, 1, 6, 6).unwrap();
    let base = |baseline| {
        let p = Params {
            baseline,
            target_features: vec![0],
            ..one_tree()
        };
        // With zero targets, the constant cancels the baseline of the training window.
        let y = [0.0; 4];
        let m = fit(&p, &data(&x, &y, 4), None, &mut quiet()).unwrap();
        let other = Windows::new(vec![11., 12., 13., 24., f32::NAN, 16.], 1, 1, 6, 6).unwrap();
        m.predict(&other, None).unwrap()
    };
    // The means are 15.2 and 3.2.
    assert_close(&base(Baseline::Mean), &[12.0; 4], 1e-4);
    // 24, 12 (a season earlier, for the gap) and 16, minus 4, 2 and 6.
    let seasonal = [20.0, 10.0, 10.0, 20.0];
    assert_close(&base(Baseline::Seasonal(3)), &seasonal, 1e-4);
}

#[test]
fn early_stopping_keeps_only_the_best_rounds() {
    let (n, t) = (200, 4);
    let x = Windows::new(noise(n * t, 15), 1, n, t, t).unwrap();
    let y = noise(n, 16);
    let ex = Windows::new(noise(n * t, 17), 1, n, t, t).unwrap();
    let ey = noise(n, 18);
    let p = Params {
        n_estimators: 300,
        learning_rate: 0.3,
        early_stopping_rounds: 5,
        ..Params::default()
    };
    let mut losses = vec![];
    let m = fit(
        &p,
        &data(&x, &y, 1),
        Some(&data(&ex, &ey, 1)),
        &mut |s: Progress| {
            losses.push(s.eval_loss.unwrap());
            true
        },
    )
    .unwrap();
    assert!(losses.len() < 300, "pure noise must stop early");
    let pred = m.predict(&ex, None).unwrap();
    let mse = pred
        .iter()
        .zip(&ey)
        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
        .sum::<f64>()
        / n as f64;
    let best = losses.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!((mse - best).abs() < 1e-6, "{mse} vs {best}");
    assert!(m.n_trees() <= losses.len() - 5);
}

#[test]
fn rounds_per_output_give_the_model_that_early_stopping_kept() {
    let (n, t) = (200, 4);
    let x = Windows::new(noise(n * t, 15), 1, n, t, t).unwrap();
    let y = noise(n * 2, 16);
    let ex = Windows::new(noise(n * t, 17), 1, n, t, t).unwrap();
    let ey = noise(n * 2, 18);
    let data = |x, y| FitData {
        n_targets: 2,
        ..data(x, y, 1)
    };
    let p = Params {
        n_estimators: 100,
        learning_rate: 0.3,
        early_stopping_rounds: 5,
        early_stopping_per_output: true,
        ..Params::default()
    };
    let kept = fit(&p, &data(&x, &y), Some(&data(&ex, &ey)), &mut quiet()).unwrap();
    let again = Params {
        early_stopping_rounds: 0,
        early_stopping_per_output: false,
        rounds_per_output: kept.best_rounds().to_vec(),
        ..p.clone()
    };
    let refit = fit(&again, &data(&x, &y), Some(&data(&ex, &ey)), &mut quiet()).unwrap();
    assert_eq!(refit.best_rounds(), kept.best_rounds());
    assert_eq!(
        refit.predict(&ex, None).unwrap(),
        kept.predict(&ex, None).unwrap()
    );
    assert_eq!(refit.kept_loss(), None);

    // With squared errors, the loss of the model that is kept is that of its forecasts.
    let pred = kept.predict(&ex, None).unwrap();
    let mse = pred.iter().zip(&ey).map(|(p, y)| f64::from(p - y).powi(2));
    let mse = mse.sum::<f64>() / ey.len() as f64;
    let loss = kept.kept_loss().unwrap();
    assert!((loss / mse - 1.0).abs() < 1e-5 || (loss / (0.5 * mse) - 1.0).abs() < 1e-5);

    let short = Params {
        rounds_per_output: vec![1],
        ..again
    };
    assert!(fit(&short, &data(&x, &y), None, &mut quiet()).is_err());
}

#[test]
fn callback_can_stop_training() {
    let x = Windows::new(noise(100, 19), 1, 100, 1, 1).unwrap();
    let y = noise(100, 20);
    let m = fit(
        &Params::default(),
        &data(&x, &y, 1),
        None,
        &mut |s: Progress| s.round < 3,
    )
    .unwrap();
    assert_eq!(m.n_trees(), 3);
}

#[test]
fn reloaded_model_predicts_bit_for_bit_the_same() {
    let (n, t, h) = (150, 8, 3);
    let x = Windows::new(noise(n * t, 21), 1, n, t, t).unwrap();
    let y = noise(n * h, 22);
    let p = Params {
        n_estimators: 20,
        rolling_windows: vec![4],
        ..Params::default()
    };
    let m = fit(&p, &data(&x, &y, h), None, &mut quiet()).unwrap();
    let again = Model::from_json(&m.to_json()).unwrap();
    assert_eq!(
        m.predict(&x, None).unwrap(),
        again.predict(&x, None).unwrap()
    );
    assert!(Model::from_json("{}").is_err());
}

#[test]
fn row_sampling_is_reproducible_and_seeded() {
    let (n, t) = (300, 5);
    let x = Windows::new(noise(n * t, 23), 1, n, t, t).unwrap();
    let y = noise(n, 24);
    let run = |seed| {
        let p = Params {
            n_estimators: 5,
            subsample: 0.5,
            colsample: 0.6,
            seed,
            ..Params::default()
        };
        fit(&p, &data(&x, &y, 1), None, &mut quiet())
            .unwrap()
            .predict(&x, None)
            .unwrap()
    };
    assert_eq!(run(1), run(1));
    assert_ne!(run(1), run(2));
}

#[test]
fn invalid_requests_are_rejected() {
    let x = Windows::new(noise(40, 25), 1, 10, 4, 4).unwrap();
    let y = noise(10, 26);
    let bad = |p: Params| fit(&p, &data(&x, &y, 1), None, &mut quiet()).is_err();
    let d = Params::default;
    assert!(!bad(d()));
    assert!(
        bad(Params {
            lags: Some(vec![4]),
            ..d()
        }),
        "lag beyond the window"
    );
    assert!(bad(Params {
        rolling_windows: vec![5],
        ..d()
    }));
    assert!(bad(Params {
        max_bins: 300,
        ..d()
    }));
    assert!(bad(Params {
        sketch_dim: 3,
        ..d()
    }));
    assert!(bad(Params {
        max_leaves: 1,
        ..d()
    }));
    assert!(bad(Params {
        subsample: 0.0,
        ..d()
    }));
    assert!(bad(Params {
        learning_rate: f32::NAN,
        ..d()
    }));
    assert!(
        bad(Params {
            baseline: Baseline::Last,
            ..d()
        }),
        "needs target_features"
    );
    assert!(bad(Params {
        objective: Objective::Quantile(vec![0.9, 0.1]),
        ..d()
    }));
    assert!(bad(Params {
        objective: Objective::Huber(0.0),
        ..d()
    }));
    assert!(
        bad(Params {
            seasonal_lags: vec![2],
            ..d()
        }),
        "needs the step strategy"
    );
    let short = [0.0; 3];
    let wrong = FitData {
        x: &x,
        future: None,
        y: &short,
        weight: None,
        init: None,
        horizon: 1,
        n_targets: 1,
    };
    assert!(fit(&d(), &wrong, None, &mut quiet()).is_err());
    let all_nan = [f32::NAN; 10];
    assert!(fit(&d(), &data(&x, &all_nan, 1), None, &mut quiet()).is_err());

    let m = fit(&d(), &data(&x, &y, 1), None, &mut quiet()).unwrap();
    let other = Windows::new(vec![0.; 6], 2, 1, 3, 3).unwrap();
    assert!(
        m.predict(&other, None).is_err(),
        "shape differs from training"
    );
    assert!(
        m.predict(&x, Some(&x)).is_err(),
        "model was trained without future inputs"
    );
}

#[test]
fn step_strategy_equals_boosting_on_the_expanded_table() {
    // Repeating every window per step, with the step as a known input, is the same problem.
    // At most 254 distinct inputs, so that both tables get the same bins.
    let (n, t, h) = (50, 5, 4);
    let raw = noise(n * t, 31);
    let mut y: Vec<f32> = noise(n * h, 32);
    (0..n * h).for_each(|j| y[j] += raw[j / h * t + 1] * (j % h) as f32);
    for s in 0..h {
        // Zero mean per step, so that both start from the same constant.
        let mean = (0..n).map(|i| y[i * h + s]).sum::<f32>() / n as f32;
        (0..n).for_each(|i| y[i * h + s] -= mean);
    }
    let p = Params {
        linear_leaves: false,
        strategy: Strategy::Step,
        n_estimators: 5,
        learning_rate: 0.3,
        max_leaves: 12,
        ..one_tree()
    };
    let p = Params {
        min_samples_leaf: 7,
        ..p
    };
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    let a = fit(&p, &data(&x, &y, h), None, &mut quiet()).unwrap();

    let long: Vec<f32> = (0..n * h)
        .flat_map(|j| raw[j / h * t..][..t].to_vec())
        .collect();
    let long = Windows::new(long, 1, n * h, t, t).unwrap();
    let step = Windows::new((0..n * h).map(|j| (j % h) as f32).collect(), 1, n * h, 1, 1).unwrap();
    let p = Params {
        strategy: Strategy::Trajectory,
        ..p
    };
    let d = FitData {
        future: Some(&step),
        ..data(&long, &y, 1)
    };
    let b = fit(&p, &d, None, &mut quiet()).unwrap();
    assert!(a.importance().iter().any(|i| i.feature == Feature::Step));
    assert!(a
        .importance()
        .iter()
        .any(|i| matches!(i.feature, Feature::Past { .. })));
    assert_close(
        &a.predict(&x, None).unwrap(),
        &b.predict(&long, Some(&step)).unwrap(),
        1e-4,
    );
}

#[test]
fn one_split_suffices_when_the_target_repeats_its_own_phase() {
    // The two phases have different means, but a single split on the same-phase lag explains
    // everything. Removing a mean per step first would force the trees to learn it back.
    let (n, h) = (60, 2);
    let u = noise(n * h, 33);
    let raw: Vec<f32> = (0..n * h)
        .map(|j| f32::from(u[j] < if j % 2 == 0 { 0.2 } else { 0.8 }))
        .collect();
    let x = Windows::new(raw.clone(), 1, n, 2, 2).unwrap();
    let p = Params {
        strategy: Strategy::Step,
        seasonal_lags: vec![2],
        max_leaves: 2,
        ..one_tree()
    };
    let m = fit(&p, &data(&x, &raw, h), None, &mut quiet()).unwrap();
    assert_close(&m.predict(&x, None).unwrap(), &raw, 1e-5);
}

#[test]
fn thresholds_sit_in_the_middle_of_a_gap() {
    // Only 0..=2 and 8..=10 carry weight; everything between them is unknown territory.
    let v: Vec<f32> = (0..=10).map(|v| v as f32).collect();
    let y: Vec<f32> = v.iter().map(|&v| f32::from(v >= 8.0)).collect();
    let weight: Vec<f32> = v.iter().map(|&v| f32::from(v <= 2.0 || v >= 8.0)).collect();
    let x = Windows::new(v, 1, 11, 1, 1).unwrap();
    let d = FitData {
        weight: Some(&weight),
        init: None,
        ..data(&x, &y, 1)
    };
    let m = fit(
        &Params {
            max_leaves: 2,
            ..one_tree()
        },
        &d,
        None,
        &mut quiet(),
    )
    .unwrap();
    let new = Windows::new(vec![4.0, 6.0], 1, 2, 1, 1).unwrap();
    assert_close(&m.predict(&new, None).unwrap(), &[0.0, 1.0], 1e-6);
}

#[test]
fn unseen_large_values_do_not_join_the_missing_branch() {
    // Same idea for a split that separates missing from present: 9 and 10 have no weight.
    let mut v: Vec<f32> = (0..=10).map(|v| v as f32).collect();
    v.extend([f32::NAN; 6]);
    let y: Vec<f32> = v.iter().map(|v| f32::from(v.is_nan())).collect();
    let weight: Vec<f32> = v
        .iter()
        .map(|&v| f32::from(v.is_nan() || v < 9.0))
        .collect();
    let x = Windows::new(v, 1, 17, 1, 1).unwrap();
    let d = FitData {
        weight: Some(&weight),
        init: None,
        ..data(&x, &y, 1)
    };
    let m = fit(
        &Params {
            max_leaves: 2,
            ..one_tree()
        },
        &d,
        None,
        &mut quiet(),
    )
    .unwrap();
    let new = Windows::new(vec![10.0, f32::NAN], 1, 2, 1, 1).unwrap();
    assert_close(&m.predict(&new, None).unwrap(), &[0.0, 1.0], 1e-6);
}

fn causal() -> Params {
    Params {
        strategy: Strategy::Causal,
        ..one_tree()
    }
}

#[test]
fn causal_steps_boost_from_the_previous_steps_forecast() {
    let (n, t) = (80, 4);
    let raw = noise(n * t, 41);
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    // Each step adds one binary effect to the step before it, so two leaves per step are enough
    // only if step h starts from what step h - 1 already explains.
    let y: Vec<f32> = (0..n)
        .flat_map(|i| {
            let on = |lag: usize| f32::from(raw[i * t + t - 1 - lag] > 0.5);
            let first = 4.0 * on(2);
            [
                first,
                first + 10.0 * on(0),
                first + 10.0 * on(0) - 7.0 * on(3),
            ]
        })
        .collect();
    let p = Params {
        max_leaves: 2,
        ..causal()
    };
    let m = fit(&p, &data(&x, &y, 3), None, &mut quiet()).unwrap();
    assert_eq!((m.n_rounds(), m.n_trees()), (1, 3));
    assert_close(&m.predict(&x, None).unwrap(), &y, 1e-4);
    assert_close(
        &Model::from_json(&m.to_json())
            .unwrap()
            .predict(&x, None)
            .unwrap(),
        &y,
        1e-4,
    );
}

#[test]
fn causal_forecasts_do_not_depend_on_later_steps() {
    let (n, t, h) = (90, 5, 4);
    let x = Windows::new(noise(n * t, 42), 1, n, t, t).unwrap();
    let known = noise(n * h, 43);
    let y: Vec<f32> = known
        .iter()
        .zip(noise(n * h, 44))
        .map(|(a, b)| 3.0 * a + b)
        .collect();
    let cut =
        |v: &[f32], to: usize| -> Vec<f32> { v.chunks(h).flat_map(|w| w[..to].to_vec()).collect() };
    let p = Params {
        n_estimators: 15,
        learning_rate: 0.3,
        min_samples_leaf: 5,
        colsample: 0.5,
        ..causal()
    };
    let train = |to: usize| {
        let (y, f) = (
            cut(&y, to),
            Windows::new(cut(&known, to), 1, n, to, to).unwrap(),
        );
        let d = FitData {
            future: Some(&f),
            ..data(&x, &y, to)
        };
        let m = fit(&p, &d, None, &mut quiet()).unwrap();
        let pred = m.predict(&x, Some(&f)).unwrap();
        (m, pred)
    };
    let (full, pred) = train(h);
    // Training: later targets and inputs leave earlier steps untouched.
    assert_close(&cut(&pred, 2), &train(2).1, 1e-5);
    // Prediction: changing the inputs of the last step changes the last step only.
    let changed = known
        .iter()
        .enumerate()
        .map(|(i, v)| if i % h == h - 1 { 1.0 - v } else { *v });
    let f = Windows::new(changed.collect(), 1, n, h, h).unwrap();
    let after = full.predict(&x, Some(&f)).unwrap();
    assert_eq!(cut(&after, h - 1), cut(&pred, h - 1));
    assert_ne!(after, pred);
}

#[test]
fn causal_early_stopping_keeps_whole_rounds() {
    let (n, t, h) = (120, 4, 3);
    let (x, ex) = (noise(n * t, 45), noise(n * t, 46));
    let target = |x: &[f32], seed| -> Vec<f32> {
        let e = noise(n * h, seed);
        (0..n * h)
            .map(|i| 4.0 * x[i / h * t + t - 1] + e[i])
            .collect()
    };
    let (y, ey) = (target(&x, 47), target(&ex, 48));
    let (x, ex) = (
        Windows::new(x, 1, n, t, t).unwrap(),
        Windows::new(ex, 1, n, t, t).unwrap(),
    );
    let p = Params {
        n_estimators: 200,
        learning_rate: 0.3,
        early_stopping_rounds: 5,
        min_samples_leaf: 10,
        ..causal()
    };
    let mut losses = vec![];
    let held = data(&ex, &ey, h);
    let m = fit(&p, &data(&x, &y, h), Some(&held), &mut |p| {
        losses.push(p.eval_loss.unwrap());
        true
    })
    .unwrap();
    assert!(losses.len() < 200);
    let best = losses.iter().copied().fold(f64::INFINITY, f64::min);
    assert_eq!(
        m.n_rounds(),
        losses.iter().position(|&l| l == best).unwrap() + 1
    );
    assert_eq!(m.n_trees(), m.n_rounds() * h);
    let pred = m.predict(&ex, None).unwrap();
    let mse = pred
        .iter()
        .zip(&ey)
        .map(|(p, y)| ((p - y) as f64).powi(2))
        .sum::<f64>();
    assert!((mse / (n * h) as f64 - best).abs() < 1e-5);
}

#[test]
fn causal_step_without_targets_repeats_the_previous_forecast() {
    let (n, t) = (50, 3);
    let x = Windows::new(noise(n * t, 49), 1, n, t, t).unwrap();
    let y: Vec<f32> = (0..n)
        .flat_map(|i| [5.0 + noise(n, 50)[i], f32::NAN])
        .collect();
    let m = fit(&causal(), &data(&x, &y, 2), None, &mut quiet()).unwrap();
    for step in m.predict(&x, None).unwrap().chunks(2) {
        assert_eq!(step[0], step[1]);
    }
}

/// Step 0 adds up all lags; step 1 only says whether that sum is large.
fn sum_then_threshold(seed: u64) -> (Windows, Vec<f32>) {
    let (n, t) = (400, 6);
    let raw = noise(n * t, seed);
    let y = raw
        .chunks(t)
        .flat_map(|w| {
            let sum: f32 = w.iter().sum();
            [sum, 4.0 * f32::from(sum > t as f32 / 2.0)]
        })
        .collect();
    (Windows::new(raw, 1, n, t, t).unwrap(), y)
}

fn with_neighbors(before: usize, after: usize) -> Params {
    Params {
        strategy: Strategy::Step,
        neighbors: (before, after),
        n_estimators: 60,
        learning_rate: 0.2,
        max_leaves: 6,
        min_samples_leaf: 10,
        max_bins: 64,
        ..one_tree()
    }
}

fn offsets(m: &Model) -> Vec<i32> {
    let mut out: Vec<i32> = m
        .importance()
        .iter()
        .filter_map(|i| match i.feature {
            Feature::Forecast { offset, .. } => Some(offset),
            _ => None,
        })
        .collect();
    out.sort();
    out
}

#[test]
fn steps_can_learn_from_the_forecasts_of_their_neighbors() {
    let error = |p: &Params| {
        let mut sum = 0.0;
        let mut read = vec![];
        for seed in (61..).step_by(100).take(6) {
            let ((x, y), (ex, ey)) = (sum_then_threshold(seed), sum_then_threshold(seed + 1));
            let m = fit(p, &data(&x, &y, 2), None, &mut quiet()).unwrap();
            let pred = m.predict(&ex, None).unwrap();
            let late = pred.iter().zip(&ey).skip(1).step_by(2);
            sum += late.map(|(p, y)| (p - y).powi(2)).sum::<f32>();
            read = offsets(&m);
        }
        (sum, read)
    };
    let (alone, none) = error(&with_neighbors(0, 0));
    let (helped, before) = error(&with_neighbors(1, 0));
    assert!(helped < 0.9 * alone, "{helped} vs {alone}");
    assert_eq!((none, before), (vec![], vec![-1]));
    // Two-way: the first step may read the second as well.
    assert_eq!(error(&with_neighbors(1, 1)).1, vec![-1, 1]);
    assert_eq!(error(&with_neighbors(0, 1)).1, vec![1]);
}

#[test]
fn prediction_replays_the_neighbor_forecasts_of_every_round() {
    let ((x, y), (ex, ey)) = (sum_then_threshold(63), sum_then_threshold(64));
    let mut last = None;
    let held = data(&ex, &ey, 2);
    let m = fit(
        &with_neighbors(1, 1),
        &data(&x, &y, 2),
        Some(&held),
        &mut |p| {
            last = p.eval_loss;
            true
        },
    )
    .unwrap();
    let mse = |x: &Windows, y: &[f32]| {
        let pred = m.predict(x, None).unwrap();
        pred.iter()
            .zip(y)
            .map(|(p, y)| ((p - y) as f64).powi(2))
            .sum::<f64>()
            / y.len() as f64
    };
    assert!((mse(&ex, &ey) - last.unwrap()).abs() < 1e-9);
    // A window's forecast does not depend on which others are predicted with it.
    let reloaded = Model::from_json(&m.to_json()).unwrap();
    let all = m.predict(&ex, None).unwrap();
    let raw = noise(400 * 6, 64);
    let one = Windows::new(raw[6 * 7..6 * 8].to_vec(), 1, 1, 6, 6).unwrap();
    assert_eq!(reloaded.predict(&one, None).unwrap(), all[14..16]);
}

#[test]
fn looking_back_only_keeps_later_inputs_out() {
    let (n, t, h) = (200, 4, 5);
    let x = Windows::new(noise(n * t, 65), 1, n, t, t).unwrap();
    let known = noise(n * h, 66);
    let y: Vec<f32> = known
        .chunks(h)
        .flat_map(|w| {
            w.iter()
                .scan(0.0, |s, v| {
                    *s += v;
                    Some(*s)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let f = Windows::new(known.clone(), 1, n, h, h).unwrap();
    let changed = known
        .iter()
        .enumerate()
        .map(|(i, v)| if i % h == 3 { 1.0 - v } else { *v });
    let g = Windows::new(changed.collect(), 1, n, h, h).unwrap();
    let differs = |before, after| -> Vec<bool> {
        let d = FitData {
            future: Some(&f),
            ..data(&x, &y, h)
        };
        let m = fit(&with_neighbors(before, after), &d, None, &mut quiet()).unwrap();
        let (a, b) = (
            m.predict(&x, Some(&f)).unwrap(),
            m.predict(&x, Some(&g)).unwrap(),
        );
        (0..h)
            .map(|s| (0..n).any(|i| a[i * h + s] != b[i * h + s]))
            .collect()
    };
    assert_eq!(differs(1, 0), [false, false, false, true, true]);
    assert_eq!(differs(0, 1), [true, true, true, true, false]);
}

#[test]
fn neighbors_need_the_step_strategy() {
    let (x, y) = sum_then_threshold(67);
    for strategy in [Strategy::Trajectory, Strategy::Causal] {
        let p = Params {
            strategy,
            ..with_neighbors(1, 0)
        };
        assert!(fit(&p, &data(&x, &y, 2), None, &mut quiet()).is_err());
    }
}

fn straight_lines(extrapolate: bool) -> Params {
    Params {
        linear_leaves: false,
        extrapolate,
        n_estimators: 200,
        learning_rate: 0.1,
        max_leaves: 8,
        min_samples_leaf: 10,
        max_bins: 32,
        lambda_l2: 1.0,
        ..one_tree()
    }
}

/// Windows of two steps whose last value is `x`; the other one is noise.
fn ending_in(x: &[f32], seed: u64) -> Windows {
    let e = noise(x.len(), seed);
    let values = x.iter().zip(e).flat_map(|(x, e)| [e, *x]).collect();
    Windows::new(values, 1, x.len(), 2, 2).unwrap()
}

#[test]
fn edge_bins_extrapolate_linearly_when_asked() {
    let raw = noise(600, 71);
    let x = ending_in(&raw, 72);
    // Rising in one step, falling in the other.
    let y: Vec<f32> = raw.iter().flat_map(|v| [10.0 * v, 3.0 - 4.0 * v]).collect();
    let outside = [1.02, -0.02];
    let truth: Vec<f32> = outside
        .iter()
        .flat_map(|v| [10.0 * v, 3.0 - 4.0 * v])
        .collect();
    let error = |p: Params| {
        let m = fit(&p, &data(&x, &y, 2), None, &mut quiet()).unwrap();
        let pred = m.predict(&ending_in(&outside, 73), None).unwrap();
        pred.iter()
            .zip(&truth)
            .map(|(p, y)| (p - y).abs())
            .fold(0.0, f32::max)
    };
    for objective in [Objective::L2, Objective::L1, Objective::Huber(1.0)] {
        for strategy in [Strategy::Trajectory, Strategy::Step, Strategy::Causal] {
            let p = |extrapolate| Params {
                objective: objective.clone(),
                strategy,
                ..straight_lines(extrapolate)
            };
            let (flat, line) = (error(p(false)), error(p(true)));
            assert!(
                line < 0.5 * flat,
                "{objective:?} {strategy:?}: {line} vs {flat}"
            );
        }
    }
}

#[test]
fn extrapolation_stops_at_twice_the_reach_of_the_training_data() {
    let raw = noise(600, 74);
    let y: Vec<f32> = raw.iter().map(|v| 10.0 * v).collect();
    let m = fit(
        &straight_lines(true),
        &data(&ending_in(&raw, 75), &y, 1),
        None,
        &mut quiet(),
    );
    let far = |v: f32| {
        m.as_ref()
            .unwrap()
            .predict(&ending_in(&[v], 76), None)
            .unwrap()[0]
    };
    assert!(far(1.02) > far(1.0));
    assert_eq!(far(1e3), far(1e30));
    // The outermost of 32 bins is about 1/32 wide, so the line ends near 1 + 1/32.
    assert!(far(1e30) < 11.0, "{}", far(1e30));
    assert!(far(f32::NAN).is_finite());
}

#[test]
fn prediction_replays_training_with_extrapolation() {
    let (n, t, h) = (300, 4, 3);
    let x = Windows::new(noise(n * t, 77), 1, n, t, t).unwrap();
    let f = Windows::new(noise(n * h, 78), 1, n, h, h).unwrap();
    let e = noise(n * h, 79);
    let y: Vec<f32> = (0..n * h).map(|i| (3.0 * e[i]).exp()).collect();
    let base = straight_lines(true);
    for p in [
        base.clone(),
        Params {
            linear_leaves: true,
            ..base.clone()
        },
        Params {
            strategy: Strategy::Causal,
            ..base.clone()
        },
        Params {
            strategy: Strategy::Step,
            neighbors: (1, 1),
            seasonal_lags: vec![2],
            ..base
        },
    ] {
        let d = FitData {
            future: Some(&f),
            ..data(&x, &y, h)
        };
        let mut last = 0.0;
        // With neighbours, training itself routes rows by forecasts that leave them out.
        let m = fit(&p, &d, Some(&d), &mut |p| {
            last = p.eval_loss.unwrap();
            true
        })
        .unwrap();
        let m = Model::from_json(&m.to_json()).unwrap();
        let pred = m.predict(&x, Some(&f)).unwrap();
        let mse = pred
            .iter()
            .zip(&y)
            .map(|(p, y)| ((p - y) as f64).powi(2))
            .sum::<f64>();
        assert!((mse / y.len() as f64 - last).abs() < 1e-5 * last);
    }
}

#[test]
fn neighbor_forecasts_do_not_leak_the_targets_of_their_own_window() {
    // All steps of a window share one shock that no input explains. A neighbour's forecast that
    // was fitted to this very window would give the shock away in training, and only there.
    let (n, t, h) = (300, 4, 4);
    let sample = |seed: u64| {
        let (shock, e) = (noise(n, seed), noise(n * h, seed + 1));
        let y: Vec<f32> = (0..n * h).map(|i| shock[i / h] + 0.1 * e[i]).collect();
        (Windows::new(noise(n * t, seed + 2), 1, n, t, t).unwrap(), y)
    };
    let ((x, y), (ex, ey)) = (sample(81), sample(91));
    let error = |neighbors: usize, linear_leaves: bool| {
        let p = Params {
            linear_leaves,
            lambda_l2: 1.0,
            max_leaves: 16,
            ..with_neighbors(neighbors, neighbors)
        };
        let m = fit(&p, &data(&x, &y, h), None, &mut quiet()).unwrap();
        let pred = m.predict(&ex, None).unwrap();
        pred.iter()
            .zip(&ey)
            .map(|(p, y)| (p - y).powi(2))
            .sum::<f32>()
            / ey.len() as f32
    };
    for linear_leaves in [false, true] {
        let (without, with) = (error(0, linear_leaves), error(3, linear_leaves));
        assert!(
            with < 1.05 * without,
            "{linear_leaves}: {with} vs {without}"
        );
    }
}

#[test]
fn neighbors_work_with_fewer_windows_than_folds() {
    for n in 1..7 {
        let x = Windows::new(noise(n * 4, 95), 1, n, 4, 4).unwrap();
        let y = noise(n * 3, 96);
        let p = Params {
            min_samples_leaf: 1,
            linear_leaves: true,
            ..with_neighbors(1, 1)
        };
        let m = fit(&p, &data(&x, &y, 3), None, &mut quiet()).unwrap();
        assert!(m.predict(&x, None).unwrap().iter().all(|p| p.is_finite()));
    }
}

#[test]
fn linear_leaves_fit_lines_that_constant_leaves_need_many_splits_for() {
    // Two regimes with different slopes: one split and two lines describe the data exactly.
    let raw = noise(400, 101);
    let kink = |v: f32| if v > 0.5 { 9.0 * v } else { 2.0 - 3.0 * v };
    let y: Vec<f32> = raw.iter().map(|&v| kink(v)).collect();
    let x = ending_in(&raw, 102);
    for objective in [Objective::L2, Objective::L1] {
        let error = |linear_leaves| {
            let p = Params {
                objective: objective.clone(),
                linear_leaves,
                max_leaves: 2,
                min_samples_leaf: 10,
                ..one_tree()
            };
            let m = fit(&p, &data(&x, &y, 1), None, &mut quiet()).unwrap();
            let pred = m.predict(&x, None).unwrap();
            pred.iter().zip(&y).map(|(p, y)| (p - y).abs()).sum::<f32>() / y.len() as f32
        };
        let (flat, line) = (error(false), error(true));
        assert!(line < 0.05 * flat, "{objective:?}: {line} vs {flat}");
    }
}

#[test]
fn outer_quantiles_follow_lines_too() {
    let raw = noise(400, 106);
    let y: Vec<f32> = raw.iter().map(|v| 10.0 * v).collect();
    let x = ending_in(&raw, 107);
    let p = Params {
        objective: Objective::Quantile(vec![0.1, 0.9]),
        linear_leaves: true,
        max_leaves: 2,
        min_samples_leaf: 10,
        ..one_tree()
    };
    let m = fit(&p, &data(&x, &y, 1), None, &mut quiet()).unwrap();
    for (pred, y) in m.predict(&x, None).unwrap().chunks(2).zip(&y) {
        assert!(
            (pred[0] - y).abs() < 0.05 && (pred[1] - y).abs() < 0.05,
            "{pred:?} vs {y}"
        );
    }
}

#[test]
fn linear_leaves_stay_within_the_training_range_unless_they_may_extrapolate() {
    let raw = noise(600, 103);
    let y: Vec<f32> = raw.iter().map(|v| 10.0 * v).collect();
    let at = |extrapolate: bool, v: f32| {
        let p = Params {
            linear_leaves: true,
            ..straight_lines(extrapolate)
        };
        let m = fit(&p, &data(&ending_in(&raw, 104), &y, 1), None, &mut quiet()).unwrap();
        m.predict(&ending_in(&[v], 105), None).unwrap()[0]
    };
    let top = raw.iter().copied().fold(0.0, f32::max);
    assert_eq!(at(false, top), at(false, 5.0));
    assert!((at(false, 5.0) - 10.0).abs() < 0.1);
    assert!((at(true, 1.02) - 10.2).abs() < 0.1, "{}", at(true, 1.02));
    assert_eq!(at(true, 1e3), at(true, 1e30));
    assert!(at(true, 1e30) < 11.0);
    assert!(at(true, f32::NAN).is_finite());
}

#[test]
fn huber_starts_where_the_targets_are() {
    let raw = noise(500, 81);
    let x = Windows::new(raw.clone(), 1, 500, 1, 1).unwrap();
    let mut y: Vec<f32> = raw.iter().map(|v| 100.0 + v).collect();
    y[0] = 1e6; // An outlier must not move the start.
    let p = Params {
        objective: Objective::Huber(1.0),
        ..Params::default()
    };
    let m = fit(&p, &data(&x, &y, 1), None, &mut quiet()).unwrap();
    assert!(m.n_rounds() > 0);
    assert_close(&m.predict(&x, None).unwrap()[1..], &y[1..], 0.2);
}

#[test]
fn rounds_without_splits_still_move_the_forecast() {
    let x = Windows::new(vec![0.0; 10], 1, 10, 1, 1).unwrap();
    let (y, init) = (vec![10.0; 10], vec![0.0; 10]);
    let d = FitData {
        init: Some(&init),
        ..data(&x, &y, 1)
    };
    let m = fit(&Params::default(), &d, None, &mut quiet()).unwrap();
    let pred = m.predict_from(&x, None, Some(&init)).unwrap();
    assert_close(&pred, &y, 0.01);
}

#[test]
fn trimmed_lines_go_flat_before_the_most_extreme_rows() {
    let raw = noise(400, 108);
    let y: Vec<f32> = raw.iter().map(|v| 10.0 * v).collect();
    let mut sorted = raw.clone();
    sorted.sort_by(f32::total_cmp);
    let at = |line_trim: f64, v: f32| {
        let p = Params {
            linear_leaves: true,
            line_trim,
            max_leaves: 2,
            min_samples_leaf: 10,
            ..one_tree()
        };
        let m = fit(&p, &data(&ending_in(&raw, 109), &y, 1), None, &mut quiet()).unwrap();
        m.predict(&ending_in(&[v], 110), None).unwrap()[0]
    };
    // The outer leaves hold at least 10 rows, so a tenth of their rows is more than one.
    let (low, high) = (sorted[0], sorted[399]);
    assert!(at(0.0, high) > at(0.0, sorted[398]) && at(0.0, low) < at(0.0, sorted[1]));
    assert_eq!(at(0.1, high), at(0.1, sorted[398]));
    assert_eq!(at(0.1, low), at(0.1, sorted[1]));
    // In between the line is as steep as before.
    assert!((at(0.1, 0.5) - 5.0).abs() < 0.5, "{}", at(0.1, 0.5));
    let rise = at(0.1, high) - at(0.1, low);
    assert!((7.0..9.99).contains(&rise), "{rise}");
}

#[test]
fn trimmed_lines_do_not_carry_an_ordinary_slope_to_rare_spikes() {
    // Two spikes, too few to have a leaf of their own or to tilt a line, where the target rises no further.
    let mut raw = noise(400, 111);
    let mut y: Vec<f32> = raw.iter().map(|v| 10.0 * v).collect();
    for i in [100, 300] {
        (raw[i], y[i]) = (5.0, 10.0);
    }
    let at_spike = |line_trim: f64| {
        let p = Params {
            objective: Objective::L1,
            linear_leaves: true,
            line_trim,
            max_leaves: 2,
            min_samples_leaf: 100,
            ..one_tree()
        };
        let m = fit(&p, &data(&ending_in(&raw, 112), &y, 1), None, &mut quiet()).unwrap();
        m.predict(&ending_in(&[5.0], 113), None).unwrap()[0]
    };
    assert!(at_spike(0.0) > 40.0, "{}", at_spike(0.0));
    assert!((9.0..11.0).contains(&at_spike(0.1)), "{}", at_spike(0.1));
}

#[test]
fn line_trim_must_leave_a_line() {
    let raw = noise(50, 114);
    let fitted = |line_trim| {
        let p = Params {
            line_trim,
            ..one_tree()
        };
        fit(
            &p,
            &data(&ending_in(&raw, 115), &raw, 1),
            None,
            &mut quiet(),
        )
    };
    for wrong in [-0.1, 0.5, f64::NAN] {
        let error = fitted(wrong).expect_err("must be refused").to_string();
        assert!(error.contains("line_trim"), "{error}");
    }
    assert!(fitted(0.49).is_ok());
}

#[test]
fn an_automatic_sketch_searches_up_to_eight_outputs_exactly() {
    let (n, t) = (600, 8);
    let raw = noise(n * t, 11);
    let x = Windows::new(raw.clone(), 1, n, t, t).unwrap();
    let forecast = |sketch_dim: usize, quantiles: usize, horizon: usize| {
        let y = noise(n * horizon, 12);
        let p = Params {
            objective: Objective::Quantile(
                (1..=quantiles)
                    .map(|q| q as f32 / (quantiles + 1) as f32)
                    .collect(),
            ),
            n_estimators: 20,
            sketch_dim,
            ..Params::default()
        };
        let m = fit(&p, &data(&x, &y, horizon), None, &mut quiet()).unwrap();
        m.predict(&x, None).unwrap()
    };
    assert_eq!(forecast(0, 5, 1), forecast(8, 5, 1));
    assert_ne!(forecast(0, 5, 1), forecast(4, 5, 1));
    assert_eq!(forecast(0, 3, 3), forecast(4, 3, 3));
    assert_ne!(forecast(0, 3, 3), forecast(8, 3, 3));
}

#[test]
fn a_metric_takes_the_place_of_the_loss_on_the_evaluation_data() {
    let (n, t) = (200, 4);
    let x = Windows::new(noise(n * t, 15), 1, n, t, t).unwrap();
    let (y, ey) = (noise(n, 16), noise(n, 17));
    let p = Params {
        n_estimators: 20,
        early_stopping_rounds: 5,
        eval_metric: Some(Metric::Mae),
        ..Params::default()
    };
    let eval = data(&x, &ey, 1);
    let model = fit(&p, &data(&x, &y, 1), Some(&eval), &mut quiet()).unwrap();
    let pred = model.predict(&x, None).unwrap();
    let mae = pred.iter().zip(&ey).map(|(p, y)| f64::from((p - y).abs()));
    let mae = mae.sum::<f64>() / n as f64;
    assert!((model.kept_loss().unwrap() / mae - 1.0).abs() < 1e-5);

    let wrong = Params {
        eval_metric: Some(Metric::Crps),
        ..p
    };
    assert!(fit(&wrong, &data(&x, &y, 1), Some(&eval), &mut quiet()).is_err());
}
