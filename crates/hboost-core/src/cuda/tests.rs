//! These need an NVIDIA GPU.

use super::clock::{Clock, Cpu};
use super::code;
use super::*;
use crate::booster::{fit_prepared_with, fit_with, Progress};
use crate::data::Windows;
use crate::grower::Node;
use crate::params::ClassLoss;
use crate::rng::Rng;
use crate::{
    EvalUnits, Failure, FitData, GrowPolicy, Metric, Model, Objective, Params, Prepared, Strategy,
};
use cudarc::driver::CudaContext;
use std::sync::Arc;
use std::time::Instant;

/// Windows of an hourly series with something to learn: a target, another input and a known series.
struct Series {
    x: Windows,
    future: Windows,
    y: Vec<f32>,
    weight: Option<Vec<f32>>,
    horizon: usize,
    n_targets: usize,
}

impl Series {
    fn new(n: usize, length: usize, horizon: usize) -> Self {
        let mut rng = Rng::new(5);
        let hours = n + length + horizon - 1;
        let (mut level, mut wind) = (0.0, 0.0);
        let rows: Vec<[f64; 3]> = (0..hours)
            .map(|t| {
                level = 0.98 * level + 0.2 * rng.normal();
                wind = 0.95 * wind + 0.3 * rng.normal();
                let day = (t as f64 * std::f64::consts::TAU / 24.0).sin();
                // Now and then a spike, which stretches the range of the gradients.
                let spike = if rng.below(500) == 0 { 30.0 } else { 0.0 };
                let price = 2.0 * day - wind * (1.0 + 0.5 * day) + level + spike;
                [price + 0.3 * rng.normal(), day + level, wind]
            })
            .collect();
        let past = rows[..hours - horizon]
            .iter()
            .flat_map(|r| [r[0] as f32, r[1] as f32]);
        let known = rows[length..].iter().map(|r| r[2] as f32);
        let y = (0..n).flat_map(|i| rows[length + i..][..horizon].iter().map(|r| r[0] as f32));
        Self {
            x: Windows::new(past.collect(), 2, n, length, 1).unwrap(),
            future: Windows::new(known.collect(), 1, n, horizon, 1).unwrap(),
            y: y.collect(),
            weight: None,
            horizon,
            n_targets: 1,
        }
    }

    /// The same with every step split into several targets, some of them missing, and with weights, of
    /// which some are zero.
    fn uneven(mut self, n_targets: usize) -> Self {
        let mut rng = Rng::new(8);
        self.horizon /= n_targets;
        self.n_targets = n_targets;
        let n = self.x.n_samples;
        let known = self.future.values[..n - 1 + self.horizon].to_vec();
        self.future = Windows::new(known, 1, n, self.horizon, 1).unwrap();
        let weight = |_| match rng.below(10) {
            0 => 0.0,
            _ => rng.unit() as f32,
        };
        self.weight = Some((0..self.y.len()).map(weight).collect());
        for y in self.y.iter_mut().step_by(7) {
            *y = f32::NAN;
        }
        self
    }

    /// The same with only whether a target is low, medium or high.
    fn classes(mut self) -> Self {
        for y in self.y.iter_mut().filter(|y| !y.is_nan()) {
            *y = if *y < -1.0 { 0.0 } else { 1.0 } + if *y > 1.0 { 1.0 } else { 0.0 };
        }
        self
    }

    /// The same with targets a tenth as large, as logarithms of prices, so that a spike stays a
    /// price of moderate size.
    fn prices(mut self) -> Self {
        self.y.iter_mut().for_each(|y| *y /= 10.0);
        self
    }

    fn data(&self) -> FitData<'_> {
        FitData {
            x: &self.x,
            future: Some(&self.future),
            y: &self.y,
            weight: self.weight.as_deref(),
            init: None,
            horizon: self.horizon,
            n_targets: self.n_targets,
        }
    }

    fn train(&self, params: &Params, gpu: Option<Tuning>) -> Result<(Model, f64), Failure> {
        let mut loss = f64::NAN;
        let model = fit_with(
            params,
            &self.data(),
            None,
            &mut |p| {
                loss = p.train_loss;
                true
            },
            gpu,
        )?;
        Ok((model, loss))
    }
}

type Case = (&'static str, Params);

/// Changes some parameters of small models.
fn with(change: impl FnOnce(&mut Params)) -> Params {
    let mut params = Params {
        n_estimators: 12,
        learning_rate: 0.2,
        target_features: vec![0],
        ..Params::default()
    };
    change(&mut params);
    params
}

fn step(change: impl FnOnce(&mut Params)) -> Params {
    with(|p| {
        p.strategy = Strategy::Step;
        change(p);
    })
}

fn causal(change: impl FnOnce(&mut Params)) -> Params {
    with(|p| {
        p.strategy = Strategy::Causal;
        p.n_estimators = 5;
        change(p);
    })
}

fn quantiles() -> Objective {
    Objective::Quantile(vec![0.1, 0.5, 0.9])
}

/// For any series.
fn cases() -> Vec<Case> {
    vec![
        ("plain", with(|_| ())),
        (
            "huber, penalties",
            with(|p| {
                p.objective = Objective::Huber(0.5);
                (p.lambda_l1, p.lambda_l2, p.min_leaf_weight) = (3.0, 5.0, 10.0);
            }),
        ),
        ("constant leaves", with(|p| p.linear_leaves = false)),
        (
            "lines at the ends, monotone",
            with(|p| {
                (p.linear_leaves, p.extrapolate) = (false, true);
                (p.monotone, p.monotone_future) = (vec![1, 0], vec![-1]);
            }),
        ),
        (
            "lines beyond the ends, monotone",
            with(|p| {
                p.extrapolate = true;
                (p.monotone, p.monotone_future) = (vec![1, 0], vec![-1]);
            }),
        ),
        ("dropout", with(|p| (p.drop_rate, p.max_drop) = (0.3, 4))),
        (
            "noise",
            with(|p| (p.random_strength, p.colsample_split) = (1.0, 0.4)),
        ),
        (
            "symmetric, noise",
            with(|p| {
                p.grow_policy = GrowPolicy::Symmetric;
                (p.random_strength, p.colsample_split) = (1.0, 0.4);
                p.monotone = vec![1, 0];
            }),
        ),
        (
            "samples",
            with(|p| {
                (p.subsample, p.bagging_temperature) = (0.6, 1.0);
                (p.colsample, p.colsample_gain) = (0.5, 0.2);
            }),
        ),
        (
            "tiny leaves",
            with(|p| (p.min_samples_leaf, p.max_leaves) = (1, 200)),
        ),
        (
            "few levels, one axis",
            with(|p| (p.max_leaves, p.max_depth, p.sketch_dim) = (0, 3, 1)),
        ),
        (
            "many bins and axes",
            with(|p| (p.max_bins, p.sketch_dim) = (254, 16)),
        ),
        (
            "trimmed lines",
            with(|p| (p.line_trim, p.extrapolate) = (0.05, true)),
        ),
        ("l1", with(|p| p.objective = Objective::L1)),
        (
            "l1, penalty, trimmed lines",
            with(|p| {
                p.objective = Objective::L1;
                (p.lambda_l1, p.line_trim) = (20.0, 0.1);
            }),
        ),
        ("mape", with(|p| p.objective = Objective::Mape)),
        (
            "quantiles, samples",
            with(|p| {
                p.objective = quantiles();
                (p.subsample, p.bagging_temperature) = (0.6, 1.0);
            }),
        ),
        (
            "quantiles, constant leaves",
            with(|p| (p.objective, p.linear_leaves) = (quantiles(), false)),
        ),
        ("causal", causal(|_| ())),
        (
            "causal, huber",
            causal(|p| p.objective = Objective::Huber(0.5)),
        ),
        ("causal, quantiles", causal(|p| p.objective = quantiles())),
        ("step", step(|p| p.seasonal_lags = vec![5, 24])),
        (
            "step, samples, huber",
            step(|p| {
                p.objective = Objective::Huber(0.5);
                (p.subsample, p.bagging_temperature) = (0.6, 1.0);
                (p.colsample, p.colsample_split) = (0.5, 0.7);
            }),
        ),
        (
            "step, symmetric, monotone",
            step(|p| {
                p.grow_policy = GrowPolicy::Symmetric;
                p.random_strength = 1.0;
                (p.monotone, p.monotone_future) = (vec![1, 0], vec![-1]);
            }),
        ),
        (
            "step, quantiles",
            step(|p| {
                p.objective = quantiles();
                (p.seasonal_lags, p.extrapolate) = (vec![24], true);
            }),
        ),
        (
            "step, few bins",
            // Fewer than the horizon has steps.
            step(|p| (p.max_bins, p.sketch_dim) = (3, 2)),
        ),
        (
            "neighbors",
            step(|p| (p.neighbors, p.n_estimators) = ((1, 1), 6)),
        ),
    ]
}

/// For series with several targets.
fn chains() -> Vec<Case> {
    let chain = |p: &mut Params| (p.chain, p.n_estimators) = (true, 5);
    vec![
        ("chain", with(chain)),
        (
            "rising chain",
            with(|p| {
                chain(p);
                p.gap_sign = 1;
            }),
        ),
        (
            "falling chain, monotone",
            with(|p| {
                chain(p);
                p.gap_sign = -1;
                p.monotone_future = vec![-1];
            }),
        ),
        (
            "rising chain, step, quantiles",
            step(|p| {
                chain(p);
                (p.gap_sign, p.objective) = (1, quantiles());
            }),
        ),
        (
            "falling chain, causal, balance",
            causal(|p| {
                chain(p);
                (p.gap_sign, p.balance) = (-1, 3);
            }),
        ),
        ("balance, l1", {
            with(|p| (p.balance, p.objective) = (1, Objective::L1))
        }),
    ]
}

/// For series of three classes.
fn of_classes() -> Vec<Case> {
    let of = |loss| Objective::Classes {
        loss,
        weights: vec![1.0, 0.5, 2.0],
    };
    vec![
        ("classes", with(|p| p.objective = of(ClassLoss::LogLoss))),
        (
            "focal, penalties",
            with(|p| {
                p.objective = of(ClassLoss::Focal(2.0));
                (p.lambda_l1, p.min_leaf_weight) = (3.0, 10.0);
            }),
        ),
        (
            "opposite penalty, step",
            step(|p| p.objective = of(ClassLoss::OppositePenalty(1.5))),
        ),
        (
            "wrong side, causal",
            causal(|p| p.objective = of(ClassLoss::WrongSide(1.5))),
        ),
    ]
}

/// For series of logarithms of prices.
fn of_bids() -> Vec<Case> {
    let bid = |p: &mut Params| p.objective = Objective::Bid(0.15);
    vec![
        ("bid", with(bid)),
        (
            "bid, step, samples",
            step(|p| {
                bid(p);
                (p.subsample, p.bagging_temperature) = (0.6, 1.0);
            }),
        ),
        ("bid, causal", causal(bid)),
    ]
}

/// Trains on both devices, and returns whether the models part.
fn compare(name: &str, series: &Series, params: &Params) -> bool {
    compare_with(name, series, params, Tuning::default())
}

fn compare_with(name: &str, series: &Series, params: &Params, tuning: Tuning) -> bool {
    let (cpu_model, cpu) = series.train(params, None).unwrap();
    let (gpu_model, gpu) = series.train(params, Some(tuning)).unwrap();
    let predict = |m: &Model| m.predict(&series.x, Some(&series.future)).unwrap();
    let (a, b) = (predict(&cpu_model), predict(&gpu_model));
    let apart = a.iter().zip(&b).map(|(a, b)| f64::from((a - b).abs()));
    let apart = apart.sum::<f64>() / a.len() as f64;
    let loss = (gpu / cpu - 1.0).abs();
    println!("{name}: loss {loss:.1e} apart, forecasts {apart:.1e}");
    assert_eq!(cpu_model.n_trees(), gpu_model.n_trees());
    let parted = parting(&cpu_model, &gpu_model);
    match parted {
        None => assert!(apart < 1e-5, "{name}: {apart} apart"),
        Some((tree, [a, b])) => {
            println!("  they part in tree {tree}, at gains of {a} and {b}");
            assert!((a / b - 1.0).abs() < 1e-3, "{name}: {a} and {b}");
        }
    }
    assert!(loss < 3e-2, "{name}: {gpu} and {cpu}");
    parted.is_some()
}

fn compare_all(series: &Series, cases: &[Case]) {
    compare_all_with(series, cases, Tuning::default());
}

fn compare_all_with(series: &Series, cases: &[Case], tuning: Tuning) {
    let part = |(name, params): &&Case| compare_with(name, series, params, tuning);
    let parted = cases.iter().filter(part).count();
    println!("{parted} of {} models part", cases.len());
    assert!(parted <= 1 + cases.len() / 6, "{parted} models part");
}

#[test]
fn the_gpu_does_the_same_as_the_cpu() {
    compare_all(&Series::new(3000, 48, 6), &cases());
}

#[test]
fn the_gpu_does_the_same_with_rounds_per_output() {
    let params = with(|p| (p.objective, p.rounds_per_output) = (quantiles(), vec![12, 0, 5]));
    compare_all(&Series::new(3000, 48, 6), &[("rounds per output", params)]);
}

#[test]
fn the_gpu_does_the_same_with_weights_and_missing_targets() {
    compare_all(&Series::new(3000, 48, 6).uneven(2), &cases());
}

#[test]
fn the_gpu_does_the_same_with_unit_weights() {
    // Weights of one are the count, which the GPU takes instead of adding them up.
    let mut series = Series::new(3000, 48, 6);
    series.weight = Some(vec![1.0; series.y.len()]);
    compare_all(&series, &cases());
    let mut series = Series::new(3000, 48, 6).uneven(2);
    series.weight = Some(vec![1.0; series.y.len()]);
    compare_all(&series, &cases());
}

#[test]
fn the_gpu_does_the_same_with_windows_of_one_step() {
    // What strategy "recursive" trains on: some of the windows have no target at all.
    let mut series = Series::new(6000, 48, 1);
    let absent = (0..6000).filter(|i| i % 60 >= 12);
    absent.for_each(|i| series.y[i] = f32::NAN);
    let some = ["plain", "samples", "trimmed lines", "l1", "mape"];
    let cases: Vec<Case> = (cases().into_iter())
        .filter(|c| some.contains(&c.0))
        .collect();
    compare_all(&series, &cases);
}

#[test]
fn the_gpu_does_the_same_with_chains_of_targets() {
    compare_all(&Series::new(3000, 48, 6).uneven(3), &chains());
}

#[test]
fn the_gpu_does_the_same_with_classes() {
    let series = Series::new(3000, 48, 6);
    compare_all(&series.classes(), &of_classes());
    let series = Series::new(3000, 48, 6).uneven(2);
    compare_all(&series.classes(), &of_classes());
}

#[test]
fn the_gpu_does_the_same_with_bids() {
    let series = Series::new(3000, 48, 6);
    compare_all(&series.prices(), &of_bids());
    let series = Series::new(3000, 48, 6).uneven(2);
    compare_all(&series.prices(), &of_bids());
}

#[test]
fn leaves_of_several_blocks_do_the_same_as_on_the_cpu() {
    // The last block is not full.
    let series = Series::new(9000, 24, 6);
    let some = ["plain", "symmetric, noise", "quantiles, samples", "step"];
    for (name, params) in cases().into_iter().filter(|c| some.contains(&c.0)) {
        compare(name, &series, &params);
    }
}

#[test]
fn a_horizon_of_more_steps_than_bins_does_the_same_as_on_the_cpu() {
    let series = Series::new(400, 48, 100);
    for season in [24, 7] {
        let params = step(|p| p.seasonal_lags = vec![season]);
        compare("long horizon", &series, &params);
    }
}

#[test]
fn fits_from_one_prepared_equal_separate_fits_on_the_gpu() {
    let series = Series::new(2000, 48, 12);
    let gpu = Some(Tuning::default());
    for params in [with(|_| {}), step(|_| {}), step(|p| p.neighbors = (1, 1))] {
        let prepared = Prepared::new(&params, &series.data(), None).unwrap();
        // Another width of the sketch needs other kernels, and the first again needs none that are new.
        let other = Params {
            max_leaves: 8,
            sketch_dim: 2,
            ..params.clone()
        };
        for p in [&params, &other, &params] {
            let data = series.data();
            let shared = fit_prepared_with(p, &prepared, &data, None, &mut |_| true, gpu).unwrap();
            let (own, _) = series.train(p, gpu).unwrap();
            assert_eq!(shared.to_json(), own.to_json(), "{p:?}");
        }
        assert_eq!(prepared.gpu.holds_inputs(), params.neighbors == (0, 0));
    }
}

/// Trains on the GPU with evaluation data, and compares what it says of the last round, or of what early
/// stopping kept, with the CPU on the same trees.
fn judged_as_on_the_cpu(
    name: &str,
    series: &Series,
    eval: &Series,
    params: &Params,
    units: Option<EvalUnits>,
) {
    let (train, held_out) = (series.data(), eval.data());
    let mut prepared = Prepared::new(params, &train, Some(&held_out)).unwrap();
    if let Some(units) = units.clone() {
        prepared.judge_in(units).unwrap();
    }
    let mut last = f64::NAN;
    let mut on_round = |p: Progress| {
        last = p.eval_loss.unwrap();
        true
    };
    let gpu = Some(Tuning::default());
    let model = fit_prepared_with(
        params,
        &prepared,
        &train,
        Some(&held_out),
        &mut on_round,
        gpu,
    )
    .unwrap();
    let (cpu, _) = model.judged_on_cpu(&held_out, units.as_ref());
    let found = match params.early_stopping_rounds {
        0 => last,
        _ => model.kept_loss().unwrap(),
    };
    assert!(
        (found - cpu).abs() <= 1e-5 * cpu.abs(),
        "{name}, {:?}: {found} on the GPU and {cpu} on the CPU",
        params.eval_metric
    );
}

/// Training and evaluation data of several targets with weights and missing ones.
fn uneven_pair(n_targets: usize) -> [Series; 2] {
    [3000, 700].map(|n| Series::new(n, 48, 6).uneven(n_targets))
}

/// Without a metric, and with every one of `metrics`.
fn every_metric(params: &Params, metrics: &[Metric]) -> Vec<Params> {
    let with = |eval_metric| Params {
        eval_metric,
        ..params.clone()
    };
    let all = std::iter::once(None).chain(metrics.iter().copied().map(Some));
    all.map(with).collect()
}

const OF_NUMBERS: [Metric; 6] = [
    Metric::Mae,
    Metric::Mse,
    Metric::Rmse,
    Metric::Mape,
    Metric::Smape,
    Metric::Wape,
];
const OF_QUANTILES: [Metric; 2] = [Metric::Pinball, Metric::Crps];
const OF_CLASSES: [Metric; 3] = [Metric::LogLoss, Metric::Brier, Metric::ErrorRate];

/// For targets that are numbers, each with the metrics that fit it.
fn judged_cases() -> Vec<(&'static str, Params, Vec<Metric>)> {
    let numbers = OF_NUMBERS.to_vec();
    let mape = Objective::Mape;
    vec![
        ("plain", with(|_| ()), numbers.clone()),
        ("l1", with(|p| p.objective = Objective::L1), numbers.clone()),
        (
            "huber",
            with(|p| p.objective = Objective::Huber(0.5)),
            numbers.clone(),
        ),
        ("mape", with(|p| p.objective = mape), numbers.clone()),
        ("balanced step", step(|p| p.balance = 2), numbers.clone()),
        (
            "balanced causal chain",
            causal(|p| (p.balance, p.chain) = (2, true)),
            numbers.clone(),
        ),
        (
            "dropout",
            with(|p| (p.drop_rate, p.max_drop) = (0.3, 4)),
            numbers,
        ),
        (
            "quantiles",
            with(|p| (p.objective, p.balance) = (quantiles(), 2)),
            OF_QUANTILES.to_vec(),
        ),
    ]
}

#[test]
fn the_gpu_judges_as_the_cpu_does() {
    let [series, eval] = uneven_pair(2);
    for (name, params, metrics) in judged_cases() {
        for params in every_metric(&params, &metrics) {
            judged_as_on_the_cpu(name, &series, &eval, &params, None);
        }
    }
}

#[test]
fn the_gpu_judges_bids_as_the_cpu_does() {
    let [series, eval] = uneven_pair(2).map(Series::prices);
    for (name, params) in of_bids() {
        judged_as_on_the_cpu(name, &series, &eval, &params, None);
    }
}

#[test]
fn the_gpu_judges_classes_and_thresholds_as_the_cpu_does() {
    let [series, eval] = uneven_pair(2).map(Series::classes);
    for (name, params) in of_classes() {
        for params in every_metric(&params, &OF_CLASSES) {
            judged_as_on_the_cpu(name, &series, &eval, &params, None);
        }
        let units = EvalUnits {
            events: vec![vec![false, true, true], vec![false, false, true]],
            ..EvalUnits::default()
        };
        for params in every_metric(&params, &OF_CLASSES[..2]).split_off(1) {
            judged_as_on_the_cpu(name, &series, &eval, &params, Some(units.clone()));
        }
    }
}

#[test]
fn the_gpu_judges_in_the_units_of_the_user_as_the_cpu_does() {
    let [series, eval] = uneven_pair(2);
    let windows = eval.x.n_samples * eval.n_targets;
    for order in [1, -1] {
        let units = EvalUnits {
            y: eval.y.iter().map(|y| 3.0 * y + 1.0).collect(),
            weight: eval.weight.clone(),
            center: (0..windows).map(|i| (i % 7) as f64).collect(),
            scale: (0..windows).map(|i| 1.0 + (i % 3) as f64).collect(),
            order,
            events: vec![],
        };
        let numbers = (with(|p| p.balance = 2), OF_NUMBERS.to_vec());
        let spread = (with(|p| p.objective = quantiles()), OF_QUANTILES.to_vec());
        for (params, metrics) in [numbers, spread] {
            for params in every_metric(&params, &metrics).split_off(1) {
                judged_as_on_the_cpu("units", &series, &eval, &params, Some(units.clone()));
            }
        }
    }
}

#[test]
fn outputs_that_stop_on_their_own_are_judged_on_the_gpu_as_on_the_cpu() {
    let [series, eval] = uneven_pair(2);
    let stop = |p: &mut Params| {
        (p.early_stopping_rounds, p.early_stopping_per_output) = (3, true);
        (p.n_estimators, p.learning_rate, p.tol) = (40, 0.5, 1e-4);
    };
    for (name, mut params, metrics) in judged_cases() {
        if params.chain || params.drop_rate > 0.0 {
            continue;
        }
        stop(&mut params);
        for params in every_metric(&params, &metrics) {
            judged_as_on_the_cpu(name, &series, &eval, &params, None);
        }
    }
    let [series, eval] = uneven_pair(2).map(Series::classes);
    let (_, mut params) = of_classes().swap_remove(0);
    stop(&mut params);
    for params in every_metric(&params, &OF_CLASSES) {
        judged_as_on_the_cpu("classes", &series, &eval, &params, None);
    }
}

#[test]
fn evaluation_inputs_stay_on_the_gpu_for_the_next_fit() {
    let [series, eval] = uneven_pair(2);
    let (train, held_out) = (series.data(), eval.data());
    let gpu = Some(Tuning::default());
    for params in [with(|_| ()), step(|p| p.neighbors = (1, 1))] {
        let prepared = Prepared::new(&params, &train, Some(&held_out)).unwrap();
        let mut losses = [vec![], vec![]];
        for losses in &mut losses {
            let mut on_round = |p: Progress| {
                losses.push(p.eval_loss);
                true
            };
            let eval = Some(&held_out);
            fit_prepared_with(&params, &prepared, &train, eval, &mut on_round, gpu).unwrap();
        }
        assert_eq!(losses[0], losses[1]);
        // With `neighbors` the CPU judges.
        assert_eq!(prepared.gpu.holds_eval_inputs(), params.neighbors == (0, 0));
    }
}

#[test]
fn separate_fits_share_the_loaded_code() {
    let series = Series::new(1000, 24, 6);
    let after_a_fit = || {
        series
            .train(&with(|_| ()), Some(Tuning::default()))
            .unwrap();
        code::kernels(&CudaContext::new(0).unwrap(), 1).unwrap()
    };
    let (first, second) = (after_a_fit(), after_a_fit());
    assert!(Arc::ptr_eq(&first.0, &second.0) && Arc::ptr_eq(&first.1, &second.1));
}

#[test]
fn a_gpu_rounds_gradients() {
    // Otherwise the CPU did it all, and the other tests say nothing.
    let series = Series::new(1000, 24, 6);
    let gain = |gpu| series.train(&with(|_| ()), gpu).unwrap().0.importance()[0].gain;
    assert!(gain(None) != gain(Some(Tuning::default())));
}

#[test]
fn targets_of_any_size_do_the_same_as_on_the_cpu() {
    for size in [1e15, 1e-15] {
        for objective in [Objective::L2, Objective::L1] {
            let mut series = Series::new(1000, 24, 6);
            series.y.iter_mut().for_each(|y| *y *= size);
            let params = with(|p| p.objective = objective.clone());
            let [cpu, gpu] = [None, Some(Tuning::default())]
                .map(|device| series.train(&params, device).unwrap().1);
            assert!((gpu / cpu - 1.0).abs() < 1e-2, "{gpu} and {cpu}");
        }
    }
}

#[test]
fn a_block_of_equal_largest_gradients_does_not_overflow() {
    // All windows of a half share a bin and a gradient.
    let n = 6 * 8192;
    let half = |i: usize| if i < n / 2 { -1.0 } else { 1.0 };
    let series = Series {
        x: Windows::new((0..n).map(half).collect(), 1, n, 1, 1).unwrap(),
        future: Windows::new(vec![0.0; n], 1, n, 1, 1).unwrap(),
        y: (0..n).map(half).collect(),
        weight: None,
        horizon: 1,
        n_targets: 1,
    };
    for strategy in [Strategy::Trajectory, Strategy::Step] {
        let params = with(|p| {
            (p.strategy, p.n_estimators, p.learning_rate, p.lambda_l2) = (strategy, 1, 1.0, 0.0);
        });
        let (model, loss) = series.train(&params, Some(Tuning::default())).unwrap();
        // Two leaves without any gradient, where there was one of -1 or 1 everywhere.
        assert_eq!(model.trees[0].nodes[0].gain, n as f64);
        assert_eq!(loss, 0.0);
    }
}

#[test]
fn gradients_that_are_not_finite_are_refused() {
    let mut series = Series::new(100, 24, 6);
    series.weight = Some(vec![f32::MAX; series.y.len()]);
    let refused = series.train(&with(|_| ()), Some(Tuning::default()));
    let Err(Failure::Gpu(why)) = refused else {
        panic!("trained with infinite gradients");
    };
    assert!(why.contains("finite"), "{why}");
}

/// The first tree in which two models split differently, with the gains of both there. The GPU
/// rounds gradients, so of two splits that are about as good it may take the other one, and all
/// that follows is different.
fn parting(a: &Model, b: &Model) -> Option<(usize, [f64; 2])> {
    let what = |n: &Node| (n.col, n.threshold, n.missing_left);
    let trees = a.trees.iter().zip(&b.trees).enumerate();
    trees
        .flat_map(|(t, (a, b))| a.nodes.iter().zip(&b.nodes).map(move |pair| (t, pair)))
        .find(|(_, (a, b))| what(a) != what(b))
        .map(|(t, (a, b))| (t, [a.gain, b.gain]))
}

/// The same model every time, also with little memory, where quantiles are found in several batches.
fn repeat(series: &Series, cases: &[Case]) {
    repeat_with(series, cases, Tuning::default());
}

fn repeat_with(series: &Series, cases: &[Case], tuning: Tuning) {
    let small = Tuning {
        shared: 4 << 10,
        searchers: 64,
        tallies: 20 << 10,
        ..tuning
    };
    for (name, params) in cases {
        let run = |tuning| series.train(params, Some(tuning)).unwrap().0.to_json();
        let model = run(tuning);
        assert!(model == run(tuning), "{name}");
        assert!(model == run(small), "{name} with little memory");
    }
}

#[test]
fn every_training_gives_the_same_model() {
    repeat(&Series::new(1000, 24, 6).uneven(2), &cases());
}

#[test]
fn every_training_gives_the_same_chain() {
    repeat(&Series::new(1000, 24, 6).uneven(3), &chains());
}

#[test]
fn every_training_gives_the_same_classes() {
    repeat(&Series::new(1000, 24, 6).classes(), &of_classes());
}

#[test]
fn two_trainings_at_once_do_not_mix() {
    let all = [3000, 4000].map(|n| Series::new(n, 48, 6));
    let params = with(|_| ());
    let run = |s: &Series| {
        let model = s.train(&params, Some(Tuning::default())).unwrap().0;
        model.to_json()
    };
    let alone: Vec<String> = all.iter().map(run).collect();
    let together: Vec<String> = std::thread::scope(|scope| {
        let threads = all.each_ref().map(|s| scope.spawn(move || run(s)));
        threads.map(|t| t.join().unwrap()).into()
    });
    assert!(alone == together);
}

/// Several parts on one GPU, and one part on each of two GPUs where there are two.
fn splits() -> Vec<Tuning> {
    let mut splits = vec![Tuning {
        parts: 3,
        ..Tuning::default()
    }];
    if CudaContext::device_count().unwrap() >= 2 {
        splits.push(Tuning {
            gpus: Gpus::These(3),
            ..Tuning::default()
        });
    } else {
        println!("skipped two GPUs: there is only one");
    }
    splits
}

#[test]
fn several_parts_do_the_same_as_the_cpu() {
    for tuning in splits() {
        println!("{tuning:?}");
        compare_all_with(&Series::new(3000, 48, 6), &cases(), tuning);
        compare_all_with(&Series::new(3000, 48, 6).uneven(2), &cases(), tuning);
    }
}

#[test]
fn several_parts_do_the_same_as_the_cpu_with_chains() {
    for tuning in splits() {
        println!("{tuning:?}");
        compare_all_with(&Series::new(3000, 48, 6).uneven(3), &chains(), tuning);
    }
}

#[test]
fn several_parts_do_the_same_as_the_cpu_with_classes() {
    for tuning in splits() {
        println!("{tuning:?}");
        let series = Series::new(3000, 48, 6);
        compare_all_with(&series.classes(), &of_classes(), tuning);
        let series = Series::new(3000, 48, 6).uneven(2);
        compare_all_with(&series.classes(), &of_classes(), tuning);
    }
}

/// Checks that the first tree of one round has the same splits and gains on `tuning` as on one part.
fn same_first_tree(name: &str, series: &Series, params: &Params, tuning: Tuning) {
    let params = Params {
        n_estimators: 1,
        ..params.clone()
    };
    let first = |tuning| {
        let (model, _) = series.train(&params, Some(tuning)).unwrap();
        let what = |n: &Node| (n.col, n.threshold, n.missing_left, n.gain);
        model.trees[0].nodes.iter().map(what).collect::<Vec<_>>()
    };
    assert_eq!(
        first(tuning),
        first(Tuning::default()),
        "{name}, {tuning:?}"
    );
}

#[test]
fn several_parts_find_the_same_first_tree() {
    let all = [Series::new(3000, 48, 6), Series::new(3000, 48, 6).uneven(2)];
    for tuning in splits() {
        for series in &all {
            for (name, params) in cases().iter().filter(|c| c.1.random_strength == 0.0) {
                same_first_tree(name, series, params, tuning);
            }
        }
    }
}

#[test]
fn several_parts_give_the_same_model_every_time() {
    for tuning in splits() {
        println!("{tuning:?}");
        repeat_with(&Series::new(1000, 24, 6).uneven(2), &cases(), tuning);
        repeat_with(&Series::new(1000, 24, 6).uneven(3), &chains(), tuning);
        repeat_with(&Series::new(1000, 24, 6).classes(), &of_classes(), tuning);
    }
}

#[test]
fn more_parts_than_windows_or_rows_work() {
    let check = |series: &Series, params: &Params, tuning| {
        let (model, loss) = series.train(params, Some(tuning)).unwrap();
        let (one, _) = series.train(params, Some(Tuning::default())).unwrap();
        assert_eq!(model.n_trees(), one.n_trees(), "{params:?}");
        assert!(loss.is_finite(), "{loss}: {params:?}");
        let forecasts = model.predict(&series.x, Some(&series.future)).unwrap();
        assert!(forecasts.iter().all(|f| f.is_finite()), "{params:?}");
        same_first_tree("few", series, params, tuning);
    };
    let many = Tuning {
        parts: 8,
        ..Tuning::default()
    };
    // Twice as many parts as windows.
    let few = Series::new(4, 24, 6);
    // One block of six windows, so that of three parts at least one has no rows.
    let sampled = Series::new(1000, 24, 6);
    for params in [
        with(|_| ()),
        with(|p| p.objective = Objective::L1),
        with(|p| p.objective = quantiles()),
        step(|_| ()),
        causal(|_| ()),
    ] {
        let tiny = Params {
            min_samples_leaf: 1,
            ..params.clone()
        };
        for tuning in splits().into_iter().chain([many]) {
            check(&few, &tiny, tuning);
        }
        let rare = Params {
            subsample: 0.001,
            ..params
        };
        for tuning in splits() {
            check(&sampled, &rare, tuning);
        }
    }
}

#[test]
fn fits_from_one_prepared_equal_separate_fits_on_several_parts() {
    let series = Series::new(2000, 48, 12);
    for tuning in splits() {
        let gpu = Some(tuning);
        for params in [with(|_| {}), step(|_| {}), step(|p| p.neighbors = (1, 1))] {
            let prepared = Prepared::new(&params, &series.data(), None).unwrap();
            // Another width of the sketch needs other kernels, and the first again needs none that are new.
            let other = Params {
                max_leaves: 8,
                sketch_dim: 2,
                ..params.clone()
            };
            for p in [&params, &other, &params] {
                let data = series.data();
                let shared =
                    fit_prepared_with(p, &prepared, &data, None, &mut |_| true, gpu).unwrap();
                let (own, _) = series.train(p, gpu).unwrap();
                assert_eq!(shared.to_json(), own.to_json(), "{tuning:?}, {p:?}");
            }
            assert_eq!(prepared.gpu.holds_inputs(), params.neighbors == (0, 0));
        }
    }
}

#[test]
fn a_gpu_that_does_not_exist_is_refused() {
    let series = Series::new(100, 24, 6);
    let count = CudaContext::device_count().unwrap();
    // GPU 63 alone, and together with the first one, which is there.
    for gpus in [Gpus::These(1 << 63), Gpus::These(1 << 63 | 1)] {
        let tuning = Tuning {
            gpus,
            ..Tuning::default()
        };
        let Err(Failure::Gpu(why)) = series.train(&with(|_| ()), Some(tuning)) else {
            panic!("trained on {gpus:?}");
        };
        let there = format!("found {count} NVIDIA GPU");
        assert!(why.contains(&there), "{why}");
        assert!(why.contains("there is no cuda:63"), "{why}");
    }
}

/// Milliseconds per round, without the first ones, which also copy the data and reserve memory. The
/// clock runs in the others if `timed`.
fn time_of_rounds(series: &Series, params: &Params, gpu: Option<Tuning>, timed: bool) -> Rounds {
    const FIRST: usize = 2;
    let (mut done, mut start, mut end) = (0, Instant::now(), Instant::now());
    let mut on_round = |_: Progress| {
        end = Instant::now();
        done += 1;
        if done == FIRST {
            if timed {
                Clock::start();
            }
            start = Instant::now();
        }
        true
    };
    fit_with(params, &series.data(), None, &mut on_round, gpu).unwrap();
    let rounds = (done - FIRST) as f64;
    Rounds {
        total: end.duration_since(start).as_secs_f64() * 1e3 / rounds,
        rounds,
        clock: Clock::stop(),
    }
}

struct Rounds {
    total: f64,
    rounds: f64,
    clock: Option<Clock>,
}

impl Rounds {
    /// Prints where the time goes, and returns how long the GPU was busy.
    fn print(&self) {
        let clock = self.clock.as_ref().unwrap();
        let sum = |times: &mut dyn Iterator<Item = f64>| {
            let (n, all) = times.fold((0, 0.0), |(n, all), t| (n + 1, all + t));
            (n as f64 / self.rounds, all / self.rounds)
        };
        let line = |name: &str, n: f64, ms: f64| {
            let share = 100.0 * ms / self.total;
            println!("    {name:26}{n:8.1}{ms:10.2}{share:8.0}%");
        };
        println!("    {:26}{:>8}{:>10}{:>9}", "", "times", "ms", "of round");
        let gpu = clock.gpu().unwrap();
        let mut names: Vec<&str> = gpu.iter().map(|g| g.0).collect();
        names.sort();
        names.dedup();
        let of = |name| sum(&mut gpu.iter().filter(|g| g.0 == name).map(|g| g.1));
        let mut parts: Vec<_> = names.into_iter().map(|name| (name, of(name))).collect();
        parts.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        println!("  GPU");
        for (name, (n, ms)) in parts {
            line(name, n, ms);
        }
        let busy = sum(&mut gpu.iter().map(|g| g.1)).1;
        line("nothing to do", 0.0, self.total - busy);
        println!("  CPU, at the same time");
        let mut known = 0.0;
        for (part, name) in [
            (Cpu::Reserve, "reserving memory"),
            (Cpu::Send, "copying to the GPU"),
            (Cpu::Start, "starting work on the GPU"),
            (Cpu::Wait, "waiting for results"),
        ] {
            let (n, ms) = sum(&mut clock.cpu.iter().filter(|c| c.0 == part).map(|c| c.1));
            line(name, n, ms);
            known += ms;
        }
        line("everything else", 0.0, self.total - known);
    }
}

/// Run it alone, with `--release` and `--nocapture`.
#[test]
#[ignore = "measures time, so it needs an idle machine"]
fn time_of_whole_rounds() {
    let gpu = Some(Tuning::default());
    let of = |strategy, grow_policy, rounds: usize| Params {
        strategy,
        grow_policy,
        n_estimators: rounds + 2,
        target_features: vec![0],
        ..Params::default()
    };
    let (leaf, level) = (GrowPolicy::Leafwise, GrowPolicy::Symmetric);
    let quantiles = Params {
        objective: quantiles(),
        ..of(Strategy::Trajectory, leaf, 10)
    };
    let cases = [
        ("trajectory", of(Strategy::Trajectory, leaf, 20)),
        ("symmetric trees", of(Strategy::Trajectory, level, 20)),
        ("causal", of(Strategy::Causal, leaf, 2)),
        ("step", of(Strategy::Step, leaf, 5)),
        ("quantiles", quantiles),
    ];
    let largest: usize = std::env::var("WINDOWS").map_or(100_000, |n| n.parse().unwrap());
    let threads = rayon::current_num_threads();
    println!("ms per round, 576 inputs, 24 steps, {threads} threads of the CPU\n");
    let series = Series::new(largest, 276, 24);
    for (name, params) in &cases {
        let plain = time_of_rounds(&series, params, gpu, false).total;
        let timed = time_of_rounds(&series, params, gpu, true);
        println!(
            "{name}, {largest} windows: {plain:.1}, or {:.1} with the clock",
            timed.total
        );
        timed.print();
        let with = |tuning| time_of_rounds(&series, params, Some(tuning), false).total;
        print!("  by threads that search a column:");
        for searchers in [16, 32, 64, 256] {
            let tuning = Tuning {
                searchers,
                ..Tuning::default()
            };
            print!("  {searchers}: {:.1}", with(tuning));
        }
        print!("\n  by KB that a block of histograms shares:");
        for kilobytes in [4, 8, 16, 32] {
            let tuning = Tuning {
                shared: kilobytes << 10,
                ..Tuning::default()
            };
            print!("  {kilobytes}: {:.1}", with(tuning));
        }
        println!("\n");
    }
    println!("{:>10}{:>8}{:>8}   trajectory", "windows", "cpu", "gpu");
    for n in [1000, 4000, 16_000].into_iter().filter(|&n| n < largest) {
        let series = Series::new(n, 276, 24);
        let [cpu, gpu] =
            [None, gpu].map(|on| time_of_rounds(&series, &cases[0].1, on, false).total);
        println!("{n:10}{cpu:8.1}{gpu:8.1}");
    }
}
