//! These need an NVIDIA GPU.

use super::clock::{Clock, Cpu};
use super::*;
use crate::booster::{fit_with, Progress};
use crate::data::Windows;
use crate::grower::{Column, Layout, Node, Scanned, Table, GROUP};
use crate::rng::Rng;
use crate::{Failure, FitData, GrowPolicy, Model, Objective, Params, Strategy};
use cudarc::driver::{sys, CudaContext};
use rayon::prelude::*;
use std::time::Instant;

const PAST: usize = 3;
const LENGTH: usize = 168;
const KNOWN: usize = 3;
const HORIZON: usize = 24;

/// `n` windows of an hourly series, whose bins are 0 to `n_bins - 1` and change slowly over time.
fn table(n: usize, n_bins: usize, stride: usize, rows_per_window: usize) -> Table {
    let windows = |features: usize, length: usize, stride: usize| {
        let values = vec![0.0; ((n - 1) * stride + length) * features];
        Windows::new(values, features, n, length, stride).unwrap()
    };
    // The known series may be laid out differently from the past ones.
    let (x, future) = (windows(PAST, LENGTH, stride), windows(KNOWN, HORIZON, 1));
    let series = |channel: usize, len: usize| {
        let mut rng = Rng::new(channel as u64);
        let bin = |t: usize| {
            let day = (t as f64 * std::f64::consts::TAU / 24.0 + channel as f64).sin();
            let at = 0.5 + 0.3 * day + 0.1 * rng.normal();
            (at.clamp(0.0, 1.0) * (n_bins - 1) as f64) as u8
        };
        Some(((0..len).map(bin).collect(), vec![]))
    };
    let layout = Layout {
        x: &x,
        future: Some(&future),
        horizon: HORIZON,
        rows_per_window,
        seasons: &[],
        neighbors: (0, 0),
        outputs: 1,
    };
    let past = (0..PAST).map(|c| series(c, x.n_rows())).collect();
    let known = (PAST..PAST + KNOWN).map(|c| series(c, future.n_rows()));
    Table::new(layout, past, known.collect())
}

/// Every past and future input: what `trajectory` can split on.
fn columns() -> Vec<Column> {
    let past = (0..PAST as u32)
        .flat_map(|channel| (0..LENGTH as u32).map(move |lag| Column::Past { channel, lag }));
    let known = (0..KNOWN as u32)
        .flat_map(|feature| (0..HORIZON as u32).map(move |step| Column::Future { feature, step }));
    past.chain(known).collect()
}

/// The histograms of all `columns` one after the other, by the code of the CPU.
fn on_cpu<const W: usize>(
    table: &Table,
    columns: &[Column],
    n_bins: usize,
    rows: &[u32],
    cells: &[Cell<W>],
) -> Vec<Cell<W>> {
    let mut hist = vec![Cell::ZERO; columns.len() * n_bins];
    let mut scanned: Vec<_> = (hist.chunks_mut(n_bins).zip(columns).enumerate())
        .map(|(col, (own, &column))| Scanned {
            col,
            slot: table.slot(column),
            own,
            sibling: None,
        })
        .collect();
    let past = columns
        .iter()
        .take_while(|c| matches!(c, Column::Past { .. }));
    let (past, known) = scanned.split_at_mut(past.count());
    past.chunks_mut(GROUP)
        .chain(known.chunks_mut(GROUP))
        .collect::<Vec<_>>()
        .into_par_iter()
        .for_each(|group| match <&mut [_; GROUP]>::try_from(&mut *group) {
            Ok(group) => table.fill(group, rows, cells),
            Err(_) => group
                .iter_mut()
                .for_each(|c| table.fill(std::array::from_mut(c), rows, cells)),
        });
    hist
}

fn on_gpu<const W: usize>(
    gpu: &mut Gpu,
    table: &Table,
    columns: &[Column],
    n_bins: usize,
    rows: &[u32],
    values: Values<W>,
) -> Vec<Cell<W>> {
    gpu.start(table, columns, rows, values);
    let mut hist = vec![Cell::ZERO; columns.len() * n_bins];
    let Some(filled) = gpu.finish() else {
        panic!("{}", gpu.error().unwrap());
    };
    hist.par_chunks_mut(n_bins)
        .enumerate()
        .for_each(|(c, cells)| filled.read(c, cells));
    hist
}

/// The numbers of a cell in one list.
fn numbers<const W: usize>(cell: &Cell<W>) -> Vec<f64> {
    cell.g.into_iter().chain([cell.h, cell.n]).collect()
}

/// Gradients and weights for every row, and the cells of `rows`.
struct Gradients<const W: usize> {
    grad: Vec<[f32; W]>,
    hess: Vec<f32>,
    cells: Vec<Cell<W>>,
}

impl<const W: usize> Gradients<W> {
    fn new(table: &Table, rows: &[u32], mut value: impl FnMut() -> f64) -> Self {
        let n = table.n_rows();
        let grad: Vec<[f32; W]> = (0..n)
            .map(|_| std::array::from_fn(|_| value() as f32))
            .collect();
        let hess: Vec<f32> = (0..n).map(|_| value().abs() as f32).collect();
        let cell = |&r: &u32| Cell {
            g: grad[r as usize].map(f64::from),
            h: f64::from(hess[r as usize]),
            n: 1.0,
        };
        let cells = rows.iter().map(cell).collect();
        Self { grad, hess, cells }
    }

    fn of_tree(&self) -> Values<'_, W> {
        Values::OfTree {
            grad: &self.grad,
            hess: &self.hess,
        }
    }
}

/// `n` of the windows of `table` in ascending order, each by one of its rows.
fn some_windows(table: &Table, n: usize) -> Vec<u32> {
    let steps = table.rows_per_window();
    let mut windows = Rng::new(7).choose(table.n_rows() / steps, n);
    windows.sort_unstable();
    let row = |(i, w): (usize, usize)| (w * steps + i % steps) as u32;
    windows.into_iter().enumerate().map(row).collect()
}

fn gpu(table: &Table, width: usize, n_bins: usize) -> Gpu {
    Gpu::new(table, width, n_bins, Tuning::default()).unwrap()
}

fn compare_whole_numbers<const W: usize>() {
    // 255 is what 254 bins and the one for missing values add up to.
    for (n_bins, stride, steps) in [(3, 1, 1), (255, 1, 1), (3, 2, 3), (255, 24, 1)] {
        let table = table(100_100, n_bins, stride, steps);
        // An odd number, so that the last block has fewer.
        let columns = &columns()[LENGTH * PAST - 20..][..41];
        let mut gpu = gpu(&table, W, n_bins);
        for n in [1, 8192, 8193, 100_000] {
            let rows = some_windows(&table, n);
            let mut rng = Rng::new(n as u64);
            let whole = || (rng.normal() * 1000.0).round();
            let values = Gradients::<W>::new(&table, &rows, whole);
            let want = on_cpu(&table, columns, n_bins, &rows, &values.cells);
            let compare = |got: Vec<Cell<W>>| {
                for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                    let at = (columns[i / n_bins], i % n_bins);
                    assert_eq!(numbers(got), numbers(want), "{at:?} with {n} windows");
                }
            };
            let of_leaf = Values::OfLeaf(&values.cells);
            compare(on_gpu(&mut gpu, &table, columns, n_bins, &rows, of_leaf));
            if steps == 1 {
                gpu.begin_tree();
                let of_tree = values.of_tree();
                compare(on_gpu(&mut gpu, &table, columns, n_bins, &rows, of_tree));
            }
        }
    }
}

#[test]
fn histograms_are_those_of_the_cpu() {
    compare_whole_numbers::<1>();
    compare_whole_numbers::<4>();
    compare_whole_numbers::<16>();
}

#[test]
fn huge_and_tiny_gradients_keep_their_precision() {
    let (n, n_bins) = (50_000, 66);
    let table = table(n, n_bins, 1, 1);
    let columns = columns();
    let rows = some_windows(&table, n);
    let mut gpu = gpu(&table, 2, n_bins);
    for size in [1e30, 1e-30] {
        let mut rng = Rng::new(3);
        let values = Gradients::<2>::new(&table, &rows, || rng.normal() * size);
        let want = on_cpu(&table, &columns, n_bins, &rows, &values.cells);
        gpu.begin_tree();
        let got = on_gpu(&mut gpu, &table, &columns, n_bins, &rows, values.of_tree());
        for v in 0..4 {
            let sizes = want.iter().map(|c| numbers(c)[v].abs());
            let largest = sizes.fold(0.0, f64::max);
            assert!(largest > 0.0);
            for (got, want) in got.iter().zip(&want) {
                let error = (numbers(got)[v] - numbers(want)[v]).abs();
                assert!(error <= 1e-5 * largest, "{error} of {largest}");
            }
        }
    }
}

#[test]
fn a_block_of_equal_largest_gradients_does_not_overflow() {
    // All windows are missing the input, so they share a bin.
    let (n, n_bins) = (3 * 8192, 3);
    let x = Windows::new(vec![f32::NAN; n], 1, n, 1, 1).unwrap();
    let layout = Layout {
        x: &x,
        future: None,
        horizon: 1,
        rows_per_window: 1,
        seasons: &[],
        neighbors: (0, 0),
        outputs: 1,
    };
    let table = Table::new(layout, vec![Some((vec![0; n], vec![]))], vec![]);
    let columns = [Column::Past { channel: 0, lag: 0 }];
    let rows = some_windows(&table, n);
    let mut gpu = gpu(&table, 1, n_bins);
    for g in [1.0, -1.0] {
        let values = Gradients::<1>::new(&table, &rows, || g);
        gpu.begin_tree();
        let got = on_gpu(&mut gpu, &table, &columns, n_bins, &rows, values.of_tree());
        let n = n as f64;
        assert_eq!(numbers(&got[0]), [g * n, n, n]);
        assert_eq!(numbers(&got[1]), [0.0; 3]);
    }
}

#[test]
fn zero_weights_give_zero() {
    let (n, n_bins) = (10_000, 66);
    let table = table(n, n_bins, 1, 1);
    let columns = [Column::Past { channel: 0, lag: 5 }];
    let rows = some_windows(&table, n);
    let mut gpu = gpu(&table, 4, n_bins);
    let values = Gradients::<4>::new(&table, &rows, || 0.0);
    let got = on_gpu(&mut gpu, &table, &columns, n_bins, &rows, values.of_tree());
    assert!(got.iter().all(|c| c.g == [0.0; 4] && c.h == 0.0));
    assert_eq!(got.iter().map(|c| c.n).sum::<f64>(), n as f64);
}

#[test]
fn gradients_that_are_not_finite_are_refused() {
    let table = table(100, 66, 1, 1);
    let columns = [Column::Past { channel: 0, lag: 0 }];
    let rows = some_windows(&table, 100);
    for bad in [f64::NAN, f64::INFINITY] {
        let mut gpu = gpu(&table, 1, 66);
        let mut values = Gradients::<1>::new(&table, &rows, || 1.0);
        values.cells[50].g[0] = bad;
        gpu.start(&table, &columns, &rows, Values::OfLeaf(&values.cells));
        assert!(gpu.finish().is_none());
        assert!(gpu.error().unwrap().contains("finite"));
    }
}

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

    /// The same with every step split into two targets, some of them missing, and with weights, of
    /// which some are zero.
    fn uneven(mut self) -> Self {
        let mut rng = Rng::new(8);
        self.horizon /= 2;
        self.n_targets = 2;
        let known = self.future.values.clone();
        let (n, stride) = (self.x.n_samples, 1);
        let known = known[..(n - 1) * stride + self.horizon].to_vec();
        self.future = Windows::new(known, 1, n, self.horizon, stride).unwrap();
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

/// Gives the GPU all leaves but tiny ones.
const EAGER: Tuning = Tuning {
    shared: 16 << 10,
    least: 1000,
};

/// One set of parameters for each way that leaves reach the GPU.
fn setups() -> Vec<(&'static str, Params)> {
    let of = |strategy| Params {
        strategy,
        n_estimators: 30,
        learning_rate: 0.1,
        target_features: vec![0],
        ..Params::default()
    };
    let step = Params {
        seasonal_lags: vec![24],
        ..of(Strategy::Step)
    };
    vec![
        ("trajectory", of(Strategy::Trajectory)),
        (
            "trajectory, l1",
            Params {
                objective: Objective::L1,
                ..of(Strategy::Trajectory)
            },
        ),
        (
            "symmetric",
            Params {
                grow_policy: GrowPolicy::Symmetric,
                ..of(Strategy::Trajectory)
            },
        ),
        (
            "bagging",
            Params {
                subsample: 0.7,
                bagging_temperature: 1.0,
                colsample: 0.5,
                colsample_gain: 0.2,
                ..of(Strategy::Trajectory)
            },
        ),
        ("causal", of(Strategy::Causal)),
        ("step", step.clone()),
        (
            "neighbors",
            Params {
                neighbors: (1, 1),
                n_estimators: 10,
                ..step
            },
        ),
    ]
}

#[test]
fn the_loss_is_close_to_that_of_the_cpu() {
    let series = Series::new(4000, 48, 6);
    for (name, params) in setups() {
        let (cpu_model, cpu) = series.train(&params, None).unwrap();
        let (gpu_model, gpu) = series.train(&params, Some(EAGER)).unwrap();
        println!(
            "{name}: {cpu} on the CPU, {gpu:e} ({:+.4}%) on the GPU",
            100.0 * (gpu / cpu - 1.0),
        );
        assert_eq!(cpu_model.n_trees(), gpu_model.n_trees());
        // The rounding of the GPU shows in the gains. Without it, the GPU had nothing to do.
        let gain = |model: &Model| model.importance().iter().map(|i| i.gain).sum::<f64>();
        let (cpu_gain, gpu_gain) = (gain(&cpu_model), gain(&gpu_model));
        println!("{name}: gains of {cpu_gain} and {gpu_gain}");
        // Those of the absolute error are whole numbers, which stay as they are.
        assert!(
            cpu_gain != gpu_gain || params.objective == Objective::L1,
            "{name}"
        );
        assert!((gpu / cpu - 1.0).abs() < 1e-3, "{name}: {gpu} and {cpu}");
    }
}

/// Parameters with which the GPU does whole rounds.
fn whole() -> Vec<(&'static str, Params)> {
    let base = Params {
        n_estimators: 15,
        learning_rate: 0.2,
        target_features: vec![0],
        ..Params::default()
    };
    let with = |change: fn(&mut Params)| {
        let mut params = base.clone();
        change(&mut params);
        params
    };
    vec![
        ("plain", base.clone()),
        ("causal", with(|p| p.strategy = Strategy::Causal)),
        (
            "causal, huber",
            with(|p| (p.strategy, p.objective) = (Strategy::Causal, Objective::Huber(0.5))),
        ),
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
    ]
}

#[test]
fn whole_rounds_do_the_same_as_the_cpu() {
    let even = Series::new(3000, 48, 6);
    // More than one block of rows, whose last one is not full.
    let long = Series::new(9000, 24, 6);
    let uneven = Series::new(3000, 48, 6).uneven();
    let mut parted = 0;
    for (kind, series) in [("even", even), ("long", long), ("uneven", uneven)] {
        for (name, params) in whole() {
            let (cpu_model, cpu) = series.train(&params, None).unwrap();
            let (gpu_model, gpu) = series.train(&params, Some(Tuning::default())).unwrap();
            assert!(gpu_model.fits_gpu(), "{name}");
            let predict = |m: &Model| m.predict(&series.x, Some(&series.future)).unwrap();
            let (a, b) = (predict(&cpu_model), predict(&gpu_model));
            let apart = a.iter().zip(&b).map(|(a, b)| f64::from((a - b).abs()));
            let apart = apart.sum::<f64>() / a.len() as f64;
            let loss = (gpu / cpu - 1.0).abs();
            println!("{kind}, {name}: loss {loss:.1e} apart, forecasts {apart:.1e}");
            assert_eq!(cpu_model.n_trees(), gpu_model.n_trees());
            assert!(loss < 1e-2, "{kind}, {name}: {gpu} and {cpu}");
            match parting(&cpu_model, &gpu_model) {
                None => assert!(apart < 1e-6, "{kind}, {name}: {apart} apart"),
                Some((tree, [a, b])) => {
                    println!("  they part in tree {tree}, at gains of {a} and {b}");
                    assert!((a / b - 1.0).abs() < 1e-4, "{kind}, {name}: {a} and {b}");
                    parted += 1;
                }
            }
        }
    }
    assert!(parted < 5, "{parted} models part from those of the CPU");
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

#[test]
fn whole_rounds_are_the_same_every_time() {
    let series = Series::new(9000, 24, 6).uneven();
    for (name, params) in whole() {
        let tuning = Some(Tuning::default());
        let run = || series.train(&params, tuning).unwrap().0.to_json();
        assert!(run() == run(), "{name}");
    }
}

#[test]
fn two_runs_give_the_same_model() {
    let series = Series::new(4000, 48, 6);
    for (name, params) in setups() {
        let run = || series.train(&params, Some(EAGER)).unwrap().0.to_json();
        assert!(run() == run(), "{name}");
    }
}

#[test]
fn two_trainings_at_once_do_not_mix() {
    let all: Vec<Series> = [3000, 4000]
        .map(|n| Series::new(n, 48, 6))
        .into_iter()
        .collect();
    let params = &setups()[0].1;
    let run = |s: &Series| s.train(params, Some(EAGER)).unwrap().0.to_json();
    let alone: Vec<String> = all.iter().map(run).collect();
    let together: Vec<String> = std::thread::scope(|scope| {
        let threads: Vec<_> = all.iter().map(|s| scope.spawn(move || run(s))).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(alone == together);
}

/// Milliseconds since `start`, which moves on to now.
fn lap(start: &mut Instant) -> f64 {
    let now = Instant::now();
    let took = now.duration_since(*start).as_secs_f64() * 1e3;
    *start = now;
    took
}

/// Run it alone, with `--release` and `--nocapture`.
#[test]
#[ignore = "measures time, so it needs an idle machine"]
fn time_of_each_part() {
    const REPEATS: usize = 15;
    let n_bins = 66;
    println!("best of {REPEATS} in ms, 576 columns with {n_bins} bins, sketch of 4");
    println!("tree: gradients of all windows to the GPU, once per tree. over: windows of the leaf");
    for n in [4000, 20_000, 100_000, 400_000] {
        let table = table(n, n_bins, 1, 1);
        let columns = columns();
        let rows: Vec<u32> = (0..n as u32).collect();
        let mut rng = Rng::new(0);
        let values = Gradients::<4>::new(&table, &rows, || rng.normal());
        let mut hist = vec![];
        let cpu = (0..REPEATS)
            .map(|_| {
                let mut start = Instant::now();
                hist = on_cpu(&table, &columns, n_bins, &rows, &values.cells);
                lap(&mut start)
            })
            .fold(f64::MAX, f64::min);
        println!(
            "\n{n} windows, {} threads of the CPU: {cpu:.2}",
            rayon::current_num_threads()
        );
        println!(" KB   tree |  over kernel   back   leaf  times as fast");
        for kilobytes in [8, 16, 32] {
            let tuning = Tuning {
                shared: kilobytes << 10,
                least: 0,
            };
            let mut gpu = Gpu::new(&table, 4, n_bins, tuning).unwrap();
            let mut best = [f64::MAX; 5];
            // The first one also allocates.
            for _ in 0..=REPEATS {
                gpu.begin_tree();
                let mut start = Instant::now();
                gpu.send(&table, &columns, &rows, values.of_tree()).unwrap();
                gpu.wait();
                let first = lap(&mut start);
                let (stride, by_window) =
                    gpu.send(&table, &columns, &rows, values.of_tree()).unwrap();
                gpu.wait();
                let over = lap(&mut start);
                gpu.launch(n, stride, by_window).unwrap();
                gpu.wait();
                let kernel = lap(&mut start);
                let filled = gpu.finish().unwrap();
                hist.par_chunks_mut(n_bins)
                    .enumerate()
                    .for_each(|(c, cells)| filled.read(c, cells));
                let back = lap(&mut start);
                let parts = [first - over, over, kernel, back, over + kernel + back];
                for (best, part) in best.iter_mut().zip(parts) {
                    *best = best.min(part);
                }
            }
            let [tree, over, kernel, back, leaf] = best;
            println!(
                "{kilobytes:3} {tree:6.2} |{over:6.2} {kernel:6.2} {back:6.2} {leaf:6.2}  {:.1}",
                cpu / leaf
            );
        }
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

/// Lets the driver keep memory that is free instead of returning it whenever the CPU waits for the
/// GPU, or stops that again. False if this GPU has no pool of memory.
fn keep_memory(context: &CudaContext, keep: bool) -> bool {
    if !context.has_async_alloc() {
        return false;
    }
    let mut limit: u64 = if keep { u64::MAX } else { 0 };
    let mut pool = std::ptr::null_mut();
    // SAFETY: the pool of a device always exists, and this attribute is a u64.
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, context.cu_device())
            .result()
            .unwrap();
        let attribute = sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD;
        sys::cuMemPoolSetAttribute(pool, attribute, (&raw mut limit).cast())
            .result()
            .unwrap();
    }
    true
}

/// Run it alone, with `--release` and `--nocapture`.
#[test]
#[ignore = "measures time, so it needs an idle machine"]
fn time_of_whole_rounds() {
    // The driver may forget what it was told once nothing uses the GPU.
    let context = super::gpu::connect().unwrap();
    let gpu = Some(Tuning::default());
    let of = |strategy, grow_policy, rounds: usize| Params {
        strategy,
        grow_policy,
        n_estimators: rounds + 2,
        target_features: vec![0],
        ..Params::default()
    };
    let (leaf, level) = (GrowPolicy::Leafwise, GrowPolicy::Symmetric);
    let cases = [
        ("trajectory", of(Strategy::Trajectory, leaf, 20)),
        ("symmetric trees", of(Strategy::Trajectory, level, 20)),
        ("causal", of(Strategy::Causal, leaf, 2)),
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
        if keep_memory(&context, true) {
            let kept = time_of_rounds(&series, params, gpu, false).total;
            println!("  {kept:.1} if the driver keeps free memory");
            keep_memory(&context, false);
        }
        println!();
    }
    println!("{:>10}{:>8}{:>8}   trajectory", "windows", "cpu", "gpu");
    for n in [1000, 4000, 16_000].into_iter().filter(|&n| n < largest) {
        let series = Series::new(n, 276, 24);
        let [cpu, gpu] =
            [None, gpu].map(|on| time_of_rounds(&series, &cases[0].1, on, false).total);
        println!("{n:10}{cpu:8.1}{gpu:8.1}");
    }
}
