//! These need an NVIDIA GPU.

use super::*;
use crate::binning::Binner;
use crate::data::Windows;
use crate::grower::{Column, Layout, Scanned, GROUP};
use crate::rng::Rng;
use std::time::Instant;

const PAST: usize = 3;
const LENGTH: usize = 168;
const KNOWN: usize = 3;
const HORIZON: usize = 24;

/// `n` windows of an hourly series, whose bins are 0 to `n_bins - 1` and change slowly over time.
fn table(n: usize, n_bins: usize, rows_per_window: usize) -> Table {
    let windows = |features: usize, length: usize| {
        let values = vec![0.0; (n - 1 + length) * features];
        Windows::new(values, features, n, length, 1).unwrap()
    };
    let (x, future) = (windows(PAST, LENGTH), windows(KNOWN, HORIZON));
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
        seasons: &[24],
        neighbors: (1, 1),
        outputs: 1,
    };
    let past = (0..PAST).map(|c| series(c, x.n_rows())).collect();
    let known = (PAST..PAST + KNOWN).map(|c| series(c, future.n_rows()));
    let mut table = Table::new(layout, past, known.collect());
    if rows_per_window == HORIZON {
        let mut rng = Rng::new(1);
        let forecasts: Vec<f32> = (0..n * HORIZON).map(|_| rng.normal() as f32).collect();
        table.set_forecasts(&forecasts, &[Binner::fit(forecasts.clone(), 2)]);
    }
    table
}

/// Every past and future input: what `trajectory` can split on.
fn window_columns() -> Vec<Column> {
    let past = (0..PAST as u32)
        .flat_map(|channel| (0..LENGTH as u32).map(move |lag| Column::Past { channel, lag }));
    let known = (0..KNOWN as u32)
        .flat_map(|feature| (0..HORIZON as u32).map(move |step| Column::Future { feature, step }));
    past.chain(known).collect()
}

/// One column for each of the others that `step` has.
fn step_columns() -> Vec<Column> {
    vec![
        Column::Seasonal {
            channel: 1,
            season: 24,
        },
        Column::Step,
        Column::FutureAligned { feature: 2 },
        Column::Forecast {
            output: 0,
            offset: -1,
        },
        Column::Forecast {
            output: 0,
            offset: 1,
        },
    ]
}

/// The histograms of all `slots` one after the other, by the code of the CPU.
fn on_cpu<const W: usize>(
    table: &Table,
    slots: &[Slot],
    n_bins: usize,
    rows: &[u32],
    cells: &[Cell<W>],
) -> Vec<Cell<W>> {
    let mut hist = vec![Cell::ZERO; slots.len() * n_bins];
    let mut columns: Vec<_> = (hist.chunks_mut(n_bins).zip(slots).enumerate())
        .map(|(col, (own, &slot))| Scanned {
            col,
            slot,
            own,
            sibling: None,
        })
        .collect();
    columns
        .chunk_by_mut(|a, b| a.slot.anchor == b.slot.anchor)
        .flat_map(|same| same.chunks_mut(GROUP))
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

fn read<const W: usize>(filled: &Filled, n_columns: usize, n_bins: usize) -> Vec<Cell<W>> {
    let mut hist = vec![Cell::ZERO; n_columns * n_bins];
    hist.par_chunks_mut(n_bins)
        .enumerate()
        .for_each(|(c, cells)| filled.read(c, cells));
    hist
}

/// The numbers of a cell in one list.
fn numbers<const W: usize>(cell: &Cell<W>) -> Vec<f64> {
    cell.g.into_iter().chain([cell.h, cell.n]).collect()
}

fn cells<const W: usize>(n: usize, mut value: impl FnMut() -> f64) -> Vec<Cell<W>> {
    let mut cell = || Cell {
        g: std::array::from_fn(|_| value()),
        h: value().abs(),
        n: 1.0,
    };
    (0..n).map(|_| cell()).collect()
}

/// `n` of the rows of `table` in ascending order.
fn some_rows(table: &Table, n: usize) -> Vec<u32> {
    let mut rows = Rng::new(7).choose(table.n_rows(), n);
    rows.sort_unstable();
    rows.into_iter().map(|r| r as u32).collect()
}

fn gpu(table: &Table, width: usize, n_bins: usize) -> Gpu {
    Gpu::new(table, width, n_bins).unwrap()
}

fn compare_whole_numbers<const W: usize>() {
    // 255 is what 254 bins and the one for missing values add up to.
    for n_bins in [3, 255] {
        for rows_per_window in [1, HORIZON] {
            let table = table(120_000 / rows_per_window, n_bins, rows_per_window);
            let mut columns = window_columns();
            if rows_per_window > 1 {
                // The step itself has a bin for each of its values, however few the others have.
                let fits = |c: &Column| *c != Column::Step || n_bins > HORIZON;
                columns.extend(step_columns().into_iter().filter(fits));
            }
            // An odd number, so that the last block has fewer.
            columns.drain(..columns.len() - 41);
            let slots: Vec<Slot> = columns.iter().map(|&c| table.slot(c)).collect();
            let mut gpu = gpu(&table, W, n_bins);
            for n in [1, 8192, 8193, 100_000] {
                let rows = some_rows(&table, n);
                let mut rng = Rng::new(n as u64);
                let cells = cells::<W>(n, || (rng.normal() * 1000.0).round());
                let want = on_cpu(&table, &slots, n_bins, &rows, &cells);
                for wide in [false, true] {
                    gpu.tuning.wide = wide;
                    let filled = gpu.fill(&slots, &rows, &cells).unwrap();
                    let got = read::<W>(&filled, slots.len(), n_bins);
                    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                        let at = (columns[i / n_bins], i % n_bins);
                        assert_eq!(
                            numbers(got),
                            numbers(want),
                            "{at:?} with {n} rows, wide: {wide}"
                        );
                    }
                }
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
    let table = table(n, n_bins, 1);
    let slots: Vec<Slot> = window_columns().iter().map(|&c| table.slot(c)).collect();
    let rows = some_rows(&table, n);
    let mut gpu = gpu(&table, 2, n_bins);
    for wide in [false, true] {
        gpu.tuning.wide = wide;
        for size in [1e30, 1e-30] {
            let mut rng = Rng::new(3);
            let cells = cells::<2>(n, || rng.normal() * size);
            let want = on_cpu(&table, &slots, n_bins, &rows, &cells);
            let filled = gpu.fill(&slots, &rows, &cells).unwrap();
            let got = read::<2>(&filled, slots.len(), n_bins);
            for v in 0..4 {
                let largest = want.iter().map(|c| numbers(c)[v].abs()).fold(0.0, f64::max);
                assert!(largest > 0.0);
                for (got, want) in got.iter().zip(&want) {
                    let error = (numbers(got)[v] - numbers(want)[v]).abs();
                    assert!(
                        error <= 1e-5 * largest,
                        "{error} of {largest}, wide: {wide}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_block_of_equal_largest_gradients_does_not_overflow() {
    let (n, n_bins) = (3 * Tuning::CHUNK, 3);
    let mut table = table(n, n_bins, 1);
    table.bins.fill(1);
    let slots = [table.slot(Column::Past { channel: 0, lag: 0 })];
    let rows = some_rows(&table, n);
    let mut gpu = gpu(&table, 1, n_bins);
    for wide in [false, true] {
        gpu.tuning.wide = wide;
        for g in [1.0, -1.0] {
            let cells = cells::<1>(n, || g);
            let filled = gpu.fill(&slots, &rows, &cells).unwrap();
            let got = read::<1>(&filled, 1, n_bins);
            let n = n as f64;
            assert_eq!(numbers(&got[1]), [g * n, n, n]);
            assert_eq!(numbers(&got[0]), [0.0; 3]);
        }
    }
}

#[test]
fn zero_weights_give_zero() {
    let (n, n_bins) = (10_000, 66);
    let table = table(n, n_bins, 1);
    let slots = [table.slot(Column::Past { channel: 0, lag: 5 })];
    let rows = some_rows(&table, n);
    let mut gpu = gpu(&table, 4, n_bins);
    let filled = gpu.fill(&slots, &rows, &cells::<4>(n, || 0.0)).unwrap();
    let got = read::<4>(&filled, 1, n_bins);
    assert!(got.iter().all(|c| c.g == [0.0; 4] && c.h == 0.0));
    assert_eq!(got.iter().map(|c| c.n).sum::<f64>(), n as f64);
}

#[test]
fn gradients_that_are_not_finite_are_refused() {
    let table = table(100, 66, 1);
    let slots = [table.slot(Column::Past { channel: 0, lag: 0 })];
    let rows = some_rows(&table, 100);
    let mut gpu = gpu(&table, 1, 66);
    for bad in [f64::NAN, f64::INFINITY] {
        let mut cells = cells::<1>(100, || 1.0);
        cells[50].g[0] = bad;
        let error = gpu.fill(&slots, &rows, &cells).err();
        assert!(error.is_some_and(|e| e.contains("finite")));
    }
}

/// Milliseconds since `start`, which moves on to now.
fn lap(start: &mut Instant) -> f64 {
    let now = Instant::now();
    let took = now.duration_since(*start).as_secs_f64() * 1e3;
    *start = now;
    took
}

/// Decides whether to go on with the GPU at all. Run it alone, with `--release` and `--nocapture`.
#[test]
#[ignore = "measures time, so it needs an idle machine"]
fn time_of_each_part() {
    const REPEATS: usize = 15;
    let n_bins = 66;
    println!("best of {REPEATS} in ms, 576 columns with {n_bins} bins, sketch of 4");
    println!("ready: integers, over and back: copies, read: back to cells");
    for n in [20_000, 100_000, 400_000] {
        let table = table(n, n_bins, 1);
        let slots: Vec<Slot> = window_columns().iter().map(|&c| table.slot(c)).collect();
        let rows: Vec<u32> = (0..n as u32).collect();
        let mut rng = Rng::new(0);
        let cells = cells::<4>(n, || rng.normal());
        let mut hist = vec![];
        let cpu = (0..REPEATS)
            .map(|_| {
                let mut start = Instant::now();
                hist = on_cpu(&table, &slots, n_bins, &rows, &cells);
                lap(&mut start)
            })
            .fold(f64::MAX, f64::min);
        println!(
            "\n{n} rows, {} threads of the CPU: {cpu:.2}",
            rayon::current_num_threads()
        );
        println!("sums    KB  ready   over kernel   back   read    all  times as fast");
        let mut gpu = gpu(&table, 4, n_bins);
        for wide in [false, true] {
            for kilobytes in [4, 8, 16, 32, 48] {
                gpu.tuning = Tuning {
                    wide,
                    shared: kilobytes << 10,
                };
                let mut best = [f64::MAX; 6];
                // The first one also allocates.
                for _ in 0..=REPEATS {
                    let mut start = Instant::now();
                    gpu.prepare(&rows, &cells).unwrap();
                    let ready = lap(&mut start);
                    gpu.send(&slots, n).unwrap();
                    gpu.stream.synchronize().unwrap();
                    let over = lap(&mut start);
                    gpu.launch(n).unwrap();
                    gpu.stream.synchronize().unwrap();
                    let kernel = lap(&mut start);
                    let filled = gpu.receive().unwrap();
                    let back = lap(&mut start);
                    hist.par_chunks_mut(n_bins)
                        .enumerate()
                        .for_each(|(c, cells)| filled.read(c, cells));
                    let parts = [ready, over, kernel, back, lap(&mut start)];
                    let all: f64 = parts.iter().sum();
                    if all < best[5] {
                        best[..5].copy_from_slice(&parts);
                        best[5] = all;
                    }
                }
                let sums = if wide { "wide" } else { "narrow" };
                let parts: String = best.iter().map(|t| format!(" {t:6.2}")).collect();
                println!("{sums:6} {kilobytes:3}{parts}  {:.1}", cpu / best[5]);
            }
        }
    }
}
