//! Histogram tree growing over binned, time-indexed inputs.

use crate::binning::Binner;
use crate::data::Windows;
use crate::params::{GrowPolicy, Params};
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::sync::Arc;

/// Where a split reads its value, relative to the row being routed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) enum Column {
    /// Past channel, `lag` steps before the end of the window.
    Past { channel: u32, lag: u32 },
    /// Past channel at the row's own phase, whole seasons back.
    Seasonal { channel: u32, season: u32 },
    /// The forecast step itself.
    Step,
    /// Future input at a fixed step.
    Future { feature: u32, step: u32 },
    /// Future input at the row's own step.
    FutureAligned { feature: u32 },
    /// The previous round's forecast, `offset` steps from the row's own.
    Forecast { output: u32, offset: i32 },
}

/// Lag of the latest observation sharing the phase of forecast step `h`.
pub(crate) fn seasonal_lag(h: usize, season: usize) -> usize {
    season * ((h + season) / season) - 1 - h
}

impl Column {
    /// Whether all rows of one window share the value.
    pub(crate) fn per_window(self) -> bool {
        matches!(self, Column::Past { .. } | Column::Future { .. })
    }
}

/// Binned inputs in one buffer, addressed relative to per-row anchors.
///
/// Every column is an (anchor, offset) pair and its bin for row `r` is
/// `bins[anchors[anchor][r] + offset]`, whatever kind of input it reads.
#[derive(Clone)]
pub(crate) struct Table {
    bins: Vec<u8>,
    /// Start of each channel in `bins`; `None` when it was not binned.
    past: Vec<Option<usize>>,
    future: Vec<Option<usize>>,
    steps: usize,
    seasons: Vec<u32>,
    /// Behind `Arc`s, so that a copy for other forecast bins shares all that stays the same.
    anchors: Arc<Vec<Vec<u32>>>,
    n_rows: usize,
    rows_per_window: usize,
    forecasts: Option<Forecasts>,
    /// The values behind the past and future `bins`, position by position; empty without linear
    /// leaves or extrapolation.
    raw: Arc<Vec<f32>>,
    /// Steps of a past and of a future window, 0 without one.
    #[cfg(any(test, feature = "cuda"))]
    lengths: [usize; 2],
}

/// The rows of some windows of a table, with only the inputs that they read.
#[cfg(any(test, feature = "cuda"))]
#[allow(dead_code)] // Until T3.
pub(crate) struct TablePart {
    /// Its `bins` and `raw` are empty, and its anchors are only those of the first two windows:
    /// it is there for `line` and `n_rows`.
    pub table: Table,
    pub bins: Vec<u8>,
    pub raw: Vec<f32>,
}

/// One channel's bins and, if kept, its values.
pub(crate) type Binned = (Vec<u8>, Vec<f32>);

/// Where a table keeps binned forecasts: one block per output, in which each window's steps are
/// padded with missing values so that neighbours beyond the horizon can be read safely.
#[derive(Clone, Copy)]
struct Forecasts {
    start: usize,
    before: usize,
    padded: usize,
    block: usize,
}

const LAST_OBSERVED: usize = 0;
const FIRST_FUTURE: usize = 1;
const OWN_STEP: usize = 2;
const OWN_FUTURE: usize = 3;
const FIRST_SEASON: usize = 4;

#[derive(Clone, Copy)]
pub(crate) struct Slot {
    anchor: u32,
    /// Added with wrap-around, so that lags can count backwards.
    offset: usize,
}

const MAX_STEP_BINS: usize = 254;

pub(crate) fn step_bins(horizon: usize) -> usize {
    horizon.min(MAX_STEP_BINS) + 1
}

pub(crate) struct Layout<'a> {
    pub x: &'a Windows,
    pub future: Option<&'a Windows>,
    pub horizon: usize,
    /// 1, or `horizon` when every step is its own row.
    pub rows_per_window: usize,
    pub seasons: &'a [usize],
    /// Steps before and after its own whose forecasts a row may read, and outputs per row.
    pub neighbors: (usize, usize),
    pub outputs: usize,
}

impl Table {
    /// `past` and `future` hold for each channel in use one bin per buffer row, and the values
    /// behind the bins if lines are to read them.
    pub fn new(l: Layout, past: Vec<Option<Binned>>, future: Vec<Option<Binned>>) -> Self {
        let size =
            |part: fn(&Binned) -> usize| past.iter().chain(&future).flatten().map(part).sum();
        let (n_bins, n_raw) = (size(|c| c.0.len()), size(|c| c.1.len()));
        let mut bins: Vec<u8> = Vec::with_capacity(n_bins + l.horizon);
        let mut raw = Vec::with_capacity(n_raw);
        let mut append = |channels: Vec<Option<Binned>>| -> Vec<Option<usize>> {
            let mut one = |(b, v): Binned| {
                bins.extend_from_slice(&b);
                raw.extend_from_slice(&v);
                bins.len() - b.len()
            };
            channels.into_iter().map(|c| c.map(&mut one)).collect()
        };
        let (past, future) = (append(past), append(future));
        let steps = bins.len();
        let step_bins = l.horizon.min(MAX_STEP_BINS);
        bins.extend((0..l.horizon).map(|h| 1 + (h * step_bins / l.horizon) as u8));

        let n_rows = l.x.n_samples * l.rows_per_window;
        let anchor = |f: &dyn Fn(usize, usize) -> usize| -> Vec<u32> {
            (0..n_rows)
                .map(|r| f(r / l.rows_per_window, r % l.rows_per_window) as u32)
                .collect()
        };
        let stride = l.future.map_or(0, |f| f.stride);
        let mut anchors = vec![
            anchor(&|i, _| l.x.end(i)),
            anchor(&|i, _| i * stride),
            anchor(&|_, h| h),
            anchor(&|i, h| i * stride + h),
        ];
        // A season never exceeds the window, so its latest same-phase step is always inside.
        anchors.extend(
            l.seasons
                .iter()
                .map(|&s| anchor(&|i, h| l.x.end(i) - seasonal_lag(h, s))),
        );
        let forecasts = (l.neighbors != (0, 0)).then(|| {
            let (before, after) = l.neighbors;
            let padded = before + l.horizon + after;
            let (start, block) = (bins.len(), padded * l.x.n_samples);
            bins.resize(start + block * l.outputs, 0);
            anchors.push(anchor(&|i, h| i * padded + before + h));
            Forecasts {
                start,
                before,
                padded,
                block,
            }
        });
        Self {
            forecasts,
            raw: Arc::new(raw),
            bins,
            past,
            future,
            steps,
            seasons: l.seasons.iter().map(|&s| s as u32).collect(),
            anchors: Arc::new(anchors),
            n_rows,
            rows_per_window: l.rows_per_window,
            #[cfg(any(test, feature = "cuda"))]
            lengths: [l.x.length, l.future.map_or(0, |f| f.length)],
        }
    }

    /// The part of the table that holds `windows`, whose first row becomes row 0.
    #[cfg(any(test, feature = "cuda"))]
    #[allow(dead_code)] // Until T3.
    pub fn part(&self, windows: Range<usize>) -> TablePart {
        let rows_per_window = self.rows_per_window;
        // A table of one window has no second one to tell the stride, and needs none.
        let stride = |anchor: usize| {
            let a = &self.anchors[anchor];
            a.get(rows_per_window)
                .map_or(0, |&second| (second - a[0]) as usize)
        };
        let (past_stride, future_stride) = (stride(LAST_OBSERVED), stride(FIRST_FUTURE));
        let positions = |stride: usize, length: usize| {
            windows.start * stride..(windows.end - 1) * stride + length
        };
        let past_positions = positions(past_stride, self.lengths[0]);
        let future_positions = positions(future_stride, self.lengths[1]);

        let size = |channels: &[Option<usize>], positions: &Range<usize>| {
            channels.iter().flatten().count() * positions.len()
        };
        let n_values = size(&self.past, &past_positions) + size(&self.future, &future_positions);
        let step_end = self.forecasts.map_or(self.bins.len(), |f| f.start);
        let mut bins: Vec<u8> = Vec::with_capacity(n_values + step_end - self.steps);
        let mut raw = Vec::with_capacity(if self.raw.is_empty() { 0 } else { n_values });
        let mut cut = |channels: &[Option<usize>], positions: Range<usize>| {
            let mut one = |start: usize| {
                let from = start + positions.start..start + positions.end;
                let at = bins.len();
                bins.extend_from_slice(&self.bins[from.clone()]);
                if !self.raw.is_empty() {
                    raw.extend_from_slice(&self.raw[from]);
                }
                at
            };
            channels.iter().map(|c| c.map(&mut one)).collect::<Vec<_>>()
        };
        let past = cut(&self.past, past_positions);
        let future = cut(&self.future, future_positions);
        let steps = bins.len();
        bins.extend_from_slice(&self.bins[self.steps..step_end]);

        let forecasts = self.forecasts.map(|f| {
            let start = bins.len();
            let block = f.padded * windows.len();
            for output in self.bins[f.start..].chunks_exact(f.block) {
                bins.extend_from_slice(&output[windows.start * f.padded..][..block]);
            }
            Forecasts { start, block, ..f }
        });

        let first = windows.start * rows_per_window;
        let kept = windows.len().min(2) * rows_per_window;
        let anchors = self
            .anchors
            .iter()
            .enumerate()
            .map(|(a, all)| {
                let shift = match a {
                    OWN_STEP => 0,
                    FIRST_FUTURE | OWN_FUTURE => windows.start * future_stride,
                    // The anchor of the forecasts comes last.
                    _ => match self.forecasts {
                        Some(f) if a == self.anchors.len() - 1 => windows.start * f.padded,
                        _ => windows.start * past_stride,
                    },
                };
                all[first..first + kept]
                    .iter()
                    .map(|&v| v - shift as u32)
                    .collect()
            })
            .collect();

        let table = Table {
            bins: Vec::new(),
            past,
            future,
            steps,
            seasons: self.seasons.clone(),
            anchors: Arc::new(anchors),
            n_rows: windows.len() * rows_per_window,
            rows_per_window,
            forecasts,
            raw: Arc::new(Vec::new()),
            lengths: self.lengths,
        };
        TablePart { table, bins, raw }
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// All bins. Training only changes those of the forecasts.
    #[cfg(feature = "cuda")]
    pub fn bins(&self) -> &[u8] {
        &self.bins
    }

    /// The values behind the first of the `bins`; empty if they are not kept.
    #[cfg(feature = "cuda")]
    pub fn raw(&self) -> &[f32] {
        &self.raw
    }

    /// Where a column reads the first row, how much further it does in every next window, and after how
    /// many steps it begins anew. Step `h` of window `i` reads at `first + i * stride + h % period`.
    #[cfg(any(test, feature = "cuda"))]
    pub fn line(&self, col: Column) -> (usize, usize, usize) {
        let slot = self.slot(col);
        let anchor = &self.anchors[slot.anchor as usize];
        let second = anchor.get(self.rows_per_window).unwrap_or(&anchor[0]);
        let period = match col {
            _ if col.per_window() => 1,
            Column::Seasonal { season, .. } => season as usize,
            _ => self.rows_per_window,
        };
        (
            self.position(slot, 0),
            (second - anchor[0]) as usize,
            period,
        )
    }

    /// Makes `pred`, one value per row and output, the forecast that `Column::Forecast` reads.
    pub fn set_forecasts(&mut self, pred: &[f32], binners: &[Binner]) {
        let Some(f) = &self.forecasts else { return };
        let (steps, outputs) = (self.rows_per_window, binners.len());
        for (o, (block, binner)) in self.bins[f.start..]
            .chunks_exact_mut(f.block)
            .zip(binners)
            .enumerate()
        {
            block
                .par_chunks_exact_mut(f.padded)
                .zip(pred.par_chunks_exact(steps * outputs))
                .with_min_len(64)
                .for_each(|(bins, pred)| {
                    let own = pred.iter().skip(o).step_by(outputs);
                    bins[f.before..]
                        .iter_mut()
                        .zip(own)
                        .for_each(|(b, &p)| *b = binner.bin(p));
                });
        }
    }

    pub fn slot(&self, col: Column) -> Slot {
        let past = |c: u32| self.past[c as usize].expect("channel is binned");
        let future = |f: u32| self.future[f as usize].expect("feature is binned");
        let (anchor, offset) = match col {
            Column::Past { channel, lag } => {
                (LAST_OBSERVED, past(channel).wrapping_sub(lag as usize))
            }
            Column::Seasonal { channel, season } => {
                let i = self
                    .seasons
                    .iter()
                    .position(|&s| s == season)
                    .expect("known season");
                (FIRST_SEASON + i, past(channel))
            }
            Column::Step => (OWN_STEP, self.steps),
            Column::Future { feature, step } => (FIRST_FUTURE, future(feature) + step as usize),
            Column::FutureAligned { feature } => (OWN_FUTURE, future(feature)),
            Column::Forecast { output, offset } => {
                let f = self.forecasts.as_ref().expect("neighbours are in use");
                let start = f.start + output as usize * f.block;
                (
                    self.anchors.len() - 1,
                    start.wrapping_add_signed(offset as isize),
                )
            }
        };
        Slot {
            anchor: anchor as u32,
            offset,
        }
    }

    /// Where `row` reads its bin, and its value if those are kept.
    fn position(&self, slot: Slot, row: usize) -> usize {
        (self.anchors[slot.anchor as usize][row] as usize).wrapping_add(slot.offset)
    }

    pub fn bin(&self, slot: Slot, row: usize) -> u8 {
        self.bins[self.position(slot, row)]
    }

    pub fn value(&self, slot: Slot, row: usize) -> f32 {
        self.raw[self.position(slot, row)]
    }

    /// `bin` of one column, for use on many rows.
    fn bins_of(&self, slot: Slot) -> impl Fn(u32) -> u8 + Sync + '_ {
        let (bins, anchor) = (&self.bins[..], &self.anchors[slot.anchor as usize][..]);
        move |r| bins[(anchor[r as usize] as usize).wrapping_add(slot.offset)]
    }

    /// Adds the cell of each of `rows` to the histogram of every column in `group`, which all
    /// share an anchor. Several columns per pass look each row up once, and additions to one
    /// histogram need not wait for those to another.
    pub fn fill<const N: usize, const W: usize, T: Acc<W>>(
        &self,
        slots: [Slot; N],
        mut hists: [&mut [T]; N],
        rows: &[u32],
        cells: &[T],
    ) {
        let bins = &self.bins[..];
        let anchor = &self.anchors[slots[0].anchor as usize][..];
        let offsets = slots.map(|slot| slot.offset);
        for (&r, &cell) in rows.iter().zip(cells) {
            let at = anchor[r as usize] as usize;
            for (hist, offset) in hists.iter_mut().zip(offsets) {
                // The position stays checked: the anchors and offsets that give it are not
                // argued here, so an out-of-range one must still panic.
                let bin = bins[at.wrapping_add(offset)] as usize;
                debug_assert!(bin < hist.len(), "bin {bin} of {} bins", hist.len());
                // SAFETY: `bin` is a bin of this column. `Binner::bin` returns at most
                // `n_bins() - 1`, forecasts and step bins are below `n_bins` by construction,
                // and `hist` has `n_bins` cells for this column (`by_column`), so `bin < hist.len()`.
                unsafe { hist.get_unchecked_mut(bin) }.add(&cell);
            }
        }
    }

    /// `fill` for a group of 1, 2, 4 or 8 columns, which share an anchor.
    pub fn fill_group<const W: usize, T: Acc<W>>(
        &self,
        slots: &[Slot],
        hists: Vec<&mut [T]>,
        rows: &[u32],
        cells: &[T],
    ) {
        match slots.len() {
            8 => self.fill_n::<8, W, T>(slots, hists, rows, cells),
            4 => self.fill_n::<4, W, T>(slots, hists, rows, cells),
            2 => self.fill_n::<2, W, T>(slots, hists, rows, cells),
            _ => self.fill_n::<1, W, T>(slots, hists, rows, cells),
        }
    }

    fn fill_n<const N: usize, const W: usize, T: Acc<W>>(
        &self,
        slots: &[Slot],
        hists: Vec<&mut [T]>,
        rows: &[u32],
        cells: &[T],
    ) {
        let slots: [Slot; N] = slots.try_into().unwrap();
        let hists: [&mut [T]; N] = hists.try_into().ok().unwrap();
        self.fill(slots, hists, rows, cells)
    }

    /// The values that `rows` have in a past or future column.
    pub fn values(&self, col: Column, rows: &[u32]) -> Vec<f32> {
        let slot = self.slot(col);
        let anchor = &self.anchors[slot.anchor as usize];
        rows.iter()
            .map(|&r| self.raw[(anchor[r as usize] as usize).wrapping_add(slot.offset)])
            .collect()
    }

    /// Adds the leaves of `trees` to `pred`, which holds `dims` values per row.
    pub fn add_trees(&self, trees: &[&Tree], dims: usize, pred: &mut [f32]) {
        let walks: Vec<Walk> = trees.iter().map(|t| self.walk(t)).collect();
        pred.par_chunks_mut(dims * BLOCK).enumerate().for_each_init(
            || vec![[0usize; BLOCK]; self.anchors.len()],
            |anchors, (block, out)| {
                let first = block * BLOCK;
                let n = out.len() / dims;
                for (a, all) in anchors.iter_mut().zip(self.anchors.iter()) {
                    a.iter_mut()
                        .zip(&all[first..first + n])
                        .for_each(|(a, &v)| *a = v as usize);
                }
                for (walk, tree) in walks.iter().zip(trees) {
                    let mut at = [0u32; BLOCK];
                    for _ in 0..walk.depth {
                        for (k, at) in at[..n].iter_mut().enumerate() {
                            let s = &walk.steps[*at as usize];
                            let pos =
                                anchors[s.slot.anchor as usize][k].wrapping_add(s.slot.offset);
                            let left = self.bins[pos].wrapping_sub(s.first) < s.count;
                            *at = s.next[usize::from(left)];
                        }
                    }
                    for (k, out) in out.chunks_exact_mut(dims).enumerate() {
                        let leaf = at[k] as usize - tree.nodes.len();
                        let values = &tree.values[leaf * dims..][..dims];
                        out.iter_mut().zip(values).for_each(|(o, v)| *o += v);
                        if let Some(Some((slot, line))) = walk.lines.get(leaf) {
                            let pos = anchors[slot.anchor as usize][k].wrapping_add(slot.offset);
                            if let Some(z) = line.along(self.raw[pos]) {
                                let slopes = &tree.slopes[leaf * dims..][..dims];
                                out.iter_mut().zip(slopes).for_each(|(o, s)| *o += s * z);
                            }
                        }
                    }
                }
            },
        );
    }

    fn walk(&self, tree: &Tree) -> Walk {
        let n = tree.nodes.len();
        let index = |child: i32| {
            if child >= 0 {
                child as u32
            } else {
                (n + !child as usize) as u32
            }
        };
        let mut steps: Vec<Step> = tree
            .nodes
            .iter()
            .map(|node| {
                let first = u8::from(!node.missing_left);
                Step {
                    slot: self.slot(node.col),
                    next: [index(node.right), index(node.left)],
                    first,
                    count: node.threshold + 1 - first,
                }
            })
            .collect();
        // Parents precede children, so one pass settles all levels.
        let mut level = vec![0; n + n + 1];
        for (i, s) in steps.iter().enumerate() {
            s.next
                .iter()
                .for_each(|&c| level[c as usize] = level[i] + 1);
        }
        // Leaves point at themselves; the bin they read is irrelevant.
        steps.extend((n..=2 * n).map(|i| Step {
            slot: self.slot(Column::Step),
            next: [i as u32; 2],
            first: 0,
            count: 0,
        }));
        Walk {
            lines: tree
                .lines
                .iter()
                .map(|l| l.map(|l| (self.slot(l.col), l)))
                .collect(),
            steps,
            depth: level.into_iter().max().unwrap_or(0),
        }
    }
}

/// Rows routed together. Stepping a whole block through a tree one level at a time avoids
/// waiting for each row's branches in turn.
const BLOCK: usize = 64;

/// A tree prepared for traversal: its nodes followed by its leaves.
struct Walk {
    /// Per leaf, or empty.
    lines: Vec<Option<(Slot, Line)>>,
    steps: Vec<Step>,
    depth: usize,
}

/// Bins in `first..first + count` continue at `next[1]`, others at `next[0]`.
struct Step {
    slot: Slot,
    next: [u32; 2],
    first: u8,
    count: u8,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Node {
    pub col: Column,
    /// Rows with `1 <= bin <= threshold` go left.
    pub threshold: u8,
    pub missing_left: bool,
    /// Non-negative: node index. Negative: leaf `!child`.
    pub left: i32,
    pub right: i32,
    pub gain: f64,
}

impl Node {
    #[inline]
    pub fn goes_left(&self, bin: u8) -> bool {
        if bin == 0 {
            self.missing_left
        } else {
            bin <= self.threshold
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Tree {
    pub nodes: Vec<Node>,
    /// `n_leaves x outputs`, row-major.
    pub values: Vec<f32>,
    /// Per leaf the line it follows; empty if no leaf has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lines: Vec<Option<Line>>,
    /// Like `values`, per unit of the line's input.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slopes: Vec<f32>,
    /// Per leaf how much its training rows count together; empty in models saved before it was kept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weights: Vec<f32>,
}

/// Where a leaf varies with an input instead of being constant.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Line {
    pub col: Column,
    /// The line applies above this value, or below it; missing values never follow it.
    pub from: f32,
    pub above: bool,
    /// It is flat outside this range.
    pub range: (f32, f32),
    /// Where it crosses the leaf's constant value.
    pub middle: f32,
}

impl Line {
    #[inline]
    pub fn applies(&self, v: f32) -> bool {
        if self.above {
            v > self.from
        } else {
            v < self.from
        }
    }

    /// What to multiply the slopes with.
    #[inline]
    pub fn along(&self, v: f32) -> Option<f32> {
        let within = |v: f32| v.max(self.range.0).min(self.range.1);
        self.applies(v).then(|| within(v) - self.middle)
    }
}

/// An input on the path to a leaf, and whether the leaf is unbounded below and above in it.
#[derive(Clone, Copy)]
pub(crate) struct Reach {
    pub col: Column,
    pub open_below: bool,
    pub open_above: bool,
}

/// The inputs that each leaf was split on.
pub(crate) fn split_inputs(nodes: &[Node]) -> Vec<Vec<Reach>> {
    fn visit(nodes: &[Node], at: i32, path: &mut Vec<(Column, bool)>, out: &mut [Vec<Reach>]) {
        if at < 0 {
            let inputs = &mut out[!at as usize];
            for &(col, _) in path.iter() {
                if inputs.iter().all(|i| i.col != col) {
                    inputs.push(Reach {
                        col,
                        open_below: !path.contains(&(col, true)),
                        open_above: !path.contains(&(col, false)),
                    });
                }
            }
            return;
        }
        let node = &nodes[at as usize];
        for (child, right) in [(node.left, false), (node.right, true)] {
            path.push((node.col, right));
            visit(nodes, child, path, out);
            path.pop();
        }
    }
    let mut out = vec![vec![]; nodes.len() + 1];
    if !nodes.is_empty() {
        visit(nodes, 0, &mut vec![], &mut out);
    }
    out
}

#[derive(Clone, Copy)]
pub(crate) struct Cell<const W: usize> {
    pub g: [f64; W],
    pub h: f64,
    pub n: f64,
}

impl<const W: usize> Cell<W> {
    pub const ZERO: Self = Self {
        g: [0.0; W],
        h: 0.0,
        n: 0.0,
    };

    #[inline]
    fn add(&mut self, o: &Self) {
        for w in 0..W {
            self.g[w] += o.g[w];
        }
        self.h += o.h;
        self.n += o.n;
    }

    #[inline]
    fn plus(mut self, o: &Self) -> Self {
        self.add(o);
        self
    }

    #[inline]
    fn minus(mut self, o: &Self) -> Self {
        for w in 0..W {
            self.g[w] -= o.g[w];
        }
        self.h -= o.h;
        self.n -= o.n;
        self
    }

    /// Loss that the best constant for these rows removes, given the penalties on its absolute
    /// value and its square.
    #[inline]
    fn score(&self, l1: f64, l2: f64) -> f64 {
        let square = |g: &f64| match l1 > 0.0 {
            true => (g.abs() - l1).max(0.0).powi(2),
            false => g * g,
        };
        self.g.iter().map(square).sum::<f64>() / (self.h + l2)
    }
}

/// A cell of a leaf whose rows all have a hessian of 1. Its count is its hessian, so only the
/// gradients and the hessian are summed; `Cell::n` is set from `h` once the histogram is filled.
#[derive(Clone, Copy)]
pub(crate) struct Slim<const W: usize> {
    pub g: [f64; W],
    pub h: f64,
}

/// What histograms are filled with: a full `Cell`, or a `Slim` one for a leaf of unit hessian.
pub(crate) trait Acc<const W: usize>: Copy + Send + Sync {
    const ZERO: Self;
    fn add(&mut self, o: &Self);
    /// Runs `f`, which fills the histograms of `group`, and leaves them as `Cell`s.
    fn with_hists<R>(group: &mut [Scanned<'_, W>], f: impl FnOnce(Vec<&mut [Self]>) -> R) -> R;
}

impl<const W: usize> Acc<W> for Cell<W> {
    const ZERO: Self = Cell::ZERO;

    #[inline]
    fn add(&mut self, o: &Self) {
        Cell::add(self, o)
    }

    fn with_hists<R>(group: &mut [Scanned<'_, W>], f: impl FnOnce(Vec<&mut [Self]>) -> R) -> R {
        let hists = group
            .iter_mut()
            .map(|c| {
                c.own.fill(Cell::ZERO);
                &mut *c.own
            })
            .collect();
        f(hists)
    }
}

impl<const W: usize> Acc<W> for Slim<W> {
    const ZERO: Self = Slim {
        g: [0.0; W],
        h: 0.0,
    };

    #[inline]
    fn add(&mut self, o: &Self) {
        for w in 0..W {
            self.g[w] += o.g[w];
        }
        self.h += o.h;
    }

    fn with_hists<R>(group: &mut [Scanned<'_, W>], f: impl FnOnce(Vec<&mut [Self]>) -> R) -> R {
        let mut scratch = vec![Slim::ZERO; group.iter().map(|c| c.own.len()).sum()];
        let result = {
            let mut rest = &mut scratch[..];
            let hists = group
                .iter()
                .map(|c| {
                    let (hist, tail) = std::mem::take(&mut rest).split_at_mut(c.own.len());
                    rest = tail;
                    hist
                })
                .collect();
            f(hists)
        };
        let mut at = 0;
        for c in group.iter_mut() {
            let n = c.own.len();
            for (own, s) in c.own.iter_mut().zip(&scratch[at..at + n]) {
                *own = Cell {
                    g: s.g,
                    h: s.h,
                    n: s.h,
                };
            }
            at += n;
        }
        result
    }
}

/// Columns whose histograms are built in one pass over the rows.
pub(crate) const GROUP: usize = 8;

/// Splits columns that share an anchor into groups of `GROUP`, then of 4, 2 and 1 for the rest,
/// so that no column goes alone while a pair or four could be done together.
fn groups_of<'a, 'h, const W: usize>(
    mut same: &'a mut [Scanned<'h, W>],
) -> Vec<&'a mut [Scanned<'h, W>]> {
    let mut out = vec![];
    while !same.is_empty() {
        let n = match same.len() {
            n if n >= GROUP => GROUP,
            n if n >= 4 => 4,
            n if n >= 2 => 2,
            _ => 1,
        };
        let (head, tail) = same.split_at_mut(n);
        out.push(head);
        same = tail;
    }
    out
}

/// A column during a scan: where it reads, and the histograms of the scanned leaf and, if it is
/// wanted, of its sibling.
pub(crate) struct Scanned<'h, const W: usize> {
    pub col: usize,
    pub slot: Slot,
    pub own: &'h mut [Cell<W>],
    pub sibling: Option<&'h mut [Cell<W>]>,
}

/// Thresholds whose gains are computed together.
const BATCH: usize = 8;

/// The rows left of each threshold in a batch.
struct Lefts<const W: usize> {
    cell: [Cell<W>; BATCH],
    threshold: [u8; BATCH],
    len: usize,
}

impl<const W: usize> Lefts<W> {
    fn new() -> Self {
        Self {
            cell: [Cell::ZERO; BATCH],
            threshold: [0; BATCH],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, threshold: u8, left: &Cell<W>) {
        (self.cell[self.len], self.threshold[self.len]) = (*left, threshold);
        self.len += 1;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Split {
    pub gain: f64,
    /// What splits are compared by: the gain, or a noisy version of it.
    pub key: f64,
    pub col: usize,
    pub threshold: u8,
    pub missing_left: bool,
}

/// The columns that one split may use, and the noise in comparing them.
pub(crate) struct Draw {
    pub seed: u64,
    /// Per column; empty if all are allowed.
    pub allowed: Vec<bool>,
    pub noise: f64,
}

struct Leaf<H> {
    start: usize,
    end: usize,
    depth: usize,
    /// Node and side that point at this leaf.
    parent: Option<(usize, bool)>,
    /// Only if it can be split.
    hist: Option<H>,
    split: Option<Split>,
}

/// Where the rows of a tree and the histograms of its leaves are. `Grower` decides what to split.
///
/// Leaves are ranges of the rows. Without a draw, a leaf gets its histogram but no split.
pub(crate) trait Place<const W: usize> {
    type Hist;

    fn n_rows(&self) -> usize;

    /// Typical size of the gradients; only needed for noise.
    fn spread(&mut self) -> f64;

    /// The histogram of all rows, and the best split.
    fn root(&mut self, tree: &Grower<W>, draw: Option<Draw>) -> (Self::Hist, Option<Split>);

    /// Moves the rows of a leaf that go left before the others, both in their old order, and
    /// returns where those start. `hist` is that of the leaf, for which `split` was found.
    fn divide(
        &mut self,
        tree: &Grower<W>,
        rows: Range<usize>,
        node: &Node,
        hist: &Self::Hist,
    ) -> usize;

    /// The histogram and best split of a child with these rows, and those of its sibling, whose
    /// histogram is what is left of `parent`.
    fn children(
        &mut self,
        tree: &Grower<W>,
        rows: Range<usize>,
        parent: Self::Hist,
        draws: [Option<Draw>; 2],
    ) -> [(Self::Hist, Option<Split>); 2];

    /// Starts work on the leaf with `rows`, which is split after the one with `splitting`. Its
    /// division and the search of its smaller child may then be done before the split is needed.
    /// Nothing is returned: what is done is kept for `divide` and `children`. The default does
    /// nothing, as the CPU does its work when it is needed.
    fn speculate(
        &mut self,
        _: &Grower<W>,
        _splitting: Range<usize>,
        _rows: Range<usize>,
        _node: &Node,
        _hist: &mut Self::Hist,
        _child_depth_ok: bool,
    ) {
    }

    /// The split that gains the most over all of these leaves together.
    fn question(&mut self, tree: &Grower<W>, leaves: &[&Self::Hist], draw: &Draw) -> Option<Split>;

    /// What each of these leaves gains from `split`, or `None` if it has to stay whole.
    fn gains(
        &mut self,
        tree: &Grower<W>,
        leaves: &mut [&mut Self::Hist],
        split: Split,
    ) -> Vec<Option<f64>>;

    /// Takes a histogram that is no longer needed.
    fn recycle(&mut self, hist: Self::Hist);
}

/// Everything in the memory of the CPU.
struct Local<'a, const W: usize> {
    rows: Vec<u32>,
    /// Histogram buffers that are free.
    pool: &'a mut Vec<Vec<Cell<W>>>,
    grad: &'a [[f32; W]],
    hess: &'a [f32],
}

impl<const W: usize> Local<'_, W> {
    fn histogram(&mut self, tree: &Grower<W>) -> Vec<Cell<W>> {
        let mut hist = self.pool.pop().unwrap_or_default();
        hist.resize(tree.n_bins.iter().sum(), Cell::ZERO);
        hist
    }
}

impl<const W: usize> Place<W> for Local<'_, W> {
    type Hist = Vec<Cell<W>>;

    fn n_rows(&self) -> usize {
        self.rows.len()
    }

    fn spread(&mut self) -> f64 {
        let (mut squares, mut total) = (0.0, 0.0);
        for &r in &self.rows {
            let g = &self.grad[r as usize];
            squares += g.iter().map(|g| (*g as f64).powi(2)).sum::<f64>();
            total += self.hess[r as usize] as f64;
        }
        (squares / total.max(f64::MIN_POSITIVE)).sqrt()
    }

    fn root(&mut self, tree: &Grower<W>, draw: Option<Draw>) -> (Self::Hist, Option<Split>) {
        let mut hist = self.histogram(tree);
        let split = tree.scan(&self.rows, &mut hist, None, [draw, None])[0];
        (hist, split)
    }

    fn divide(
        &mut self,
        tree: &Grower<W>,
        rows: Range<usize>,
        node: &Node,
        _: &Self::Hist,
    ) -> usize {
        let bin = tree.table.bins_of(tree.table.slot(node.col));
        let start = rows.start;
        start + split_rows(&mut self.rows[rows], |r| node.goes_left(bin(r)))
    }

    fn children(
        &mut self,
        tree: &Grower<W>,
        rows: Range<usize>,
        mut parent: Self::Hist,
        draws: [Option<Draw>; 2],
    ) -> [(Self::Hist, Option<Split>); 2] {
        let mut hist = self.histogram(tree);
        let [own, sibling] = tree.scan(&self.rows[rows], &mut hist, Some(&mut parent), draws);
        [(hist, own), (parent, sibling)]
    }

    fn question(&mut self, tree: &Grower<W>, leaves: &[&Self::Hist], draw: &Draw) -> Option<Split> {
        (0..tree.cols.len())
            .into_par_iter()
            .filter(|&col| draw.allowed.get(col) != Some(&false))
            .map(|col| {
                let columns: Vec<_> = leaves.iter().map(|l| tree.column(l, col)).collect();
                tree.best_common_threshold(col, &columns, draw)
            })
            .reduce(|| None, better)
    }

    fn gains(
        &mut self,
        tree: &Grower<W>,
        leaves: &mut [&mut Self::Hist],
        split: Split,
    ) -> Vec<Option<f64>> {
        let gain = |hist: &&mut Self::Hist| tree.gain(split, tree.column(hist, split.col));
        leaves.iter().map(gain).collect()
    }

    fn recycle(&mut self, hist: Self::Hist) {
        self.pool.push(hist);
    }
}

fn link(nodes: &mut [Node], (node, is_left): (usize, bool)) -> &mut i32 {
    if is_left {
        &mut nodes[node].left
    } else {
        &mut nodes[node].right
    }
}

/// Ties go to the earlier column so that results do not depend on scheduling.
pub(crate) fn better(a: Option<Split>, b: Option<Split>) -> Option<Split> {
    match (a, b) {
        (Some(a), Some(b)) if b.key > a.key || (b.key == a.key && b.col < a.col) => Some(b),
        (None, b) => b,
        (a, _) => a,
    }
}

pub(crate) struct Grown {
    pub nodes: Vec<Node>,
    /// Rows of each leaf.
    pub leaves: Vec<Vec<u32>>,
}

pub(crate) struct Grower<'a, const W: usize> {
    pub table: &'a Table,
    pub cols: &'a [Column],
    /// Bin count per column.
    pub n_bins: &'a [usize],
    /// Per tree row.
    pub grad: &'a [[f32; W]],
    pub hess: &'a [f32],
    pub params: &'a Params,
    /// Direction in which each column may move the forecast; 0 leaves it free.
    pub signs: &'a [i8],
    /// How to get the average output's gradient from a sketched one.
    pub average: [f64; W],
    /// Penalty on the absolute value of a leaf, on the scale of `grad`.
    pub l1: f64,
    /// Noise in the comparison of splits, relative to the spread of the gradients.
    pub noise: f64,
    /// For the draws of this tree.
    pub seed: u64,
}

impl<const W: usize> Grower<'_, W> {
    /// `pool` recycles histogram buffers between trees.
    pub fn grow(&self, rows: Vec<u32>, pool: &mut Vec<Vec<Cell<W>>>) -> Grown {
        let mut place = Local {
            rows,
            pool,
            grad: self.grad,
            hess: self.hess,
        };
        let (nodes, leaves) = self.grow_in(&mut place);
        let leaves = leaves.into_iter().map(|l| place.rows[l].to_vec());
        Grown {
            nodes,
            leaves: leaves.collect(),
        }
    }

    /// The nodes of a tree over the rows of `place`, and where the rows of every leaf end up.
    pub fn grow_in<P: Place<W>>(&self, place: &mut P) -> (Vec<Node>, Vec<Range<usize>>) {
        let mut nodes: Vec<Node> = vec![];
        let leaves = match self.params.grow_policy {
            GrowPolicy::Leafwise => self.grow_leafwise(place, &mut nodes),
            GrowPolicy::Symmetric => self.grow_levels(place, &mut nodes),
        };
        for (i, leaf) in leaves.iter().enumerate() {
            if let Some(slot) = leaf.parent {
                *link(&mut nodes, slot) = !(i as i32);
            }
        }
        let ranges = leaves.iter().map(|l| l.start..l.end).collect();
        let hists = leaves.into_iter().filter_map(|l| l.hist);
        hists.for_each(|hist| place.recycle(hist));
        (nodes, ranges)
    }

    /// Only needed for noise.
    fn spread<P: Place<W>>(&self, place: &mut P) -> f64 {
        match self.noise == 0.0 {
            true => 0.0,
            false => place.spread(),
        }
    }

    fn grow_leafwise<P: Place<W>>(
        &self,
        place: &mut P,
        nodes: &mut Vec<Node>,
    ) -> Vec<Leaf<P::Hist>> {
        let (max_leaves, spread) = (self.params.leaf_limit(), self.spread(place));
        let mut leaves = vec![self.root(place, Some(self.draw(0, spread)))];
        while leaves.len() < max_leaves {
            let best = (0..leaves.len())
                .filter_map(|i| leaves[i].split.map(|s| (i, s)))
                .reduce(|a, b| if b.1.gain > a.1.gain { b } else { a });
            let Some((at, split)) = best else { break };
            // Speculation needs the split of the other leaf to be the same as it is when it is split,
            // which only holds without noise and without draws of columns.
            let speculate = self.noise == 0.0 && self.params.colsample_split == 1.0;
            if speculate && leaves.len() + 2 <= max_leaves {
                let second = (0..leaves.len())
                    .filter(|&i| i != at)
                    .filter_map(|i| leaves[i].split.map(|s| (i, s)))
                    .reduce(|a, b| if b.1.gain > a.1.gain { b } else { a });
                if let Some((b, s)) = second {
                    let node = Node {
                        col: self.cols[s.col],
                        threshold: s.threshold,
                        missing_left: s.missing_left,
                        left: 0,
                        right: 0,
                        gain: s.gain,
                    };
                    let child_depth_ok = match self.params.max_depth {
                        0 => true,
                        max => leaves[b].depth + 1 < max,
                    };
                    let splitting = leaves[at].start..leaves[at].end;
                    let rows = leaves[b].start..leaves[b].end;
                    if let Some(hist) = leaves[b].hist.as_mut() {
                        place.speculate(self, splitting, rows, &node, hist, child_depth_ok);
                    }
                }
            }
            let last = leaves.len() + 1 == max_leaves;
            let wanted = |leaf: &Leaf<P::Hist>| !last && self.splittable(leaf);
            let (left, right) =
                self.divide(&mut leaves[at], split, place, nodes, wanted, Some(spread));
            leaves[at] = left;
            leaves.push(right);
        }
        leaves
    }

    /// One question per level. A leaf that cannot be split by it stays as it is and takes part in
    /// the next level.
    fn grow_levels<P: Place<W>>(&self, place: &mut P, nodes: &mut Vec<Node>) -> Vec<Leaf<P::Hist>> {
        let (depth, spread) = (self.params.symmetric_depth(), self.spread(place));
        let mut leaves = vec![self.root(place, None)];
        for level in 1..=depth {
            let draw = self.draw(level as u64, spread);
            let open: Vec<&P::Hist> = leaves.iter().filter_map(|l| l.hist.as_ref()).collect();
            let Some(split) = place.question(self, &open, &draw) else {
                break;
            };
            let mut open: Vec<_> = leaves.iter_mut().filter_map(|l| l.hist.as_mut()).collect();
            let mut gains = place.gains(self, &mut open, split).into_iter();
            let wanted = |leaf: &Leaf<P::Hist>| level < depth && self.splittable(leaf);
            let mut next = Vec::with_capacity(2 * leaves.len());
            for mut leaf in leaves {
                let gain = leaf.hist.as_ref().and_then(|_| gains.next().flatten());
                let Some(gain) = gain else {
                    next.push(leaf);
                    continue;
                };
                let split = Split { gain, ..split };
                let (left, right) = self.divide(&mut leaf, split, place, nodes, wanted, None);
                next.extend([left, right]);
            }
            leaves = next;
        }
        leaves
    }

    /// The leaf of all rows, with a histogram and its best split if it can be split.
    fn root<P: Place<W>>(&self, place: &mut P, draw: Option<Draw>) -> Leaf<P::Hist> {
        let mut root = Leaf {
            start: 0,
            end: place.n_rows(),
            depth: 0,
            parent: None,
            hist: None,
            split: None,
        };
        if self.splittable(&root) {
            let (hist, split) = place.root(self, draw);
            (root.hist, root.split) = (Some(hist), split);
        }
        root
    }

    /// Splits a leaf in two. Children that are `wanted` for further splits get a histogram, and
    /// given the `spread` of the gradients also their best split.
    fn divide<P: Place<W>>(
        &self,
        leaf: &mut Leaf<P::Hist>,
        split: Split,
        place: &mut P,
        nodes: &mut Vec<Node>,
        wanted: impl Fn(&Leaf<P::Hist>) -> bool,
        spread: Option<f64>,
    ) -> (Leaf<P::Hist>, Leaf<P::Hist>) {
        let parent = leaf.hist.take().expect("only leaves with one are split");
        let (start, end) = (leaf.start, leaf.end);
        let node = Node {
            col: self.cols[split.col],
            threshold: split.threshold,
            missing_left: split.missing_left,
            left: 0,
            right: 0,
            gain: split.gain,
        };
        let mid = place.divide(self, start..end, &node, &parent);
        let id = nodes.len();
        nodes.push(node);
        if let Some(slot) = leaf.parent {
            *link(nodes, slot) = id as i32;
        }

        let child = |start, end, is_left| Leaf {
            start,
            end,
            depth: leaf.depth + 1,
            parent: Some((id, is_left)),
            hist: None,
            split: None,
        };
        let (mut left, mut right) = (child(start, mid, true), child(mid, end, false));
        let (small, large) = if mid - start <= end - mid {
            (&mut left, &mut right)
        } else {
            (&mut right, &mut left)
        };
        let open = [wanted(small), wanted(large)];
        if open == [false; 2] {
            place.recycle(parent);
            return (left, right);
        }
        let draw = |leaf: &Leaf<P::Hist>, open: bool| {
            let (id, is_left) = leaf.parent?;
            let of_leaf = 1 + 2 * id as u64 + u64::from(is_left);
            spread.filter(|_| open).map(|s| self.draw(of_leaf, s))
        };
        let draws = [draw(small, open[0]), draw(large, open[1])];
        let found = place.children(self, small.start..small.end, parent, draws);
        for ((leaf, open), (hist, split)) in [small, large].into_iter().zip(open).zip(found) {
            leaf.split = split;
            match !open || (spread.is_some() && split.is_none()) {
                true => place.recycle(hist),
                false => leaf.hist = Some(hist),
            }
        }
        (left, right)
    }

    fn splittable<H>(&self, leaf: &Leaf<H>) -> bool {
        let depth_ok = self.params.max_depth == 0 || leaf.depth < self.params.max_depth;
        depth_ok && leaf.end - leaf.start >= 2 * self.params.min_samples_leaf.max(1)
    }

    /// What chance decides about split number `id` of the tree.
    fn draw(&self, id: u64, spread: f64) -> Draw {
        let seed = Rng::new(self.seed ^ id.wrapping_mul(0xD6E8_FEB8_6659_FD93)).next();
        let (n, share) = (self.cols.len(), self.params.colsample_split);
        let mut allowed = vec![];
        if share < 1.0 {
            allowed = vec![false; n];
            let k = ((share * n as f64).ceil() as usize).max(1);
            for c in Rng::new(seed).choose(n, k) {
                allowed[c] = true;
            }
        }
        Draw {
            seed,
            allowed,
            noise: self.noise * spread,
        }
    }

    /// Fills `hist` from `rows` and finds the best split of that leaf. Given the parent's
    /// histogram, also turns it into the sibling's and finds the sibling's best split. Doing it
    /// all in one pass over the columns keeps each column's cells in cache. Without a draw a leaf
    /// only gets its histogram.
    fn scan(
        &self,
        rows: &[u32],
        hist: &mut [Cell<W>],
        parent: Option<&mut [Cell<W>]>,
        draws: [Option<Draw>; 2],
    ) -> [Option<Split>; 2] {
        // With unit hessians the histograms count rows in `h`, so they fill `Slim` cells.
        if rows.iter().all(|&r| self.hess[r as usize] == 1.0) {
            self.scan_with(rows, hist, parent, draws, |r| Slim {
                g: self.grad[r as usize].map(f64::from),
                h: 1.0,
            })
        } else {
            self.scan_with(rows, hist, parent, draws, |r| Cell {
                g: self.grad[r as usize].map(f64::from),
                h: self.hess[r as usize] as f64,
                n: 1.0,
            })
        }
    }

    /// `scan` with the cell of each row given by `cell`.
    fn scan_with<T: Acc<W>>(
        &self,
        rows: &[u32],
        hist: &mut [Cell<W>],
        parent: Option<&mut [Cell<W>]>,
        draws: [Option<Draw>; 2],
        cell: impl Fn(u32) -> T + Sync,
    ) -> [Option<Split>; 2] {
        // Gather once so that every column reads gradients sequentially.
        let cells: Vec<T> = rows
            .par_iter()
            .with_min_len(PIECE)
            .map(|&r| cell(r))
            .collect();
        // Columns that are constant within a window only need one entry per window.
        let steps = self.table.rows_per_window;
        let windowed = (steps > 1).then(|| sum_windows::<W, T>(rows, &cells, steps));
        let (window_rows, window_cells) = windowed
            .as_ref()
            .map_or((rows, &cells), |(r, c)| (&r[..], c));

        let mut siblings = parent.map(|p| self.by_column(p).into_iter());
        let mut columns: Vec<_> = (self.cols.iter().zip(self.by_column(hist)).enumerate())
            .map(|(c, (&col, own))| Scanned {
                col: c,
                slot: self.table.slot(col),
                own,
                sibling: siblings.as_mut().and_then(Iterator::next),
            })
            .collect();
        let groups: Vec<_> = columns
            .chunk_by_mut(|a, b| a.slot.anchor == b.slot.anchor)
            .flat_map(|same| groups_of(same))
            .collect();
        let min_len = (16384 / GROUP / (rows.len() + 512)).max(1);
        groups
            .into_par_iter()
            .with_min_len(min_len)
            .map(|group| {
                let (rows, cells) = if self.cols[group[0].col].per_window() {
                    (window_rows, window_cells)
                } else {
                    (rows, &cells)
                };
                let slots: Vec<Slot> = group.iter().map(|c| c.slot).collect();
                <T as Acc<W>>::with_hists(group, |hists| {
                    self.table.fill_group::<W, T>(&slots, hists, rows, cells)
                });
                let mut found = [None; 2];
                for Scanned {
                    col, own, sibling, ..
                } in group
                {
                    let best = |draw: &Option<Draw>, cells: &[Cell<W>]| {
                        let draw = draw.as_ref()?;
                        self.best_threshold(*col, cells, draw)
                    };
                    found[0] = better(found[0], best(&draws[0], own));
                    if let Some(sibling) = sibling {
                        sibling
                            .iter_mut()
                            .zip(&**own)
                            .for_each(|(p, s)| *p = p.minus(s));
                        found[1] = better(found[1], best(&draws[1], sibling));
                    }
                }
                found
            })
            .reduce(
                || [None; 2],
                |a, b| [better(a[0], b[0]), better(a[1], b[1])],
            )
    }

    fn by_column<'h>(&self, mut hist: &'h mut [Cell<W>]) -> Vec<&'h mut [Cell<W>]> {
        let split = |&n: &usize| hist.split_off_mut(..n).unwrap();
        self.n_bins.iter().map(split).collect()
    }

    fn column<'h>(&self, hist: &'h [Cell<W>], col: usize) -> &'h [Cell<W>] {
        let start: usize = self.n_bins[..col].iter().sum();
        &hist[start..][..self.n_bins[col]]
    }

    /// Whether both sides of a split are large enough.
    fn allowed(&self, left: &Cell<W>, right: &Cell<W>) -> bool {
        let min_n = self.params.min_samples_leaf.max(1) as f64;
        let min_h = self.params.min_leaf_weight;
        let ok = |c: &Cell<W>| c.n >= min_n && c.h > 0.0 && c.h >= min_h;
        ok(left) && ok(right)
    }

    /// Whether moving from the lower to the higher values of a column moves the average forecast
    /// against its constraint.
    fn against(&self, col: usize, lower: &Cell<W>, higher: &Cell<W>) -> bool {
        let sign = self.signs[col] as f64;
        let average = |c: &Cell<W>| {
            let g: f64 = c.g.iter().zip(self.average).map(|(g, a)| g * a).sum();
            -g / (c.h + self.params.lambda_l2)
        };
        sign != 0.0
            && higher.n > 0.0
            && higher.h > 0.0
            && sign * (average(higher) - average(lower)) < 0.0
    }

    fn score(&self, cell: &Cell<W>) -> f64 {
        cell.score(self.l1, self.params.lambda_l2)
    }

    /// Splits are compared on the root of the score they reach, on which gradients without any
    /// pattern scatter equally much whatever their number.
    fn key(&self, gain: f64, parent: f64, noise: f64, rng: &mut Rng) -> f64 {
        match noise > 0.0 {
            true => (parent + gain).max(0.0).sqrt() + noise * rng.normal(),
            false => gain,
        }
    }

    /// The gain of splitting into `left` and `right`, or NaN if they are too small.
    #[inline(always)]
    fn gain_of(&self, left: &Cell<W>, right: &Cell<W>, parent: f64) -> f64 {
        match self.allowed(left, right) {
            true => self.score(left) + self.score(right) - parent,
            false => f64::NAN,
        }
    }

    fn best_threshold(&self, col: usize, cells: &[Cell<W>], draw: &Draw) -> Option<Split> {
        if draw.allowed.get(col) == Some(&false) {
            return None;
        }
        let mut rng = Rng::new(draw.seed.wrapping_add(col as u64 + 1));
        let min_n = self.params.min_samples_leaf.max(1) as f64;
        let missing = cells[0];
        let present = cells[1..].iter().fold(Cell::ZERO, |a, c| a.plus(c));
        let parent = self.score(&present.plus(&missing));

        let mut best: Option<Split> = None;
        let mut consider = |gain: f64, threshold: u8, missing_left: bool| {
            if gain <= self.params.min_split_gain || gain.is_nan() {
                return;
            }
            let key = self.key(gain, parent, draw.noise, &mut rng);
            if best.is_none_or(|b| key > b.key) {
                best = Some(Split {
                    gain,
                    key,
                    col,
                    threshold,
                    missing_left,
                });
            }
        };
        // The gains of a whole batch before any of them is compared, so that the divisions do not
        // wait for the unpredictable comparisons.
        let mut weigh = |lefts: &Lefts<W>| {
            let mut gains = [[f64::NAN; 2]; BATCH];
            for (i, gains) in gains[..lefts.len].iter_mut().enumerate() {
                let left = lefts.cell[i];
                let right = present.minus(&left);
                *gains = match missing.n > 0.0 {
                    true => [
                        self.gain_of(&left.plus(&missing), &right, parent),
                        self.gain_of(&left, &right.plus(&missing), parent),
                    ],
                    false => [self.gain_of(&left, &right, parent), f64::NAN],
                };
            }
            for (i, &[first, second]) in gains[..lefts.len].iter().enumerate() {
                let threshold = lefts.threshold[i];
                if missing.n > 0.0 {
                    consider(first, threshold, true);
                    consider(second, threshold, false);
                } else {
                    // Nothing missing here in training: send later gaps to the larger side.
                    consider(
                        first,
                        threshold,
                        lefts.cell[i].n >= present.n - lefts.cell[i].n,
                    );
                }
            }
        };

        let mut lefts = Lefts::new();
        let mut left = Cell::ZERO;
        for (b, cell) in cells.iter().enumerate().skip(1) {
            if cell.n == 0.0 {
                continue; // Same partition as the previous threshold.
            }
            left.add(cell);
            if left.n + missing.n < min_n {
                continue;
            }
            if present.n - left.n + missing.n < min_n {
                break;
            }
            if !self.against(col, &left, &present.minus(&left)) {
                lefts.push(b as u8, &left);
                if lefts.len == BATCH {
                    weigh(&lefts);
                    lefts.len = 0;
                }
            }
        }
        weigh(&lefts);
        best.map(|b| Split {
            threshold: middle_of_gap(cells, b.threshold),
            ..b
        })
    }

    /// What a leaf gains from `split`, or `None` if it has to stay whole.
    fn gain(&self, split: Split, cells: &[Cell<W>]) -> Option<f64> {
        let sum = |cells: &[Cell<W>]| cells.iter().fold(Cell::ZERO, |a, c| a.plus(c));
        let (lower, higher) = cells[1..].split_at(split.threshold as usize);
        let (lower, higher, missing) = (sum(lower), sum(higher), cells[0]);
        let (left, right) = match split.missing_left {
            true => (lower.plus(&missing), higher),
            false => (lower, higher.plus(&missing)),
        };
        let ok = self.allowed(&left, &right) && !self.against(split.col, &lower, &higher);
        ok.then(|| self.score(&left) + self.score(&right) - self.score(&left.plus(&right)))
    }

    /// Like `best_threshold`, for one column of several leaves.
    fn best_common_threshold(
        &self,
        col: usize,
        leaves: &[&[Cell<W>]],
        draw: &Draw,
    ) -> Option<Split> {
        let n_bins = self.n_bins[col];
        // All leaves together, which tells the thresholds that make a difference.
        let mut all = vec![Cell::ZERO; n_bins];
        // Per threshold the gain with missing values on the right and on the left.
        let mut gains = vec![[0.0; 2]; n_bins];
        let mut parents = 0.0;
        for cells in leaves {
            let missing = cells[0];
            let present = cells[1..].iter().fold(Cell::ZERO, |a, c| a.plus(c));
            let parent = self.score(&present.plus(&missing));
            parents += parent;
            all.iter_mut().zip(*cells).for_each(|(a, c)| a.add(c));
            let (mut left, mut own) = (Cell::ZERO, [0.0; 2]);
            for (b, cell) in cells.iter().enumerate().skip(1) {
                if cell.n > 0.0 {
                    left.add(cell);
                    let right = present.minus(&left);
                    let ok = !self.against(col, &left, &right);
                    let gain =
                        |left: Cell<W>, right: Cell<W>| match ok && self.allowed(&left, &right) {
                            true => self.score(&left) + self.score(&right) - parent,
                            false => 0.0,
                        };
                    own = [
                        gain(left, right.plus(&missing)),
                        gain(left.plus(&missing), right),
                    ];
                }
                (0..2).for_each(|side| gains[b][side] += own[side]);
            }
        }
        let total: f64 = all[1..].iter().map(|c| c.n).sum();
        let mut rng = Rng::new(draw.seed.wrapping_add(col as u64 + 1));
        let mut best: Option<Split> = None;
        let mut seen = 0.0;
        let missing = all[0].n > 0.0;
        for (b, cell) in all.iter().enumerate().skip(1) {
            if cell.n == 0.0 {
                continue;
            }
            seen += cell.n;
            let larger = [2.0 * seen >= total];
            let sides: &[bool] = if missing { &[true, false] } else { &larger };
            for &missing_left in sides {
                let gain = gains[b][usize::from(missing_left)];
                if gain <= self.params.min_split_gain || gain.is_nan() {
                    continue;
                }
                let key = self.key(gain, parents, draw.noise, &mut rng);
                if best.is_none_or(|b| key > b.key) {
                    best = Some(Split {
                        gain,
                        key,
                        col,
                        threshold: b as u8,
                        missing_left,
                    });
                }
            }
        }
        best.map(|b| Split {
            threshold: middle_of_gap(&all, b.threshold),
            ..b
        })
    }
}

/// Rows that one thread handles at a time. Fewer are not worth sharing.
const PIECE: usize = 16_384;

/// Moves the rows that go left before the others, both in their old order, and returns how many
/// there are.
fn split_rows(rows: &mut [u32], goes_left: impl Fn(u32) -> bool + Sync) -> usize {
    let split = |rows: &mut [u32]| {
        let mut right = vec![0; rows.len()];
        let mut n = 0;
        for k in 0..rows.len() {
            // Written to both sides, of which only one moves on: which one is hard to predict.
            let r = rows[k];
            (rows[n], right[k - n]) = (r, r);
            n += usize::from(goes_left(r));
        }
        let rest = rows.len() - n;
        rows[n..].copy_from_slice(&right[..rest]);
        n
    };
    if rows.len() <= PIECE {
        return split(rows);
    }
    let lefts: Vec<usize> = rows.par_chunks_mut(PIECE).map(split).collect();
    let pieces = rows.to_vec();
    let halves = pieces
        .chunks(PIECE)
        .zip(&lefts)
        .map(|(p, &n)| p.split_at(n));
    let (left, right): (Vec<_>, Vec<_>) = halves.unzip();
    let mut free = rows;
    let mut moves = vec![];
    for from in left.into_iter().chain(right) {
        moves.push((free.split_off_mut(..from.len()).unwrap(), from));
    }
    moves
        .into_par_iter()
        .for_each(|(to, from)| to.copy_from_slice(from));
    lefts.iter().sum()
}

/// Sums the cells of consecutive rows that belong to the same window of `steps` rows. Returns the
/// first row of every window, and its sum.
fn sum_windows<const W: usize, T: Acc<W>>(
    rows: &[u32],
    cells: &[T],
    steps: usize,
) -> (Vec<u32>, Vec<T>) {
    let window = |k: usize| rows[k] / steps as u32;
    let sum = |range: Range<usize>| {
        let mut out: (Vec<u32>, Vec<T>) = (vec![], vec![]);
        let mut current = u32::MAX;
        for k in range {
            if window(k) == current {
                out.1.last_mut().unwrap().add(&cells[k]);
            } else {
                current = window(k);
                out.0.push(rows[k]);
                out.1.push(cells[k]);
            }
        }
        out
    };
    // A piece starts with a window, so that each is added up in one piece and in order.
    let mut starts = vec![0];
    for k in (PIECE..rows.len()).step_by(PIECE) {
        let next = (k..rows.len()).find(|&k| window(k) != window(k - 1));
        starts.extend(next.filter(|next| starts.last() != Some(next)));
    }
    starts.push(rows.len());
    if starts.len() == 2 {
        return sum(0..rows.len());
    }
    let parts: Vec<_> = (starts.par_windows(2).map(|s| sum(s[0]..s[1]))).collect();
    let mut out: (Vec<u32>, Vec<T>) = (vec![], vec![]);
    for (firsts, sums) in parts {
        out.0.extend(firsts);
        out.1.extend(sums);
    }
    out
}

/// Moves a threshold from its last occupied bin halfway towards the next occupied one, so that
/// values this leaf never saw join the closer side. All present values stay together if there
/// is no next one, i.e. if only missing values went the other way.
fn middle_of_gap<const W: usize>(cells: &[Cell<W>], threshold: u8) -> u8 {
    let from = threshold as usize;
    match cells[from + 1..].iter().position(|c| c.n > 0.0) {
        Some(empty) => (from + empty / 2) as u8,
        None => (cells.len() - 1) as u8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row counts around the size of a piece.
    const COUNTS: [usize; 7] = [0, 1, 100, PIECE, PIECE + 1, 3 * PIECE, 100_000];

    #[test]
    fn rows_split_in_pieces_keep_their_order() {
        type Side = fn(u32) -> bool;
        let sides: [Side; 4] = [|r| r % 3 == 0, |r| r < 50_000, |_| true, |_| false];
        for n in COUNTS {
            for goes_left in sides {
                let mut rows: Vec<u32> = (0..n as u32).map(|r| 2 * r).collect();
                let (mut want, right): (Vec<_>, Vec<_>) =
                    rows.iter().copied().partition(|&r| goes_left(r));
                let left = want.len();
                want.extend(right);
                assert_eq!(split_rows(&mut rows, goes_left), left);
                assert_eq!(rows, want);
            }
        }
    }

    #[test]
    fn the_place_of_every_bin_follows_from_three_numbers() {
        let windows = |length: usize, stride: usize| {
            Windows::new(vec![0.0; 4 * stride + length], 1, 5, length, stride).unwrap()
        };
        for (x_stride, stride, seasons, rows_per_window) in [
            (1, 1, vec![], 1),
            (3, 7, vec![], 1),
            (2, 1, vec![1, 3, 24], 10),
            (24, 10, vec![7, 12], 10),
        ] {
            let (x, future) = (windows(30, x_stride), windows(10, stride));
            let layout = Layout {
                x: &x,
                future: Some(&future),
                horizon: 10,
                rows_per_window,
                seasons: &seasons,
                neighbors: (2, 1),
                outputs: 2,
            };
            let bins = |w: &Windows| vec![Some((vec![0; w.n_rows()], vec![]))];
            let table = Table::new(layout, bins(&x), bins(&future));
            let mut cols = vec![
                Column::Past { channel: 0, lag: 0 },
                Column::Past {
                    channel: 0,
                    lag: 29,
                },
                Column::Future {
                    feature: 0,
                    step: 4,
                },
                Column::FutureAligned { feature: 0 },
                Column::Step,
            ];
            cols.extend(
                [(0, -2), (1, 1)].map(|(output, offset)| Column::Forecast { output, offset }),
            );
            cols.extend(seasons.iter().map(|&s| Column::Seasonal {
                channel: 0,
                season: s as u32,
            }));
            for col in cols {
                let (first, stride, period) = table.line(col);
                for row in 0..table.n_rows() {
                    let (i, h) = (row / rows_per_window, row % rows_per_window);
                    let got = first + i * stride + h % period;
                    assert_eq!(got, table.position(table.slot(col), row), "{col:?}, {row}");
                }
            }
        }
    }

    #[test]
    fn a_window_is_summed_whole_wherever_pieces_end() {
        for (n, steps) in COUNTS.into_iter().zip([1, 5, 7, 24, 24, 7, 40_000]) {
            // Some rows are missing, so that windows differ in size.
            let rows: Vec<u32> = (0..2 * n as u32).filter(|r| r % 5 < 3).take(n).collect();
            let cell = |&r: &u32| Cell {
                g: [f64::from(r).sqrt(), -0.1],
                h: 0.1,
                n: 1.0,
            };
            let cells: Vec<Cell<2>> = rows.iter().map(cell).collect();
            let (firsts, sums) = sum_windows::<2, _>(&rows, &cells, steps);
            let windows: Vec<&[u32]> = rows
                .chunk_by(|a, b| a / steps as u32 == b / steps as u32)
                .collect();
            assert_eq!(firsts, windows.iter().map(|w| w[0]).collect::<Vec<_>>());
            assert_eq!(sums.len(), windows.len());
            for (sum, window) in sums.iter().zip(windows) {
                let want = window[1..]
                    .iter()
                    .fold(cell(&window[0]), |a, r| a.plus(&cell(r)));
                assert_eq!((sum.g, sum.h, sum.n), (want.g, want.h, want.n));
            }
        }
    }
}

#[cfg(test)]
mod part_tests {
    use super::*;

    const LENGTH: usize = 30;
    const HORIZON: usize = 24;
    const OUTPUTS: usize = 2;

    /// A table to take parts of, and the columns it can be asked for.
    struct Case {
        table: Table,
        cols: Vec<Column>,
        n: usize,
        x_stride: usize,
        future_stride: Option<usize>,
        rows_per_window: usize,
        neighbors: (usize, usize),
        raw: bool,
    }

    /// Channels with a bin and a value of their own at every position, so that a wrong one shows.
    fn channels(rows: usize, first: usize, raw: bool) -> Vec<Option<Binned>> {
        let one = |c: usize| {
            let bins = (0..rows).map(|p| ((7 * p + 13 * c) % 251) as u8).collect();
            let values = (0..if raw { rows } else { 0 })
                .map(|p| (100_000 * c + p) as f32)
                .collect();
            Some((bins, values))
        };
        // The middle one is not binned.
        vec![one(first), None, one(first + 1)]
    }

    fn cases() -> Vec<Case> {
        let mut cases = vec![];
        let strides = [
            (1, Some(1)),
            (24, Some(24)),
            (LENGTH, Some(HORIZON)),
            (3, Some(7)),
            (1, None),
            (24, None),
            (LENGTH, None),
        ];
        for (x_stride, future_stride) in strides {
            for n in [1, 9] {
                for rows_per_window in [1, HORIZON] {
                    for (seasons, neighbors, raw) in [
                        (vec![], (0, 0), false),
                        (vec![1, 3, 24], (0, 0), true),
                        (vec![], (2, 1), true),
                        (vec![7, 24], (2, 1), false),
                    ] {
                        let windows = |length: usize, stride: usize| {
                            let rows = (n - 1) * stride + length;
                            Windows::new(vec![0.0; rows], 1, n, length, stride).unwrap()
                        };
                        let x = windows(LENGTH, x_stride);
                        let future = future_stride.map(|s| windows(HORIZON, s));
                        let layout = Layout {
                            x: &x,
                            future: future.as_ref(),
                            horizon: HORIZON,
                            rows_per_window,
                            seasons: &seasons,
                            neighbors,
                            outputs: OUTPUTS,
                        };
                        let past = channels(x.n_rows(), 0, raw);
                        let ahead = future
                            .as_ref()
                            .map_or(vec![], |f| channels(f.n_rows(), 2, raw));
                        let mut table = Table::new(layout, past, ahead);
                        // Training fills these; here every byte of the blocks differs from its neighbours.
                        if let Some(start) = table.forecasts.as_ref().map(|f| f.start) {
                            for (k, b) in table.bins[start..].iter_mut().enumerate() {
                                *b = (k % 251) as u8;
                            }
                        }

                        let mut cols = vec![Column::Step];
                        for channel in [0, 2] {
                            for lag in [0, 1, LENGTH as u32 - 1] {
                                cols.push(Column::Past { channel, lag });
                            }
                            cols.extend(seasons.iter().map(|&s| Column::Seasonal {
                                channel,
                                season: s as u32,
                            }));
                            if future.is_some() {
                                cols.push(Column::FutureAligned { feature: channel });
                                for step in [0, 5, HORIZON as u32 - 1] {
                                    cols.push(Column::Future {
                                        feature: channel,
                                        step,
                                    });
                                }
                            }
                        }
                        if neighbors != (0, 0) {
                            for output in 0..OUTPUTS as u32 {
                                for offset in [-2, -1, 0, 1] {
                                    cols.push(Column::Forecast { output, offset });
                                }
                            }
                        }
                        cases.push(Case {
                            table,
                            cols,
                            n,
                            x_stride,
                            future_stride,
                            rows_per_window,
                            neighbors,
                            raw,
                        });
                    }
                }
            }
        }
        cases
    }

    /// Parts at the start, middle and end, of one window and of all.
    fn parts(n: usize) -> Vec<Range<usize>> {
        if n == 1 {
            return std::iter::once(0..1).collect();
        }
        vec![0..n, 0..3, 3..6, 6..n, 2..4, 0..1, 4..5, n - 1..n]
    }

    impl Case {
        fn name(&self, windows: &Range<usize>) -> String {
            format!(
                "windows {windows:?} of {}, strides {} and {:?}, {} rows per window, neighbours {:?}, raw {}",
                self.n,
                self.x_stride,
                self.future_stride,
                self.rows_per_window,
                self.neighbors,
                self.raw,
            )
        }
    }

    #[test]
    fn a_part_of_a_table_reads_what_the_whole_does() {
        for case in cases() {
            let (table, rows_per_window) = (&case.table, case.rows_per_window);
            for windows in parts(case.n) {
                let name = case.name(&windows);
                let part = table.part(windows.clone());
                assert_eq!(
                    part.table.n_rows(),
                    windows.len() * rows_per_window,
                    "{name}"
                );
                for &col in &case.cols {
                    let (first, stride, period) = part.table.line(col);
                    let slot = table.slot(col);
                    for row in 0..part.table.n_rows() {
                        let (i, h) = (row / rows_per_window, row % rows_per_window);
                        let at = first + i * stride + h % period;
                        let whole = windows.start * rows_per_window + row;
                        assert_eq!(
                            part.bins[at],
                            table.bin(slot, whole),
                            "{col:?}, row {row}, {name}"
                        );
                        // Only channels have values behind their bins.
                        if case.raw && !matches!(col, Column::Step | Column::Forecast { .. }) {
                            assert_eq!(
                                part.raw[at],
                                table.value(slot, whole),
                                "{col:?}, row {row}, {name}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_part_of_a_table_only_holds_its_windows() {
        for case in cases() {
            for windows in parts(case.n) {
                let name = case.name(&windows);
                let part: TablePart = case.table.part(windows.clone());
                let n = windows.len();
                // A table of one window has no stride.
                let span = |stride: usize| if case.n == 1 { 0 } else { (n - 1) * stride };
                // Two binned channels of each kind.
                let past = 2 * (span(case.x_stride) + LENGTH);
                let future = case.future_stride.map_or(0, |s| 2 * (span(s) + HORIZON));
                let forecasts = if case.neighbors == (0, 0) {
                    0
                } else {
                    let padded = case.neighbors.0 + HORIZON + case.neighbors.1;
                    OUTPUTS * padded * n
                };
                assert_eq!(
                    part.bins.len(),
                    past + future + HORIZON + forecasts,
                    "{name}"
                );
                let raw = if case.raw { past + future } else { 0 };
                assert_eq!(part.raw.len(), raw, "{name}");

                assert!(part.table.bins.is_empty(), "{name}");
                assert!(part.table.raw.is_empty(), "{name}");
                assert_eq!(part.table.anchors.len(), case.table.anchors.len(), "{name}");
                for anchor in part.table.anchors.iter() {
                    assert_eq!(anchor.len(), n.min(2) * case.rows_per_window, "{name}");
                }
            }
        }
    }
}
