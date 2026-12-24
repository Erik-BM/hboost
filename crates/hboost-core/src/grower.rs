//! Leaf-wise histogram tree growing over binned, time-indexed inputs.

use crate::binning::Binner;
use crate::data::Windows;
use crate::params::Params;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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
    fn per_window(self) -> bool {
        matches!(self, Column::Past { .. } | Column::Future { .. })
    }
}

/// Binned inputs in one buffer, addressed relative to per-row anchors.
///
/// Every column is an (anchor, offset) pair and its bin for row `r` is
/// `bins[anchors[anchor][r] + offset]`, whatever kind of input it reads.
pub(crate) struct Table {
    bins: Vec<u8>,
    /// Start of each channel in `bins`; `None` when it was not binned.
    past: Vec<Option<usize>>,
    future: Vec<Option<usize>>,
    steps: usize,
    seasons: Vec<u32>,
    anchors: Vec<Vec<u32>>,
    n_rows: usize,
    rows_per_window: usize,
    forecasts: Option<Forecasts>,
    /// The values behind the past and future `bins`, position by position; empty unless leaves
    /// extrapolate.
    pub raw: Vec<f32>,
}

/// Where a table keeps binned forecasts: one block per output, in which each window's steps are
/// padded with missing values so that neighbours beyond the horizon can be read safely.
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
struct Slot {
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
    /// `past` and `future` hold one bin per buffer row for each channel in use.
    pub fn new(l: Layout, past: Vec<Option<Vec<u8>>>, future: Vec<Option<Vec<u8>>>) -> Self {
        let mut bins: Vec<u8> = vec![];
        let mut append = |channels: Vec<Option<Vec<u8>>>| -> Vec<Option<usize>> {
            let mut one = |c: Vec<u8>| {
                bins.extend_from_slice(&c);
                bins.len() - c.len()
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
            raw: vec![],
            bins,
            past,
            future,
            steps,
            seasons: l.seasons.iter().map(|&s| s as u32).collect(),
            anchors,
            n_rows,
            rows_per_window: l.rows_per_window,
        }
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows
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

    fn slot(&self, col: Column) -> Slot {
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

    /// Calls `f(k, bin)` for the `k`-th entry of `rows`.
    #[inline]
    fn visit(&self, slot: Slot, rows: &[u32], mut f: impl FnMut(usize, u8)) {
        let (bins, anchor) = (&self.bins[..], &self.anchors[slot.anchor as usize][..]);
        for (k, &r) in rows.iter().enumerate() {
            f(
                k,
                bins[(anchor[r as usize] as usize).wrapping_add(slot.offset)],
            );
        }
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
                for (a, all) in anchors.iter_mut().zip(&self.anchors) {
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
    fn goes_left(&self, bin: u8) -> bool {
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
    g: [f64; W],
    h: f64,
    n: f64,
}

impl<const W: usize> Cell<W> {
    const ZERO: Self = Self {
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

    #[inline]
    fn score(&self, lambda: f64) -> f64 {
        self.g.iter().map(|g| g * g).sum::<f64>() / (self.h + lambda)
    }
}

#[derive(Clone, Copy)]
struct Split {
    gain: f64,
    col: usize,
    threshold: u8,
    missing_left: bool,
}

struct Leaf<const W: usize> {
    start: usize,
    end: usize,
    depth: usize,
    /// Node and side that point at this leaf.
    parent: Option<(usize, bool)>,
    hist: Vec<Cell<W>>,
    split: Option<Split>,
}

fn link(nodes: &mut [Node], (node, is_left): (usize, bool)) -> &mut i32 {
    if is_left {
        &mut nodes[node].left
    } else {
        &mut nodes[node].right
    }
}

/// Ties go to the earlier column so that results do not depend on scheduling.
fn better(a: Option<Split>, b: Option<Split>) -> Option<Split> {
    match (a, b) {
        (Some(a), Some(b)) if b.gain > a.gain || (b.gain == a.gain && b.col < a.col) => Some(b),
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
}

impl<const W: usize> Grower<'_, W> {
    /// `pool` recycles histogram buffers between trees.
    pub fn grow(&self, mut rows: Vec<u32>, pool: &mut Vec<Vec<Cell<W>>>) -> Grown {
        let max_leaves = self.params.max_leaves;
        let size = self.n_bins.iter().sum();
        let mut nodes: Vec<Node> = vec![];
        let mut root = Leaf {
            start: 0,
            end: rows.len(),
            depth: 0,
            parent: None,
            hist: vec![],
            split: None,
        };
        if self.splittable(&root) {
            root.hist = pool.pop().unwrap_or_default();
            root.hist.resize(size, Cell::ZERO);
            root.split = self.scan(&rows, &mut root.hist, None, [true, false])[0];
        }
        let mut leaves = vec![root];

        while leaves.len() < max_leaves {
            let best = (0..leaves.len())
                .filter_map(|i| leaves[i].split.map(|s| (i, s)))
                .reduce(|a, b| if b.1.gain > a.1.gain { b } else { a });
            let Some((at, split)) = best else { break };
            let mut parent_hist = std::mem::take(&mut leaves[at].hist);
            let Leaf {
                start,
                end,
                depth,
                parent,
                ..
            } = leaves[at];

            let node = Node {
                col: self.cols[split.col],
                threshold: split.threshold,
                missing_left: split.missing_left,
                left: 0,
                right: 0,
                gain: split.gain,
            };
            let mid = start + self.partition(&node, &mut rows[start..end]);
            let id = nodes.len();
            nodes.push(node);
            if let Some(slot) = parent {
                *link(&mut nodes, slot) = id as i32;
            }

            let child = |start, end, is_left| Leaf {
                start,
                end,
                depth: depth + 1,
                parent: Some((id, is_left)),
                hist: vec![],
                split: None,
            };
            let (mut left, mut right) = (child(start, mid, true), child(mid, end, false));
            let (small, large) = if mid - start <= end - mid {
                (&mut left, &mut right)
            } else {
                (&mut right, &mut left)
            };
            let last = leaves.len() + 1 == max_leaves;
            let wanted = [small, large].map(|leaf| (!last && self.splittable(leaf), leaf));
            let [(want_small, small), (want_large, large)] = wanted;
            if want_small || want_large {
                let mut hist = pool.pop().unwrap_or_default();
                hist.resize(size, Cell::ZERO);
                let rows = &rows[small.start..small.end];
                [small.split, large.split] = self.scan(
                    rows,
                    &mut hist,
                    Some(&mut parent_hist),
                    [want_small, want_large],
                );
                (small.hist, large.hist) = (hist, parent_hist);
            } else {
                pool.push(parent_hist);
            }
            for leaf in [small, large] {
                if leaf.split.is_none() && !leaf.hist.is_empty() {
                    pool.push(std::mem::take(&mut leaf.hist));
                }
            }
            leaves[at] = left;
            leaves.push(right);
        }

        for (i, leaf) in leaves.iter_mut().enumerate() {
            if let Some(slot) = leaf.parent {
                *link(&mut nodes, slot) = !(i as i32);
            }
            if !leaf.hist.is_empty() {
                pool.push(std::mem::take(&mut leaf.hist));
            }
        }
        Grown {
            nodes,
            leaves: leaves
                .iter()
                .map(|l| rows[l.start..l.end].to_vec())
                .collect(),
        }
    }

    fn splittable(&self, leaf: &Leaf<W>) -> bool {
        let depth_ok = self.params.max_depth == 0 || leaf.depth < self.params.max_depth;
        depth_ok && leaf.end - leaf.start >= 2 * self.params.min_samples_leaf.max(1)
    }

    /// Stable partition; returns the size of the left part.
    fn partition(&self, node: &Node, rows: &mut [u32]) -> usize {
        let mut right = Vec::with_capacity(rows.len());
        let mut goes_left = vec![false; rows.len()];
        self.table.visit(self.table.slot(node.col), rows, |k, bin| {
            goes_left[k] = node.goes_left(bin)
        });
        let mut n = 0;
        for (k, left) in goes_left.into_iter().enumerate() {
            if left {
                rows[n] = rows[k];
                n += 1;
            } else {
                right.push(rows[k]);
            }
        }
        rows[n..].copy_from_slice(&right);
        n
    }

    /// Fills `hist` from `rows` and finds the best split of that leaf. Given the parent's
    /// histogram, also turns it into the sibling's and finds the sibling's best split. Doing it
    /// all in one pass over the columns keeps each column's cells in cache.
    fn scan(
        &self,
        rows: &[u32],
        hist: &mut [Cell<W>],
        parent: Option<&mut [Cell<W>]>,
        wanted: [bool; 2],
    ) -> [Option<Split>; 2] {
        // Gather once so that every column reads gradients sequentially.
        let cells: Vec<Cell<W>> = rows
            .iter()
            .map(|&r| Cell {
                g: self.grad[r as usize].map(f64::from),
                h: self.hess[r as usize] as f64,
                n: 1.0,
            })
            .collect();
        // Columns that are constant within a window only need one entry per window.
        let windowed = (self.table.rows_per_window > 1).then(|| self.per_window(rows, &cells));
        let (window_rows, window_cells) = windowed
            .as_ref()
            .map_or((rows, &cells), |(r, c)| (&r[..], c));

        let siblings: Vec<Option<&mut [Cell<W>]>> = match parent {
            Some(p) => self.by_column(p).into_iter().map(Some).collect(),
            None => self.cols.iter().map(|_| None).collect(),
        };
        let min_len = (16384 / (rows.len() + 512)).max(1);
        self.by_column(hist)
            .into_par_iter()
            .zip(siblings)
            .enumerate()
            .with_min_len(min_len)
            .map(|(c, (own, sibling))| {
                let col = self.cols[c];
                let (rows, cells) = if col.per_window() {
                    (window_rows, window_cells)
                } else {
                    (rows, &cells)
                };
                own.fill(Cell::ZERO);
                self.table.visit(self.table.slot(col), rows, |k, bin| {
                    own[bin as usize].add(&cells[k])
                });
                let first = if wanted[0] {
                    self.best_threshold(c, own)
                } else {
                    None
                };
                let second = sibling.and_then(|sibling| {
                    sibling
                        .iter_mut()
                        .zip(&*own)
                        .for_each(|(p, s)| *p = p.minus(s));
                    if wanted[1] {
                        self.best_threshold(c, sibling)
                    } else {
                        None
                    }
                });
                [first, second]
            })
            .reduce(
                || [None; 2],
                |a, b| [better(a[0], b[0]), better(a[1], b[1])],
            )
    }

    /// Sums the cells of consecutive rows that belong to the same window.
    fn per_window(&self, rows: &[u32], cells: &[Cell<W>]) -> (Vec<u32>, Vec<Cell<W>>) {
        let mut out: (Vec<u32>, Vec<Cell<W>>) = (vec![], vec![]);
        let mut current = u32::MAX;
        for (&r, cell) in rows.iter().zip(cells) {
            let window = r / self.table.rows_per_window as u32;
            if window == current {
                out.1.last_mut().unwrap().add(cell);
            } else {
                current = window;
                out.0.push(r);
                out.1.push(*cell);
            }
        }
        out
    }

    fn by_column<'h>(&self, mut hist: &'h mut [Cell<W>]) -> Vec<&'h mut [Cell<W>]> {
        let split = |&n: &usize| hist.split_off_mut(..n).unwrap();
        self.n_bins.iter().map(split).collect()
    }

    fn best_threshold(&self, col: usize, cells: &[Cell<W>]) -> Option<Split> {
        let lambda = self.params.lambda_l2;
        let min_n = self.params.min_samples_leaf.max(1) as f64;
        let sign = self.signs[col] as f64;
        let average = |c: &Cell<W>| {
            let g: f64 = c.g.iter().zip(self.average).map(|(g, a)| g * a).sum();
            -g / (c.h + lambda)
        };
        let missing = cells[0];
        let present = cells[1..].iter().fold(Cell::ZERO, |a, c| a.plus(c));
        let parent = present.plus(&missing).score(lambda);
        let mut best: Option<Split> = None;
        let mut consider = |left: Cell<W>, right: Cell<W>, threshold: usize, missing_left: bool| {
            if left.n < min_n || right.n < min_n || left.h <= 0.0 || right.h <= 0.0 {
                return;
            }
            let gain = left.score(lambda) + right.score(lambda) - parent;
            if gain > self.params.min_split_gain && best.is_none_or(|b| gain > b.gain) {
                best = Some(Split {
                    gain,
                    col,
                    threshold: threshold as u8,
                    missing_left,
                });
            }
        };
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
            let right = present.minus(&left);
            if sign != 0.0
                && right.n > 0.0
                && right.h > 0.0
                && sign * (average(&right) - average(&left)) < 0.0
            {
                continue;
            }
            if missing.n > 0.0 {
                consider(left.plus(&missing), right, b, true);
                consider(left, right.plus(&missing), b, false);
            } else {
                // Nothing missing here in training: send later gaps to the larger side.
                consider(left, right, b, left.n >= right.n);
            }
        }
        best.map(|b| Split {
            threshold: middle_of_gap(cells, b.threshold),
            ..b
        })
    }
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
