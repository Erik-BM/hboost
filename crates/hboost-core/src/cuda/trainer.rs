//! Whole boosting rounds on the GPU, over the parts of the rows. The first part is the lead, which searches
//! the splits. Work is started on all parts before any is waited for, so that they do it at the same time.

use super::device::{address, bound, connect, download, failed, scale, CHUNK};
use super::leaves::fit_leaves;
use super::train::{question, Found, Held, Hist, Part};
use super::{Gpus, Start, Tuning};
use crate::binning::Binner;
use crate::booster::Model;
use crate::grower::{Draw, Grower, Node, Place, Split, Table, Tree};
use crate::leaves::LeafFit;
use crate::sampling;
use cudarc::driver::{CudaSlice, DeviceRepr, DriverError};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

pub(crate) struct Trainer {
    /// In the order of their windows.
    parts: Vec<Part>,
    /// What the loss is divided by.
    total: f64,
    /// The rows that the last tree of every model started with. A part only gets new ones if they change.
    rows: Vec<Arc<Vec<u32>>>,
    /// The first thing that went wrong, after which nothing is done any more.
    error: Option<String>,
}

/// Waits for what every part launched, in the order of the parts, and frees each in its context. A part that
/// launched nothing gives no numbers.
fn wait<T: DeviceRepr>(
    parts: &[Part],
    launched: Vec<Result<Option<CudaSlice<T>>, DriverError>>,
) -> Result<Vec<Vec<T>>, DriverError> {
    let done: Vec<Result<Vec<T>, DriverError>> = (parts.iter().zip(launched))
        .map(|(part, out)| {
            let Some(out) = out? else {
                return Ok(vec![]);
            };
            let numbers = download(&part.stream, &out);
            bound(&part.stream, out);
            numbers
        })
        .collect();
    done.into_iter().collect()
}

impl Trainer {
    pub fn new(start: Start, tuning: Tuning) -> Result<Self, String> {
        if tuning.gpus != Gpus::These(1) {
            return Err("training on several GPUs is not there yet".into());
        }
        let mut kept = start.kept.lock();
        let held = match kept.take() {
            Some(held) => held,
            None => Held::new(connect()?).map_err(failed)?,
        };
        let held = kept.insert(held);
        let n_windows = start.table.n_rows() / start.targets.steps;
        let part = Part::new(held, &start, 0..n_windows, tuning).map_err(failed)?;
        Ok(Self {
            parts: vec![part],
            total: start.total,
            rows: vec![Arc::default(); start.folds + 1],
            error: None,
        })
    }

    /// Why the GPU stopped working, if it did.
    pub fn error(&self) -> Option<String> {
        self.error.clone()
    }

    /// Does `work`, unless something went wrong before. None if anything did.
    fn attempt<T>(&mut self, work: impl FnOnce(&mut Self) -> Result<T, String>) -> Option<T> {
        if self.error.is_some() {
            return None;
        }
        work(self).map_err(|e| self.error = Some(e)).ok()
    }

    /// The nodes of the tree that `tree` grows from `rows` with these random choices, what its leaves hold
    /// and the weights of their rows. It corrects the forecasts of model `of`: 0 is the one that is wanted,
    /// and the others are those without a fold.
    pub fn fit_tree<const W: usize>(
        &mut self,
        model: &Model,
        tree: &Grower<W>,
        draw: &sampling::Draw<W>,
        of: usize,
        rows: Arc<Vec<u32>>,
    ) -> Option<(Vec<Node>, Vec<LeafFit>, Vec<f64>)> {
        let n_rows = rows.len();
        self.attempt(|t| t.begin_tree(tree, draw, of, rows))?;
        let mut place = OnGpu {
            trainer: self,
            n_rows,
        };
        let (nodes, leaves) = tree.grow_in(&mut place);
        self.parts[0].end_speculation();
        let fitted = self.attempt(|t| match n_rows {
            0 => Ok((vec![(vec![0.0; t.parts[0].dims], None)], vec![0.0])),
            // The only part has all rows of every leaf.
            _ => {
                let leaves = std::slice::from_ref(&leaves);
                fit_leaves(
                    &mut t.parts,
                    model,
                    tree.table,
                    draw.stage,
                    of,
                    &nodes,
                    leaves,
                )
            }
        });
        let (fits, weights) = fitted?;
        Some((nodes, fits, weights))
    }

    /// Computes the gradients.
    fn begin_tree<const W: usize>(
        &mut self,
        tree: &Grower<W>,
        draw: &sampling::Draw<W>,
        of: usize,
        rows: Arc<Vec<u32>>,
    ) -> Result<(), String> {
        let n_rows = rows.len();
        let last = &self.rows[of];
        let changed = n_rows > 0 && !Arc::ptr_eq(last, &rows) && **last != *rows;
        let measured: Vec<_> = (self.parts.iter_mut())
            .map(|part| {
                // The rows are in ascending order.
                let first = part.first_window * part.steps;
                let start = rows.partition_point(|&r| (r as usize) < first);
                let end = rows.partition_point(|&r| (r as usize) < first + part.n);
                let own = changed.then(|| match first {
                    0 => Cow::Borrowed(&rows[start..end]),
                    _ => rows[start..end].iter().map(|&r| r - first as u32).collect(),
                });
                part.gradients(tree, draw, of, own.as_deref(), end - start)
            })
            .collect();
        let measured = wait(&self.parts, measured).map_err(failed)?;
        if n_rows == 0 {
            self.parts[0].spread = 0.0;
            return Ok(());
        }
        self.rows[of] = rows;

        let mut all = [0.0; 19];
        for block in measured.iter().flat_map(|m| m.chunks_exact(W + 3)) {
            for (k, (all, &block)) in all.iter_mut().zip(block).enumerate() {
                *all = if k <= W {
                    f64::max(*all, block)
                } else {
                    *all + block
                };
            }
        }
        if !all.iter().all(|v| v.is_finite()) {
            return Err("gradients and weights must be finite to train on a GPU".into());
        }
        self.parts[0].spread = (all[W + 2] / all[W + 1].max(f64::MIN_POSITIVE)).sqrt();
        // Weights of at most one that add up to the number of rows are all one, so the count is the weight.
        let unit_weight = (all[W] == 1.0 && all[W + 1] == n_rows as f64) as u32;

        // The sums over a block have 32 bits.
        let limit = ((1 << 31) / CHUNK - 1) as f64;
        let mut scales = [1.0; 18];
        for (k, scales) in scales[..W + 2].iter_mut().enumerate() {
            *scales = scale(if k <= W { all[k] } else { 1.0 }, limit);
        }
        (self.parts.iter_mut())
            .try_for_each(|part| part.quantize(tree, scales, unit_weight))
            .map_err(failed)
    }

    /// Adds a tree of this stage to the forecasts of model `of`.
    pub fn add_tree(&mut self, table: &Table, tree: &Tree, stage: usize, of: usize) {
        self.attempt(|t| {
            (t.parts.iter_mut())
                .try_for_each(|part| part.add(table, tree, stage, of))
                .map_err(failed)
        });
    }

    /// Weighted mean loss over observed targets, NaN if something went wrong.
    pub fn loss(&mut self) -> f64 {
        let sum = self.attempt(|t| {
            let started = t.parts.iter_mut().map(|p| p.losses().map(Some)).collect();
            let sums = wait(&t.parts, started).map_err(failed)?;
            Ok(sums.into_iter().flatten().sum::<f64>())
        });
        sum.map_or(f64::NAN, |sum| sum / self.total)
    }

    /// The forecasts of these rows by models that never saw their targets; None if something went wrong.
    pub fn sample_forecasts(&mut self, rows: &[usize]) -> Option<Vec<f32>> {
        self.attempt(|t| t.read_forecasts(rows).map_err(failed))
    }

    fn read_forecasts(&mut self, rows: &[usize]) -> Result<Vec<f32>, DriverError> {
        // Where in `rows` those of every part are, as they come in any order.
        let places: Vec<Vec<usize>> = (self.parts.iter())
            .map(|part| {
                let first = part.first_window * part.steps;
                let mine = first..first + part.n;
                (0..rows.len())
                    .filter(|&i| mine.contains(&rows[i]))
                    .collect()
            })
            .collect();
        let started = (self.parts.iter_mut().zip(&places))
            .map(|(part, places)| {
                if places.is_empty() {
                    return Ok(None);
                }
                let first = part.first_window * part.steps;
                let own: Vec<u32> = places.iter().map(|&i| (rows[i] - first) as u32).collect();
                part.read_forecasts(&own).map(Some)
            })
            .collect();
        let found = wait(&self.parts, started)?;
        let width = self.parts[0].row_outputs;
        let mut out = vec![0.0; rows.len() * width];
        for (places, found) in places.iter().zip(found) {
            for (&at, values) in places.iter().zip(found.chunks_exact(width)) {
                out[at * width..][..width].copy_from_slice(values);
            }
        }
        Ok(out)
    }

    /// Makes the forecasts of those models the ones that `Column::Forecast` reads, with these bins.
    pub fn set_forecasts(&mut self, binners: &[Binner]) {
        self.attempt(|t| {
            (t.parts.iter_mut())
                .try_for_each(|part| part.bin_forecasts(binners))
                .map_err(failed)
        });
    }
}

/// The rows of one tree, on the only part.
struct OnGpu<'a> {
    trainer: &'a mut Trainer,
    n_rows: usize,
}

impl<const W: usize> Place<W> for OnGpu<'_> {
    type Hist = Hist;

    fn n_rows(&self) -> usize {
        self.n_rows
    }

    fn spread(&mut self) -> f64 {
        self.trainer.parts[0].spread
    }

    fn root(&mut self, _: &Grower<W>, draw: Option<Draw>) -> (Hist, Option<Split>) {
        let rows = 0..self.n_rows;
        let done = self.trainer.attempt(|t| {
            let t = &mut t.parts[0];
            let from = address(&t.rows.slice(rows.clone()), &t.stream);
            let sums = t.histogram(rows, from).map_err(failed)?;
            let found = match draw {
                Some(_) => t.search(&sums, None, &[draw, None]).map_err(failed)?[0],
                None => None,
            };
            Ok((sums, found))
        });
        let (sums, found) = done.map_or((None, None), |(sums, found)| (Some(sums), found));
        hist(sums, found)
    }

    fn divide(&mut self, tree: &Grower<W>, rows: Range<usize>, node: &Node, of: &Hist) -> usize {
        let start = rows.start;
        let trainer = &mut *self.trainer;
        let lead = &trainer.parts[0];
        let table = lead.table.as_ref().unwrap_or(tree.table);
        let question = question(table, lead.steps, node);
        trainer.attempt(|t| t.parts[0].divide(question, rows, of.left).map_err(failed));
        start + of.left
    }

    fn children(
        &mut self,
        _: &Grower<W>,
        rows: Range<usize>,
        mut parent: Hist,
        draws: [Option<Draw>; 2],
    ) -> [(Hist, Option<Split>); 2] {
        let trainer = &mut *self.trainer;
        // Its division was speculated, so both children are there already. A side without a draw is not
        // wanted, and gets no split.
        if let Some(cached) = trainer.parts[0].divided.take() {
            let [own_split, sibling_split] = cached.sides;
            let own_split = own_split.filter(|_| draws[0].is_some());
            let sibling_split = sibling_split.filter(|_| draws[1].is_some());
            return [
                hist(Some(cached.own), own_split),
                hist(parent.sums.take(), sibling_split),
            ];
        }
        let done = trainer.attempt(|t| {
            let t = &mut t.parts[0];
            let from = address(&t.rows.slice(rows.clone()), &t.stream);
            let own = t.histogram(rows, from).map_err(failed)?;
            let found = t
                .search(&own, parent.sums.as_ref(), &draws)
                .map_err(failed)?;
            // The download above has waited for the search that was speculated before this division.
            t.settle().map_err(failed)?;
            Ok((own, found))
        });
        match done {
            Some((own, [a, b])) => [hist(Some(own), a), hist(parent.sums.take(), b)],
            None => [hist(None, None), hist(None, None)],
        }
    }

    fn speculate(
        &mut self,
        tree: &Grower<W>,
        splitting: Range<usize>,
        rows: Range<usize>,
        node: &Node,
        hist: &mut Hist,
        child_depth_ok: bool,
    ) {
        let trainer = &mut *self.trainer;
        let lead = &trainer.parts[0];
        let table = lead.table.as_ref().unwrap_or(tree.table);
        let question = question(table, lead.steps, node);
        let min_rows = 2 * tree.params.min_samples_leaf.max(1);
        trainer.attempt(|t| {
            t.parts[0]
                .speculate(question, splitting, rows, hist, child_depth_ok, min_rows)
                .map_err(failed)
        });
    }

    fn question(&mut self, _: &Grower<W>, leaves: &[&Hist], draw: &Draw) -> Option<Split> {
        let trainer = &mut *self.trainer;
        trainer.attempt(|t| t.parts[0].ask(leaves, draw).map_err(failed))?
    }

    fn gains(
        &mut self,
        tree: &Grower<W>,
        leaves: &mut [&mut Hist],
        split: Split,
    ) -> Vec<Option<f64>> {
        let trainer = &mut *self.trainer;
        let found = trainer.attempt(|t| t.parts[0].answers(tree, leaves, split).map_err(failed));
        let Some(found) = found else {
            return vec![None; leaves.len()];
        };
        let gain = |(leaf, found): (&mut &mut Hist, Found)| {
            leaf.left = found.left as usize;
            (found.is_split != 0).then_some(found.gain)
        };
        leaves.iter_mut().zip(found).map(gain).collect()
    }

    fn recycle(&mut self, mut hist: Hist) {
        self.trainer.parts[0].pool.extend(hist.sums.take());
    }
}

fn hist(sums: Option<CudaSlice<i64>>, found: Option<(Split, usize)>) -> (Hist, Option<Split>) {
    let left = found.map_or(0, |(_, left)| left);
    (Hist { sums, left }, found.map(|(split, _)| split))
}
