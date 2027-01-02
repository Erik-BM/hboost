//! Whole boosting rounds on the GPU, over the parts of the rows. The first part is the lead, which searches
//! the splits. Work is started on all parts before any is waited for, so that they do it at the same time.

use super::code;
use super::cuts::Cuts;
use super::device::{address, bound, carry, connect, download, failed, scale, Bound, CHUNK};
use super::eval::Eval;
use super::leaves::fit_leaves;
use super::train::{question, Found, Held, Hist, Part};
use super::{Score, Start, Tuning};
use crate::binning::Binner;
use crate::booster::Model;
use crate::grower::{Draw, Grower, Node, Place, Split, Table, Tree};
use crate::leaves::LeafFit;
use crate::sampling;
use cudarc::driver::{CudaContext, CudaSlice, DeviceRepr, DriverError};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

pub(crate) struct Trainer {
    /// In the order of their windows.
    parts: Vec<Part>,
    /// The evaluation data, on the lead, if it is judged here.
    eval: Option<Eval>,
    /// What the loss is divided by.
    total: f64,
    /// The rows that the last tree of every model started with. A part only gets new ones if they change.
    rows: Vec<Arc<Vec<u32>>>,
    /// The first thing that went wrong, after which nothing is done any more.
    error: Option<String>,
}

/// What goes wrong if the cuts of a leaf are not there, which they always should be.
const LOST: &str = "the GPUs lost the rows of a leaf";

/// What the data does wrong, which leaves the GPU as it was.
const INFINITE: &str = "gradients and weights must be finite to train on a GPU";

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
        let contexts = connect(tuning.gpus)?;
        let n_windows = start.table.n_rows() / start.targets.steps;
        // Every part has a window, unless there is none at all.
        let n_parts = (contexts.len() * tuning.parts).min(n_windows).max(1);
        // The GPU and the windows of every part. The parts of one GPU follow each other.
        let wanted: Vec<(&Arc<CudaContext>, Range<usize>)> = (0..n_parts)
            .map(|k| {
                let windows = n_windows * k / n_parts..n_windows * (k + 1) / n_parts;
                (&contexts[k * contexts.len() / n_parts], windows)
            })
            .collect();

        let mut kept = start.kept.lock();
        // What is not used again is freed first, which makes room for the rest.
        kept.retain(|held| {
            let used = |(c, w): &(&Arc<CudaContext>, Range<usize>)| held.is_for(c.ordinal(), w);
            wanted.iter().any(used)
        });
        let mut old = std::mem::take(&mut *kept);
        let mut parts = Vec::with_capacity(n_parts);
        for (context, windows) in wanted {
            let at = old
                .iter()
                .position(|held| held.is_for(context.ordinal(), &windows));
            kept.push(match at {
                Some(at) => old.swap_remove(at),
                None => Held::new(Arc::clone(context), windows.clone()),
            });
            let held = kept.last_mut().expect("it was just put there");
            let part = Part::new(held, &start, windows, tuning).map_err(|e| {
                contexts.iter().for_each(|c| code::forget(c.ordinal()));
                failed(e)
            })?;
            parts.push(part);
        }
        let eval = start.eval.as_ref().map(|eval| {
            // The first one is that of the lead.
            Eval::new(&parts[0], &mut kept[0], start.model, eval).map_err(|e| {
                contexts.iter().for_each(|c| code::forget(c.ordinal()));
                failed(e)
            })
        });
        Ok(Self {
            eval: eval.transpose()?,
            parts,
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
        match work(self) {
            Ok(done) => Some(done),
            Err(e) => {
                if e != INFINITE {
                    let ordinals = self.parts.iter().map(|p| p.stream.context().ordinal());
                    ordinals.for_each(code::forget);
                }
                self.error = Some(e);
                None
            }
        }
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
        // With several parts, the cuts say which rows of a leaf each of them has.
        let (nodes, leaves, cuts) = match self.parts.len() {
            1 => {
                let mut place = OnGpu {
                    trainer: self,
                    n_rows,
                };
                let (nodes, leaves) = tree.grow_in(&mut place);
                (nodes, leaves, None)
            }
            _ => {
                let rows: Vec<usize> = self.parts.iter().map(|p| p.n_rows).collect();
                let mut place = OnGpus {
                    cuts: Cuts::new(&rows),
                    trainer: self,
                };
                let (nodes, leaves) = tree.grow_in(&mut place);
                (nodes, leaves, Some(place.cuts))
            }
        };
        self.parts[0].end_speculation();
        let fitted = self.attempt(|t| match n_rows {
            0 => Ok((vec![(vec![0.0; t.parts[0].dims], None)], vec![0.0])),
            _ => {
                let leaves = match cuts {
                    // The only part has all rows of every leaf.
                    None => vec![leaves],
                    Some(cuts) => by_part(&cuts, &leaves, t.parts.len())?,
                };
                fit_leaves(
                    &mut t.parts,
                    model,
                    tree.table,
                    draw.stage,
                    of,
                    &nodes,
                    &leaves,
                )
            }
        });
        let (fits, weights) = fitted?;
        Some((nodes, fits, weights))
    }

    /// The histogram of a leaf over all parts, on the lead. `rows[k]` are those that part `k` has of it.
    fn histogram(&mut self, rows: &[Range<usize>]) -> Result<CudaSlice<i64>, DriverError> {
        // Every part starts on its own before they are put together. Bound, as `?` may leave early.
        let mut started = Vec::with_capacity(self.parts.len());
        for (k, (part, rows)) in self.parts.iter_mut().zip(rows).enumerate() {
            // The lead always has one, which without rows is all zeros.
            if k > 0 && rows.is_empty() {
                continue;
            }
            let from = address(&part.rows.slice(rows.clone()), &part.stream);
            let sums = part.histogram(rows.clone(), from)?;
            started.push((k, Bound::new(&part.stream, Some(sums))));
        }
        let mut others = started.split_off(1);
        let (_, mut sums) = started.pop().expect("the lead has one");
        let lead = &mut self.parts[0];
        if !others.is_empty() {
            let len = lead.histogram_len();
            // SAFETY: every copy writes what is added of it before that.
            let buffer = unsafe { lead.buffer(len) }?;
            let mut carried = Bound::new(&lead.stream, Some(buffer));
            let to = carried.value.as_mut().expect("it was just put there");
            let into = sums.value.as_mut().expect("it was just put there");
            for (_, other) in &others {
                let from = other.value.as_ref().expect("it was just put there");
                carry(
                    &from.slice(..len),
                    other.stream(),
                    &mut to.slice_mut(..len),
                    &lead.stream,
                )?;
                lead.add_sums(to, len, into)?;
            }
            lead.pool.extend(carried.value.take());
        }
        // `carry` has made their streams wait for the copies, so the buffers can be used again.
        for (k, other) in &mut others {
            self.parts[*k].pool.extend(other.value.take());
        }
        drop(others);
        // Dropping those made their GPUs the ones of the thread.
        self.parts[0].bind()?;
        Ok(sums.value.take().expect("it was just put there"))
    }

    /// The best split over all of these leaves together, which the lead finds.
    fn best_question(&mut self, leaves: &[&Hist], draw: &Draw) -> Option<Split> {
        self.attempt(|t| t.parts[0].ask(leaves, draw).map_err(failed))?
    }

    /// What each of these leaves gains from `split`, as the lead finds it.
    fn gains_of<const W: usize>(
        &mut self,
        tree: &Grower<W>,
        leaves: &mut [&mut Hist],
        split: Split,
    ) -> Vec<Option<f64>> {
        let found = self.attempt(|t| t.parts[0].answers(tree, leaves, split).map_err(failed));
        let Some(found) = found else {
            return vec![None; leaves.len()];
        };
        let gain = |(leaf, found): (&mut &mut Hist, Found)| {
            leaf.left = found.left as usize;
            (found.is_split != 0).then_some(found.gain)
        };
        leaves.iter_mut().zip(found).map(gain).collect()
    }

    fn take_back(&mut self, mut hist: Hist) {
        self.parts[0].pool.extend(hist.sums.take());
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
            return Err(INFINITE.into());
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

    /// Whether the evaluation data is judged here.
    pub fn has_eval(&self) -> bool {
        self.eval.is_some()
    }

    /// Adds a tree of this stage to the forecasts of the evaluation data, which `table` has the inputs of.
    pub fn add_eval(&mut self, table: &Table, tree: &Tree, stage: usize) {
        self.attempt(|t| match &t.eval {
            Some(eval) => eval.add(&t.parts[0], table, tree, stage).map_err(failed),
            None => Ok(()),
        });
    }

    /// What the evaluation data says now; None without it or if something went wrong.
    pub fn judge(&mut self) -> Option<Score> {
        self.attempt(|t| {
            let Some(eval) = &t.eval else {
                return Ok(None);
            };
            let out = eval.judge(&t.parts[0]).map_err(failed)?;
            eval.score(out).map(Some).map_err(failed)
        })?
    }

    /// Keeps the forecasts of the evaluation data for the groups that are at their best, if a metric needs them.
    pub fn keep(&mut self, better: &[bool]) {
        self.attempt(|t| match &mut t.eval {
            Some(eval) => eval.keep(&t.parts[0], better).map_err(failed),
            None => Ok(()),
        });
    }

    /// The metric of what `keep` has kept; None if something went wrong.
    pub fn judge_kept(&mut self) -> Option<f64> {
        self.attempt(|t| match &t.eval {
            Some(eval) => eval.judge_kept(&t.parts[0]).map_err(failed),
            None => Ok(f64::NAN),
        })
    }

    /// Weighted mean loss over observed targets, NaN if something went wrong, and what the evaluation data
    /// says, if it is judged here.
    pub fn loss(&mut self) -> (f64, Option<Score>) {
        let done = self.attempt(|t| {
            // Started before the training loss is waited for, so that there is no wait of its own.
            let judged = t.eval.as_ref().map(|eval| eval.judge(&t.parts[0]));
            let judged = judged.transpose().map_err(failed)?;
            let started = t.parts.iter_mut().map(|p| p.losses().map(Some)).collect();
            let sums = wait(&t.parts, started).map_err(failed)?;
            let sum = sums.into_iter().flatten().sum::<f64>();
            let score = (t.eval.as_ref().zip(judged)).map(|(eval, out)| eval.score(out));
            Ok((sum, score.transpose().map_err(failed)?))
        });
        done.map_or((f64::NAN, None), |(sum, score)| (sum / self.total, score))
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
        self.trainer.best_question(leaves, draw)
    }

    fn gains(
        &mut self,
        tree: &Grower<W>,
        leaves: &mut [&mut Hist],
        split: Split,
    ) -> Vec<Option<f64>> {
        self.trainer.gains_of(tree, leaves, split)
    }

    fn recycle(&mut self, hist: Hist) {
        self.trainer.take_back(hist);
    }
}

/// The rows of one tree, over several parts. Histograms are put together on the lead, which searches them. Nothing
/// is done ahead of time.
struct OnGpus<'a> {
    trainer: &'a mut Trainer,
    cuts: Cuts,
}

impl<const W: usize> Place<W> for OnGpus<'_> {
    type Hist = Hist;

    fn n_rows(&self) -> usize {
        self.trainer.parts.iter().map(|p| p.n_rows).sum()
    }

    fn spread(&mut self) -> f64 {
        self.trainer.parts[0].spread
    }

    fn root(&mut self, _: &Grower<W>, draw: Option<Draw>) -> (Hist, Option<Split>) {
        let rows = 0..Place::<W>::n_rows(self);
        let cuts = &self.cuts;
        let done = self.trainer.attempt(|t| {
            let rows = cuts.rows(&rows).ok_or(LOST)?;
            let sums = t.histogram(&rows).map_err(failed)?;
            let found = match draw {
                Some(_) => {
                    let lead = &mut t.parts[0];
                    lead.search(&sums, None, &[draw, None]).map_err(failed)?[0]
                }
                None => None,
            };
            Ok((sums, found))
        });
        let (sums, found) = done.map_or((None, None), |(sums, found)| (Some(sums), found));
        hist(sums, found)
    }

    fn divide(&mut self, _: &Grower<W>, rows: Range<usize>, node: &Node, of: &Hist) -> usize {
        let mid = rows.start + of.left;
        let cuts = &mut self.cuts;
        self.trainer.attempt(|t| {
            let own = cuts.rows(&rows).ok_or(LOST)?;
            // All parts count before any is waited for.
            (t.parts.iter_mut().zip(&own))
                .try_for_each(|(part, own)| part.count(node, own.clone()))
                .map_err(failed)?;
            let left = (t.parts.iter().zip(&own))
                .map(|(part, own)| part.counted(own.clone()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(failed)?;
            if left.iter().sum::<usize>() != of.left {
                return Err("the GPUs disagree about a split".into());
            }
            (t.parts.iter_mut().zip(own).zip(&left))
                .try_for_each(|((part, own), &left)| part.divide_at(node, own, left))
                .map_err(failed)?;
            cuts.divide(&rows, &left).ok_or(LOST)?;
            Ok(())
        });
        // Also after a failure, as the tree is grown to its end.
        mid
    }

    fn children(
        &mut self,
        _: &Grower<W>,
        rows: Range<usize>,
        mut parent: Hist,
        draws: [Option<Draw>; 2],
    ) -> [(Hist, Option<Split>); 2] {
        let cuts = &self.cuts;
        let done = self.trainer.attempt(|t| {
            let rows = cuts.rows(&rows).ok_or(LOST)?;
            let own = t.histogram(&rows).map_err(failed)?;
            let lead = &mut t.parts[0];
            let found = lead
                .search(&own, parent.sums.as_ref(), &draws)
                .map_err(failed)?;
            Ok((own, found))
        });
        match done {
            Some((own, [a, b])) => [hist(Some(own), a), hist(parent.sums.take(), b)],
            None => [hist(None, None), hist(None, None)],
        }
    }

    fn question(&mut self, _: &Grower<W>, leaves: &[&Hist], draw: &Draw) -> Option<Split> {
        self.trainer.best_question(leaves, draw)
    }

    fn gains(
        &mut self,
        tree: &Grower<W>,
        leaves: &mut [&mut Hist],
        split: Split,
    ) -> Vec<Option<f64>> {
        self.trainer.gains_of(tree, leaves, split)
    }

    fn recycle(&mut self, hist: Hist) {
        self.trainer.take_back(hist);
    }
}

/// The rows of every leaf in each of `parts` parts: `[part][leaf]`.
fn by_part(
    cuts: &Cuts,
    leaves: &[Range<usize>],
    parts: usize,
) -> Result<Vec<Vec<Range<usize>>>, String> {
    let mut by_part = vec![vec![]; parts];
    for leaf in leaves {
        let rows = cuts.rows(leaf).ok_or(LOST)?;
        for (to, rows) in by_part.iter_mut().zip(rows) {
            to.push(rows);
        }
    }
    Ok(by_part)
}

fn hist(sums: Option<CudaSlice<i64>>, found: Option<(Split, usize)>) -> (Hist, Option<Split>) {
    let left = found.map_or(0, |(_, left)| left);
    (Hist { sums, left }, found.map(|(split, _)| split))
}
