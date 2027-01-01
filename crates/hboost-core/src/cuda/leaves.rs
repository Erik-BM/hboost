//! What the leaves of a tree hold: their values, and the lines that they follow. The counterpart on the CPU
//! is `LeafFitter`. The GPU adds up and finds quantiles, and the CPU does the rest with the same formulas.

use super::clock::{self, Cpu};
use super::device::{
    address, blocks, download, failed, launch, maybe, room, scale, upload, Slot, CHUNK,
};
use super::train::{Part, Targets};
use crate::booster::Model;
use crate::grower::{split_inputs, Line, Node, Reach, Table};
use crate::leaves::{best_line, LeafFit, MIN_LINE_ROWS};
use crate::objective::{level_of, quantile_goal, slope_of};
use crate::params::Objective;
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, DriverError};
use std::ops::Range;
use std::sync::Arc;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/leaves.ptx"));

/// `LANES` and `DIGITS` in leaves.cu.
const LANES: usize = 4;
const DIGITS: usize = 256;

/// The digits of a number.
const ROUNDS: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Job {
    slot: Slot,
    start: u32,
    from: f32,
    above: u32,
    low: f32,
    high: f32,
    middle: f32,
    has_line: u32,
    steps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Unit {
    job: u32,
    start: u32,
    end: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Points {
    values: u64,
    levels: u64,
    middles: u64,
    tilts: u64,
    scales: u64,
    kind: u32,
    dims: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct State {
    goal: f64,
    digits: u32,
    seen: u32,
    found: u32,
    unused: u32,
}

// SAFETY: all of them are plain numbers, laid out like the structs in common.h and leaves.cu.
unsafe impl DeviceRepr for Job {}
unsafe impl DeviceRepr for Unit {}
unsafe impl DeviceRepr for Points {}
unsafe impl DeviceRepr for State {}

pub(super) struct LeafKernels {
    extent: CudaFunction,
    middle: CudaFunction,
    level: CudaFunction,
    pull: CudaFunction,
    pull_quantile: CudaFunction,
    tally: CudaFunction,
    pick: CudaFunction,
}

impl LeafKernels {
    pub fn load(context: &Arc<CudaContext>) -> Result<Self, DriverError> {
        let module = context.load_module(PTX.into())?;
        Ok(Self {
            extent: module.load_function("extent")?,
            middle: module.load_function("middle")?,
            level: module.load_function("level")?,
            pull: module.load_function("pull")?,
            pull_quantile: module.load_function("pull_quantile")?,
            tally: module.load_function("tally")?,
            pick: module.load_function("pick")?,
        })
    }
}

impl Job {
    /// Rows from `start` on.
    fn plain(start: usize) -> Self {
        Self {
            start: start as u32,
            ..Self::default()
        }
    }

    /// The same with a line through them.
    pub fn of(table: &Table, steps: usize, start: usize, line: &Line) -> Self {
        Self {
            slot: Slot::new(table, line.col),
            start: start as u32,
            from: line.from,
            above: line.above.into(),
            low: line.range.0,
            high: line.range.1,
            middle: line.middle,
            has_line: 1,
            steps: steps as u32,
        }
    }
}

/// A line that a leaf may follow.
struct Placed {
    leaf: usize,
    input: Reach,
    edge: Option<bool>,
    line: Line,
    /// The range of the line before its middle was known, which its points are cut off at.
    range: (f32, f32),
}

/// Jobs with their rows.
struct Jobs {
    jobs: Vec<Job>,
    rows: Vec<Range<usize>>,
}

impl Jobs {
    fn of_lines(table: &Table, steps: usize, leaves: &[Range<usize>], lines: &[Placed]) -> Self {
        let job = |l: &Placed| {
            let line = Line {
                range: l.range,
                ..l.line
            };
            Job::of(table, steps, leaves[l.leaf].start, &line)
        };
        Self {
            jobs: lines.iter().map(job).collect(),
            rows: lines.iter().map(|l| leaves[l.leaf].clone()).collect(),
        }
    }

    /// Some of them on the GPU, cut into units.
    fn send(&self, stream: &Arc<CudaStream>, part: Range<usize>) -> Result<Work, DriverError> {
        let units = units(self.rows[part.clone()].iter().cloned());
        Ok(Work {
            jobs: part.len(),
            device_jobs: upload(stream, &self.jobs[part])?,
            device_units: upload(stream, &units)?,
            units,
        })
    }

    fn all(&self, stream: &Arc<CudaStream>) -> Result<Work, DriverError> {
        self.send(stream, 0..self.jobs.len())
    }
}

/// Cuts jobs over these rows into units for one block each.
fn units(rows: impl Iterator<Item = Range<usize>>) -> Vec<Unit> {
    let units = |(job, rows): (usize, Range<usize>)| {
        let starts = rows.clone().step_by(CHUNK);
        starts.map(move |start| Unit {
            job: job as u32,
            start: start as u32,
            end: rows.end.min(start + CHUNK) as u32,
        })
    };
    rows.enumerate().flat_map(units).collect()
}

/// Jobs on the GPU, cut into units.
struct Work {
    jobs: usize,
    units: Vec<Unit>,
    device_jobs: CudaSlice<Job>,
    device_units: CudaSlice<Unit>,
}

impl Work {
    /// For `per` numbers from every unit, all of which the kernel has to write.
    fn room(&self, stream: &Arc<CudaStream>, per: usize) -> Result<CudaSlice<f64>, DriverError> {
        // SAFETY: it is only read after the kernel.
        unsafe { room(stream, self.units.len() * per) }
    }

    /// Adds up what the units of every job returned, `per` numbers each, with `add`.
    fn read(
        &self,
        stream: &Arc<CudaStream>,
        out: &CudaSlice<f64>,
        per: usize,
        add: impl Fn(usize, f64, f64) -> f64,
    ) -> Result<Vec<f64>, DriverError> {
        let parts = download(stream, out)?;
        let mut all = Vec::with_capacity(self.jobs * per);
        let parts = parts.chunks_exact(per);
        for (i, (unit, part)) in self.units.iter().zip(parts).enumerate() {
            if i == 0 || self.units[i - 1].job != unit.job {
                all.extend_from_slice(part);
                continue;
            }
            let from = all.len() - per;
            for (k, (all, &part)) in all[from..].iter_mut().zip(part).enumerate() {
                *all = add(k, *all, part);
            }
        }
        Ok(all)
    }
}

/// The numbers whose quantiles are wanted; see `point` in leaves.cu.
#[derive(Clone, Copy)]
enum Kind {
    /// What rows lack, also beyond a line with `tilts` if it covers them.
    AllRows,
    /// The same for rows that the line covers, around `middles`.
    CoveredRows,
    /// The slopes that take those to their targets, if the line turns around `tilts`.
    Ratios,
    /// The values that the line covers.
    Inputs,
}

/// Quantiles that are wanted, of each output of every job.
struct Wanted<'a> {
    kind: Kind,
    dims: usize,
    /// What to take off the points first.
    values: &'a [f32],
    levels: &'a [f32],
    middles: &'a [f32],
    tilts: &'a [f32],
    /// The weights of all points together.
    totals: &'a [f64],
    /// The share of the weight up to the quantile, and what comes on top of that.
    goals: &'a [[f64; 2]],
}

/// What the kernel orders numbers by, back into the number.
fn number(key: u32) -> f32 {
    f32::from_bits(match key >> 31 {
        1 => key ^ 1 << 31,
        _ => !key,
    })
}

/// Means of the sums at `at`, given those of the weights before them. An output without any weight has no
/// mean, and its rows count nothing.
fn means(sums: &[f64], at: usize) -> Vec<f32> {
    let mean = |s: &[f64; 3]| match s[0] > 0.0 {
        true => (s[at] / s[0]) as f32,
        false => 0.0,
    };
    sums.as_chunks::<3>().0.iter().map(mean).collect()
}

impl Part {
    /// What the leaves of a grown tree hold, and the weights of their rows.
    pub(super) fn fit_leaves(
        &mut self,
        model: &Model,
        table: &Table,
        stage: usize,
        targets: &Targets,
        nodes: &[Node],
        leaves: &[Range<usize>],
    ) -> Result<(Vec<LeafFit>, Vec<f64>), String> {
        // A copy, as the part is changed meanwhile. It is small: a part has its bins on the GPU only.
        let own = self.table.clone();
        let table = own.as_ref().unwrap_or(table);
        let (params, dims, steps) = (&model.params, self.dims, self.steps);
        let zeros = vec![0.0; leaves.len() * dims];
        let mut jobs = Jobs {
            jobs: leaves.iter().map(|rows| Job::plain(rows.start)).collect(),
            rows: leaves.to_vec(),
        };
        let (mut values, sums) = self.levels(model, targets, &jobs, &zeros)?;
        let weight = |sums: &[f64]| sums.iter().step_by(3).sum::<f64>() / dims as f64;
        let weights: Vec<f64> = sums.chunks_exact(3 * dims).map(weight).collect();

        let inputs = match params.extrapolate || params.linear_leaves {
            true => split_inputs(nodes),
            false => vec![],
        };
        let mut lines: Vec<Placed> = vec![];
        for (leaf, inputs) in inputs.into_iter().enumerate() {
            let lines_of_leaf = model.line_inputs(inputs).into_iter();
            lines.extend(lines_of_leaf.filter_map(|(input, edge)| {
                let line = model.open_line(input, edge)?;
                Some(Placed {
                    leaf,
                    input,
                    edge,
                    line,
                    range: line.range,
                })
            }));
        }
        self.place(stage, model, table, targets, leaves, &mut lines)?;
        let slopes = match lines.is_empty() {
            true => vec![],
            false => {
                let jobs = Jobs::of_lines(table, steps, leaves, &lines);
                let values: Vec<f32> = (lines.iter())
                    .flat_map(|l| &values[l.leaf * dims..][..dims])
                    .copied()
                    .collect();
                let found = self.slopes(model, targets, &jobs, &values)?;
                let settle = |(i, found): (usize, _)| model.settle(lines[i / dims].line.col, found);
                found.into_iter().enumerate().map(settle).collect()
            }
        };

        let mut fits: Vec<Option<(Line, Vec<f32>)>> = vec![None; leaves.len()];
        let mut from = 0;
        for lines in lines.chunk_by(|a, b| a.leaf == b.leaf) {
            let slopes: &[(f64, f64)] = &slopes[from * dims..][..lines.len() * dims];
            let gains = slopes.chunks_exact(dims);
            if let Some(best) = best_line(gains.map(|s| s.iter().map(|s| s.1).sum())) {
                let slopes = slopes[best * dims..][..dims].iter();
                let slopes = slopes.map(|s| s.0 as f32).collect();
                fits[lines[best].leaf] = Some((lines[best].line, slopes));
            }
            from += lines.len();
        }
        if params.linear_leaves && fits.iter().any(Option::is_some) {
            // The values move once the leaves are tilted.
            let mut slopes = zeros;
            let all = jobs.jobs.iter_mut().zip(slopes.chunks_exact_mut(dims));
            for (((job, to), rows), fit) in all.zip(leaves).zip(&fits) {
                if let Some((line, slopes)) = fit {
                    *job = Job::of(table, steps, rows.start, line);
                    to.copy_from_slice(slopes);
                }
            }
            values = self.levels(model, targets, &jobs, &slopes)?.0;
        }
        let fits = values.chunks_exact(dims).map(<[f32]>::to_vec).zip(fits);
        Ok((fits.collect(), weights))
    }

    /// The best constants of every job, beyond lines with these slopes, and three sums; see `sums`.
    fn levels(
        &mut self,
        model: &Model,
        targets: &Targets,
        jobs: &Jobs,
        slopes: &[f32],
    ) -> Result<(Vec<f32>, Vec<f64>), String> {
        let zeros = vec![0.0; slopes.len()];
        let sums = self.sums(targets, jobs, false, &zeros, slopes)?;
        let (objective, dims) = (&model.params.objective, self.dims);
        let penalty = objective.l1_penalty(model.params.lambda_l1);
        let shrunk = |(v, h): (f64, f64)| (v * model.shrink(h)) as f32;
        if objective.quantile(0).is_none() {
            let value = |s: &[f64; 3]| shrunk(level_of(s[1], s[0], penalty));
            return Ok((sums.as_chunks::<3>().0.iter().map(value).collect(), sums));
        }

        let totals: Vec<f64> = sums.iter().step_by(3).copied().collect();
        let share = |i: usize| f64::from(objective.quantile(i % dims).unwrap_or(0.5));
        let mut at = |shift: f64| {
            let goals: Vec<[f64; 2]> = (0..totals.len()).map(|i| [share(i), shift]).collect();
            let wanted = Wanted {
                kind: Kind::AllRows,
                dims,
                values: &zeros,
                levels: &zeros,
                middles: &zeros,
                tilts: slopes,
                totals: &totals,
                goals: &goals,
            };
            self.quantiles(targets, jobs, &wanted)
        };
        let values: Vec<f64> = match penalty > 0.0 {
            false => at(0.0)?,
            // As in `leaf_value`: the penalty pulls towards zero from both sides, which moves the level.
            true => {
                let (above, below) = (at(-penalty)?, at(penalty)?);
                let value = |(i, (above, below)): (usize, (f64, f64))| {
                    let goal = quantile_goal(share(i) as f32, totals[i]);
                    let above = if goal > penalty { above } else { 0.0 };
                    above.max(0.0) + below.min(0.0)
                };
                above
                    .into_iter()
                    .zip(below)
                    .enumerate()
                    .map(value)
                    .collect()
            }
        };
        let values = values.into_iter().zip(totals).map(shrunk).collect();
        Ok((values, sums))
    }

    /// Finds out how far lines reach and where their middles are. Lines with too few rows go.
    fn place(
        &mut self,
        stage: usize,
        model: &Model,
        table: &Table,
        targets: &Targets,
        leaves: &[Range<usize>],
        lines: &mut Vec<Placed>,
    ) -> Result<(), String> {
        if lines.is_empty() {
            return Ok(());
        }
        let work = Jobs::of_lines(table, self.steps, leaves, lines).all(&self.stream);
        let work = work.map_err(failed)?;
        let mut out = work.room(&self.stream, 3).map_err(failed)?;
        launch!(
            self.stream,
            self.leaf_kernels.extent,
            (work.units.len(), 1),
            &*self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            &mut out
        )
        .map_err(failed)?;
        let add = |k: usize, a: f64, b: f64| if k < 2 { a.max(b) } else { a + b };
        let extents = work.read(&self.stream, &out, 3, add).map_err(failed)?;
        let enough = |e: &[f64; 3]| e[2] >= MIN_LINE_ROWS as f64;
        let extents = extents.as_chunks::<3>().0;
        let mut kept = extents.iter();
        lines.retain(|_| enough(kept.next().unwrap()));
        if lines.is_empty() {
            return Ok(());
        }
        let extents = extents.iter().filter(|e| enough(e));
        let (mut ends, counts): (Vec<[f64; 2]>, Vec<f64>) =
            extents.map(|e| ([-e[0], e[1]], e[2])).unzip();
        if model.params.line_trim > 0.0 {
            // The line reaches the most extreme rows that are not trimmed.
            let jobs = Jobs::of_lines(table, self.steps, leaves, lines);
            let zeros = vec![0.0; lines.len()];
            for end in [0, 1] {
                let goal = |&n: &f64| {
                    let trimmed = model.trimmed(n as usize) as f64;
                    [0.0, [trimmed + 1.0, n - trimmed][end]]
                };
                let goals: Vec<[f64; 2]> = counts.iter().map(goal).collect();
                let wanted = Wanted {
                    kind: Kind::Inputs,
                    dims: 1,
                    values: &zeros,
                    levels: &zeros,
                    middles: &zeros,
                    tilts: &zeros,
                    totals: &counts,
                    goals: &goals,
                };
                let found = self.quantiles(targets, &jobs, &wanted)?;
                ends.iter_mut().zip(found).for_each(|(e, v)| e[end] = v);
            }
        }
        for (placed, [low, high]) in lines.iter_mut().zip(ends) {
            model.stretch(&mut placed.line, placed.input, low as f32, high as f32);
            placed.range = placed.line.range;
        }

        let work = Jobs::of_lines(table, self.steps, leaves, lines).all(&self.stream);
        let work = work.map_err(failed)?;
        let mut out = work.room(&self.stream, 2).map_err(failed)?;
        launch!(
            self.stream,
            self.leaf_kernels.middle,
            (work.units.len(), 1),
            &*self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            &maybe(&self.stages[stage].row_weight, &self.stream),
            &maybe(&self.bag, &self.stream),
            &mut out
        )
        .map_err(failed)?;
        let middles = work.read(&self.stream, &out, 2, |_, a, b| a + b);
        let middles = middles.map_err(failed)?;
        for (placed, sums) in lines.iter_mut().zip(middles.as_chunks::<2>().0) {
            let middle = (sums[0] / sums[1]) as f32;
            model.center(&mut placed.line, placed.edge, middle);
        }
        Ok(())
    }

    /// The best slope of every output along each of these lines, around the `values` of leaves, with the loss
    /// that it removes and the weight of the rows. As `slopes` and `quantile_slope` in objective.rs.
    fn slopes(
        &mut self,
        model: &Model,
        targets: &Targets,
        jobs: &Jobs,
        values: &[f32],
    ) -> Result<Vec<(f64, f64, f64)>, String> {
        let (objective, dims) = (&model.params.objective, self.dims);
        let zeros = vec![0.0; values.len()];
        let sums = self.sums(targets, jobs, true, values, &zeros)?;
        let totals: Vec<f64> = sums.iter().step_by(3).copied().collect();
        let middles = means(&sums, 2);
        if objective.quantile(0).is_none() {
            let pulls = self.pulls::<2>(targets, jobs, values, &means(&sums, 1), &middles)?;
            let found = pulls.iter().zip(totals);
            return Ok(found.map(|(p, h)| slope_of(p[0], p[1], h)).collect());
        }

        let median = [f64::from(Objective::L1.quantile(0).unwrap_or(0.5)), 0.0];
        let medians = vec![median; totals.len()];
        let share = |i: usize| f64::from(objective.quantile(i % dims).unwrap_or(0.5));
        let goals: Vec<[f64; 2]> = (0..totals.len()).map(|i| [share(i), 0.0]).collect();
        let narrow = |v: Vec<f64>| -> Vec<f32> { v.into_iter().map(|v| v as f32).collect() };
        let wanted = Wanted {
            kind: Kind::CoveredRows,
            dims,
            values,
            levels: &zeros,
            middles: &middles,
            tilts: &zeros,
            totals: &totals,
            goals: &goals,
        };
        let levels = narrow(self.quantiles(targets, jobs, &wanted)?);
        let pulls = self.pulls::<4>(targets, jobs, values, &levels, &middles)?;
        // The least-squares slope finds the point that the line turns around.
        let start = |p: &[f64; 4]| {
            if p[1] > 0.0 {
                (p[2] / p[1]) as f32
            } else {
                0.0
            }
        };
        let starts: Vec<f32> = pulls.iter().map(start).collect();
        let wanted = Wanted {
            levels: &levels,
            tilts: &starts,
            goals: &medians,
            ..wanted
        };
        let around = narrow(self.quantiles(targets, jobs, &wanted)?);
        let distances: Vec<f64> = pulls.iter().map(|p| p[3]).collect();
        let wanted = Wanted {
            kind: Kind::Ratios,
            tilts: &around,
            totals: &distances,
            ..wanted
        };
        let slopes = self.quantiles(targets, jobs, &wanted)?;
        let found = slopes.into_iter().zip(&pulls).zip(totals);
        let slope = |((slope, p), total): ((f64, &[f64; 4]), f64)| match p[1] > 0.0 {
            true => (slope, slope * p[0], total),
            false => (0.0, 0.0, total),
        };
        Ok(found.map(slope).collect())
    }

    /// Three sums for every job and output; see `level` in leaves.cu.
    fn sums(
        &mut self,
        targets: &Targets,
        jobs: &Jobs,
        only_line: bool,
        values: &[f32],
        slopes: &[f32],
    ) -> Result<Vec<f64>, String> {
        let (stream, dims) = (&self.stream, self.dims);
        let work = jobs.all(stream).map_err(failed)?;
        let mut out = work.room(stream, 3 * dims).map_err(failed)?;
        let values = upload(stream, values).map_err(failed)?;
        let slopes = upload(stream, slopes).map_err(failed)?;
        launch!(
            stream,
            self.leaf_kernels.level,
            (work.units.len(), dims.div_ceil(LANES)),
            &*self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            targets,
            &u32::from(only_line),
            &values,
            &slopes,
            &mut out
        )
        .map_err(failed)?;
        let sums = work.read(stream, &out, 3 * dims, |_, a, b| a + b);
        sums.map_err(failed)
    }

    /// `K` sums for every line and output; see `pull_at` in leaves.cu.
    fn pulls<const K: usize>(
        &mut self,
        targets: &Targets,
        jobs: &Jobs,
        values: &[f32],
        levels: &[f32],
        middles: &[f32],
    ) -> Result<Vec<[f64; K]>, String> {
        let (stream, dims) = (&self.stream, self.dims);
        let work = jobs.all(stream).map_err(failed)?;
        let mut out = work.room(stream, K * dims).map_err(failed)?;
        let values = upload(stream, values).map_err(failed)?;
        let levels = upload(stream, levels).map_err(failed)?;
        let middles = upload(stream, middles).map_err(failed)?;
        let pull = match K {
            2 => &self.leaf_kernels.pull,
            _ => &self.leaf_kernels.pull_quantile,
        };
        launch!(
            stream,
            pull,
            (work.units.len(), dims.div_ceil(LANES)),
            &*self.raw,
            &work.device_jobs,
            &work.device_units,
            &self.rows,
            targets,
            &values,
            &levels,
            &middles,
            &mut out
        )
        .map_err(failed)?;
        let sums = work.read(stream, &out, K * dims, |_, a, b| a + b);
        Ok(sums.map_err(failed)?.as_chunks::<K>().0.to_vec())
    }

    /// The wanted quantiles, one for every job and output; 0 without any points.
    fn quantiles(
        &mut self,
        targets: &Targets,
        jobs: &Jobs,
        wanted: &Wanted,
    ) -> Result<Vec<f64>, String> {
        let per_job = wanted.dims * DIGITS * size_of::<u32>();
        let at_once = (self.tuning.tallies / per_job).max(1);
        let mut out = Vec::with_capacity(wanted.goals.len());
        for start in (0..jobs.jobs.len()).step_by(at_once) {
            let part = start..jobs.jobs.len().min(start + at_once);
            let states = self.find(targets, jobs, wanted, part).map_err(failed)?;
            out.extend(states.iter().map(|s| match s.found {
                0 => 0.0,
                _ => f64::from(number(s.digits)),
            }));
        }
        Ok(out)
    }

    fn find(
        &mut self,
        targets: &Targets,
        jobs: &Jobs,
        wanted: &Wanted,
        part: Range<usize>,
    ) -> Result<Vec<State>, DriverError> {
        let (stream, dims) = (&self.stream, wanted.dims);
        let work = jobs.send(stream, part.clone())?;
        let own = part.start * dims..part.end * dims;
        // All weights of a job together stay below 2^31, and two of them are equal if they were before.
        let scale = |&total: &f64| match wanted.kind {
            Kind::Inputs => 1.0,
            _ => scale(total.max(0.0), (1_u64 << 31) as f64),
        };
        let scales: Vec<f64> = wanted.totals[own.clone()].iter().map(scale).collect();
        let goals = wanted.goals[own.clone()].iter().zip(&scales);
        let goals: Vec<f64> = goals.flat_map(|(g, s)| [g[0], g[1] * s]).collect();
        let goals = upload(stream, &goals)?;
        let scales = upload(stream, &scales)?;
        let send = |from: &[f32]| upload(stream, &from[own.clone()]);
        let (values, levels) = (send(wanted.values)?, send(wanted.levels)?);
        let (middles, tilts) = (send(wanted.middles)?, send(wanted.tilts)?);
        let points = Points {
            values: address(&values, stream),
            levels: address(&levels, stream),
            middles: address(&middles, stream),
            tilts: address(&tilts, stream),
            scales: address(&scales, stream),
            kind: wanted.kind as u32,
            dims: dims as u32,
        };
        let n = own.len();
        let mut states = upload(stream, &vec![State::default(); n])?;
        // SAFETY: set to zero in every round.
        let mut tallies = unsafe { room::<u32>(stream, n * DIGITS) }?;
        for round in 0..ROUNDS {
            let zero = || stream.memset_zeros(&mut tallies);
            clock::span(stream, Cpu::Start, Some("set to zero"), zero)?;
            launch!(
                stream,
                self.leaf_kernels.tally,
                (work.units.len(), dims.div_ceil(LANES)),
                &*self.raw,
                &work.device_jobs,
                &work.device_units,
                &self.rows,
                targets,
                &points,
                &states,
                &round,
                &mut tallies
            )?;
            launch!(
                stream,
                self.leaf_kernels.pick,
                blocks(n),
                &tallies,
                &goals,
                &(n as u32),
                &round,
                &mut states
            )?;
        }
        download(stream, &states)
    }
}
