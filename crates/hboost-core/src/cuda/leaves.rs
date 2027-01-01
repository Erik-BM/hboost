//! What the leaves of a tree hold: their values, and the lines that they follow. The counterpart on the CPU
//! is `LeafFitter`. The GPU adds up and finds quantiles, and the CPU does the rest with the same formulas.

use super::clock::{self, Cpu};
use super::device::{
    address, blocks, carry, download, failed, launch, maybe, room, scale, upload, Bound, Slot,
    CHUNK,
};
use super::fold::fold;
use super::train::Part;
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
    add_tallies: CudaFunction,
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
            add_tallies: module.load_function("add_tallies")?,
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

/// Jobs with their rows in one part.
struct Jobs {
    jobs: Vec<Job>,
    rows: Vec<Range<usize>>,
}

impl Jobs {
    /// For every part, with its table and the rows that it has of every leaf.
    fn of_lines(
        tables: &[&Table],
        steps: usize,
        leaves: &[Vec<Range<usize>>],
        lines: &[Placed],
    ) -> Vec<Self> {
        let part = |(table, leaves): (&&Table, &Vec<Range<usize>>)| {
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
        };
        tables.iter().zip(leaves).map(part).collect()
    }

    /// Some of them on the GPU, cut into units. None if the part has no rows of them, as CUDA refuses to start
    /// no blocks.
    fn send(
        &self,
        stream: &Arc<CudaStream>,
        some: Range<usize>,
    ) -> Result<Option<Work>, DriverError> {
        let units = units(self.rows[some.clone()].iter().cloned());
        if units.is_empty() {
            return Ok(None);
        }
        Ok(Some(Work {
            device_jobs: upload(stream, &self.jobs[some])?,
            device_units: upload(stream, &units)?,
            units,
        }))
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
    units: Vec<Unit>,
    device_jobs: CudaSlice<Job>,
    device_units: CudaSlice<Unit>,
}

/// Starts a kernel over all jobs on every part that has rows of them, and only then waits, and adds up what the
/// units of every job returned, `per` numbers each, with `add`. `start` launches the kernel, which has to write
/// all of its output, and returns what else it uploaded for it.
fn add_up(
    parts: &[Part],
    jobs: &[Jobs],
    per: usize,
    start: impl Fn(&Part, &Work, &mut CudaSlice<f64>) -> Result<Vec<CudaSlice<f32>>, DriverError>,
    add: impl Fn(usize, f64, f64) -> f64,
) -> Result<Vec<f64>, DriverError> {
    let mut started = Vec::with_capacity(parts.len());
    for (part, jobs) in parts.iter().zip(jobs) {
        let Some(work) = jobs.send(&part.stream, 0..jobs.jobs.len())? else {
            continue;
        };
        // SAFETY: it is only read after the kernel.
        let mut out = unsafe { room(&part.stream, work.units.len() * per) }?;
        let sent = start(part, &work, &mut out)?;
        started.push(Bound::new(&part.stream, (work, out, sent)));
    }
    let mut found = Vec::with_capacity(started.len());
    for on in &started {
        let (work, out, _) = &on.value;
        let units = work.units.iter().map(|u| u.job).collect();
        found.push((units, download(on.stream(), out)?));
    }
    Ok(fold(jobs[0].jobs.len(), per, &found, add))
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

/// What the leaves of a tree of this stage hold, which corrects the forecasts of model `of`, and the weights of
/// their rows. `leaves[k][leaf]` are the rows that part `k` has of a leaf.
pub(super) fn fit_leaves(
    parts: &mut [Part],
    model: &Model,
    table: &Table,
    stage: usize,
    of: usize,
    nodes: &[Node],
    leaves: &[Vec<Range<usize>>],
) -> Result<(Vec<LeafFit>, Vec<f64>), String> {
    assert_eq!(parts.len(), leaves.len());
    // Copies, as the parts are changed meanwhile. They are small: a part has its bins on the GPU only.
    let own: Vec<Option<Table>> = parts.iter().map(|p| p.table.clone()).collect();
    let tables: Vec<&Table> = own.iter().map(|o| o.as_ref().unwrap_or(table)).collect();
    let (params, dims, steps) = (&model.params, parts[0].dims, parts[0].steps);
    let n_leaves = leaves[0].len();
    let zeros = vec![0.0; n_leaves * dims];
    let plain = |leaves: &Vec<Range<usize>>| Jobs {
        jobs: leaves.iter().map(|rows| Job::plain(rows.start)).collect(),
        rows: leaves.clone(),
    };
    let mut jobs: Vec<Jobs> = leaves.iter().map(plain).collect();
    let (mut values, sums) = levels(parts, model, stage, of, &jobs, &zeros)?;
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
    place(parts, (stage, of), model, &tables, leaves, &mut lines)?;
    let slopes = match lines.is_empty() {
        true => vec![],
        false => {
            let jobs = Jobs::of_lines(&tables, steps, leaves, &lines);
            let values: Vec<f32> = (lines.iter())
                .flat_map(|l| &values[l.leaf * dims..][..dims])
                .copied()
                .collect();
            let found = slopes(parts, model, stage, of, &jobs, &values)?;
            let settle = |(i, found): (usize, _)| model.settle(lines[i / dims].line.col, found);
            found.into_iter().enumerate().map(settle).collect()
        }
    };

    let mut fits: Vec<Option<(Line, Vec<f32>)>> = vec![None; n_leaves];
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
        let all = slopes.chunks_exact_mut(dims).zip(&fits).enumerate();
        for (leaf, (to, fit)) in all {
            if let Some((line, slopes)) = fit {
                for ((jobs, table), leaves) in jobs.iter_mut().zip(&tables).zip(leaves) {
                    jobs.jobs[leaf] = Job::of(table, steps, leaves[leaf].start, line);
                }
                to.copy_from_slice(slopes);
            }
        }
        values = levels(parts, model, stage, of, &jobs, &slopes)?.0;
    }
    let fits = values.chunks_exact(dims).map(<[f32]>::to_vec).zip(fits);
    Ok((fits.collect(), weights))
}

/// The best constants of every job, beyond lines with these slopes, and three sums; see `sums`.
fn levels(
    parts: &mut [Part],
    model: &Model,
    stage: usize,
    of: usize,
    jobs: &[Jobs],
    slopes: &[f32],
) -> Result<(Vec<f32>, Vec<f64>), String> {
    let zeros = vec![0.0; slopes.len()];
    let sums = sums(parts, stage, of, jobs, false, &zeros, slopes)?;
    let (objective, dims) = (&model.params.objective, parts[0].dims);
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
        quantiles(parts, stage, of, jobs, &wanted)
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
    parts: &mut [Part],
    (stage, of): (usize, usize),
    model: &Model,
    tables: &[&Table],
    leaves: &[Vec<Range<usize>>],
    lines: &mut Vec<Placed>,
) -> Result<(), String> {
    if lines.is_empty() {
        return Ok(());
    }
    let steps = parts[0].steps;
    let jobs = Jobs::of_lines(tables, steps, leaves, lines);
    let start = |part: &Part, work: &Work, out: &mut CudaSlice<f64>| {
        launch!(
            part.stream,
            part.leaf_kernels.extent,
            (work.units.len(), 1),
            &*part.raw,
            &work.device_jobs,
            &work.device_units,
            &part.rows,
            out
        )?;
        Ok(vec![])
    };
    let add = |k: usize, a: f64, b: f64| if k < 2 { a.max(b) } else { a + b };
    let extents = add_up(parts, &jobs, 3, start, add).map_err(failed)?;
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
        let jobs = Jobs::of_lines(tables, steps, leaves, lines);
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
            let found = quantiles(parts, stage, of, &jobs, &wanted)?;
            ends.iter_mut().zip(found).for_each(|(e, v)| e[end] = v);
        }
    }
    for (placed, [low, high]) in lines.iter_mut().zip(ends) {
        model.stretch(&mut placed.line, placed.input, low as f32, high as f32);
        placed.range = placed.line.range;
    }

    let jobs = Jobs::of_lines(tables, steps, leaves, lines);
    let start = |part: &Part, work: &Work, out: &mut CudaSlice<f64>| {
        launch!(
            part.stream,
            part.leaf_kernels.middle,
            (work.units.len(), 1),
            &*part.raw,
            &work.device_jobs,
            &work.device_units,
            &part.rows,
            &maybe(&part.stages[stage].row_weight, &part.stream),
            &maybe(&part.bag, &part.stream),
            out
        )?;
        Ok(vec![])
    };
    let middles = add_up(parts, &jobs, 2, start, |_, a, b| a + b);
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
    parts: &mut [Part],
    model: &Model,
    stage: usize,
    of: usize,
    jobs: &[Jobs],
    values: &[f32],
) -> Result<Vec<(f64, f64, f64)>, String> {
    let (objective, dims) = (&model.params.objective, parts[0].dims);
    let zeros = vec![0.0; values.len()];
    let sums = sums(parts, stage, of, jobs, true, values, &zeros)?;
    let totals: Vec<f64> = sums.iter().step_by(3).copied().collect();
    let middles = means(&sums, 2);
    if objective.quantile(0).is_none() {
        let pulls = pulls::<2>(parts, stage, of, jobs, values, &means(&sums, 1), &middles)?;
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
    let levels = narrow(quantiles(parts, stage, of, jobs, &wanted)?);
    let pulls = pulls::<4>(parts, stage, of, jobs, values, &levels, &middles)?;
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
    let around = narrow(quantiles(parts, stage, of, jobs, &wanted)?);
    let distances: Vec<f64> = pulls.iter().map(|p| p[3]).collect();
    let wanted = Wanted {
        kind: Kind::Ratios,
        tilts: &around,
        totals: &distances,
        ..wanted
    };
    let slopes = quantiles(parts, stage, of, jobs, &wanted)?;
    let found = slopes.into_iter().zip(&pulls).zip(totals);
    let slope = |((slope, p), total): ((f64, &[f64; 4]), f64)| match p[1] > 0.0 {
        true => (slope, slope * p[0], total),
        false => (0.0, 0.0, total),
    };
    Ok(found.map(slope).collect())
}

/// Three sums for every job and output; see `level` in leaves.cu.
fn sums(
    parts: &mut [Part],
    stage: usize,
    of: usize,
    jobs: &[Jobs],
    only_line: bool,
    values: &[f32],
    slopes: &[f32],
) -> Result<Vec<f64>, String> {
    let dims = parts[0].dims;
    let start = |part: &Part, work: &Work, out: &mut CudaSlice<f64>| {
        let stream = &part.stream;
        let values = upload(stream, values)?;
        let slopes = upload(stream, slopes)?;
        launch!(
            stream,
            part.leaf_kernels.level,
            (work.units.len(), dims.div_ceil(LANES)),
            &*part.raw,
            &work.device_jobs,
            &work.device_units,
            &part.rows,
            &part.targets(stage, of),
            &u32::from(only_line),
            &values,
            &slopes,
            out
        )?;
        Ok(vec![values, slopes])
    };
    add_up(parts, jobs, 3 * dims, start, |_, a, b| a + b).map_err(failed)
}

/// `K` sums for every line and output; see `pull_at` in leaves.cu.
fn pulls<const K: usize>(
    parts: &mut [Part],
    stage: usize,
    of: usize,
    jobs: &[Jobs],
    values: &[f32],
    levels: &[f32],
    middles: &[f32],
) -> Result<Vec<[f64; K]>, String> {
    let dims = parts[0].dims;
    let start = |part: &Part, work: &Work, out: &mut CudaSlice<f64>| {
        let stream = &part.stream;
        let values = upload(stream, values)?;
        let levels = upload(stream, levels)?;
        let middles = upload(stream, middles)?;
        let pull = match K {
            2 => &part.leaf_kernels.pull,
            _ => &part.leaf_kernels.pull_quantile,
        };
        launch!(
            stream,
            pull,
            (work.units.len(), dims.div_ceil(LANES)),
            &*part.raw,
            &work.device_jobs,
            &work.device_units,
            &part.rows,
            &part.targets(stage, of),
            &values,
            &levels,
            &middles,
            out
        )?;
        Ok(vec![values, levels, middles])
    };
    let sums = add_up(parts, jobs, K * dims, start, |_, a, b| a + b);
    Ok(sums.map_err(failed)?.as_chunks::<K>().0.to_vec())
}

/// The wanted quantiles, one for every job and output; 0 without any points.
fn quantiles(
    parts: &mut [Part],
    stage: usize,
    of: usize,
    jobs: &[Jobs],
    wanted: &Wanted,
) -> Result<Vec<f64>, String> {
    let per_job = wanted.dims * DIGITS * size_of::<u32>();
    let at_once = (parts[0].tuning.tallies / per_job).max(1);
    let n_jobs = jobs[0].jobs.len();
    let mut out = Vec::with_capacity(wanted.goals.len());
    for start in (0..n_jobs).step_by(at_once) {
        let some = start..n_jobs.min(start + at_once);
        let states = find(parts, stage, of, jobs, wanted, some).map_err(failed)?;
        out.extend(states.iter().map(|s| match s.found {
            0 => 0.0,
            _ => f64::from(number(s.digits)),
        }));
    }
    Ok(out)
}

/// The jobs of one part and what their points are, on its GPU.
struct Counted {
    work: Work,
    points: Points,
    /// Where `points` reads.
    _scales: CudaSlice<f64>,
    _numbers: [CudaSlice<f32>; 4],
}

impl Counted {
    /// For the numbers of `wanted` at `own`, which are brought up to integers by `scales`.
    fn new(
        stream: &Arc<CudaStream>,
        work: Work,
        wanted: &Wanted,
        scales: &[f64],
        own: Range<usize>,
    ) -> Result<Self, DriverError> {
        let scales = upload(stream, scales)?;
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
            dims: wanted.dims as u32,
        };
        Ok(Self {
            work,
            points,
            _scales: scales,
            _numbers: [values, levels, middles, tilts],
        })
    }
}

/// What finding quantiles holds on the GPU of one part.
struct Tallying<'a> {
    part: &'a Part,
    /// None on a lead without rows of these jobs, which still adds up and picks.
    counted: Option<Counted>,
    states: CudaSlice<State>,
    tallies: CudaSlice<u32>,
}

/// The states for some of the jobs. Every part tallies its rows, the lead adds these up and picks the next digit,
/// and the others get what it picked.
fn find(
    parts: &mut [Part],
    stage: usize,
    of: usize,
    jobs: &[Jobs],
    wanted: &Wanted,
    some: Range<usize>,
) -> Result<Vec<State>, DriverError> {
    let dims = wanted.dims;
    let own = some.start * dims..some.end * dims;
    // All weights of a job together stay below 2^31, and two of them are equal if they were before.
    let scale = |&total: &f64| match wanted.kind {
        Kind::Inputs => 1.0,
        _ => scale(total.max(0.0), (1_u64 << 31) as f64),
    };
    let scales: Vec<f64> = wanted.totals[own.clone()].iter().map(scale).collect();
    let goals = wanted.goals[own.clone()].iter().zip(&scales);
    let goals: Vec<f64> = goals.flat_map(|(g, s)| [g[0], g[1] * s]).collect();
    let n = own.len();

    let mut on_lead = None;
    let mut tallying = Vec::with_capacity(parts.len());
    for (k, (part, jobs)) in parts.iter().zip(jobs).enumerate() {
        let stream = &part.stream;
        let work = jobs.send(stream, some.clone())?;
        if k == 0 {
            on_lead = Some(Bound::new(stream, upload(stream, &goals)?));
        } else if work.is_none() {
            continue;
        }
        let counted = work
            .map(|work| Counted::new(stream, work, wanted, &scales, own.clone()))
            .transpose()?;
        let states = upload(stream, &vec![State::default(); n])?;
        // SAFETY: set to zero in every round.
        let tallies = unsafe { room::<u32>(stream, n * DIGITS) }?;
        let held = Tallying {
            part,
            counted,
            states,
            tallies,
        };
        tallying.push(Bound::new(stream, held));
    }
    let goals = on_lead.expect("there is a lead");
    let (lead, others) = tallying.split_first_mut().expect("there is a lead");
    let lead_part = lead.value.part;
    // Where the tallies of the others arrive, one after another.
    let mut carried = match others.is_empty() {
        true => None,
        // SAFETY: every copy writes all of it before it is read.
        false => Some(Bound::new(&lead_part.stream, unsafe {
            room::<u32>(&lead_part.stream, n * DIGITS)
        }?)),
    };

    for round in 0..ROUNDS {
        for on in std::iter::once(&mut *lead).chain(others.iter_mut()) {
            let Tallying {
                part,
                counted,
                states,
                tallies,
            } = &mut on.value;
            let stream = &part.stream;
            let zero = || stream.memset_zeros(tallies);
            clock::span(stream, Cpu::Start, Some("set to zero"), zero)?;
            let Some(counted) = counted else { continue };
            launch!(
                stream,
                part.leaf_kernels.tally,
                (counted.work.units.len(), dims.div_ceil(LANES)),
                &*part.raw,
                &counted.work.device_jobs,
                &counted.work.device_units,
                &part.rows,
                &part.targets(stage, of),
                &counted.points,
                &*states,
                &round,
                tallies
            )?;
        }
        if let Some(carried) = &mut carried {
            for on in others.iter() {
                let from = &on.value.part.stream;
                carry(
                    &on.value.tallies,
                    from,
                    &mut carried.value,
                    &lead_part.stream,
                )?;
                launch!(
                    lead_part.stream,
                    lead_part.leaf_kernels.add_tallies,
                    blocks(n * DIGITS),
                    &carried.value,
                    &((n * DIGITS) as u32),
                    &mut lead.value.tallies
                )?;
            }
        }
        launch!(
            lead_part.stream,
            lead_part.leaf_kernels.pick,
            blocks(n),
            &lead.value.tallies,
            &goals.value,
            &(n as u32),
            &round,
            &mut lead.value.states
        )?;
        if round + 1 < ROUNDS {
            for on in others.iter_mut() {
                let to = &on.value.part.stream;
                carry(
                    &lead.value.states,
                    &lead_part.stream,
                    &mut on.value.states,
                    to,
                )?;
            }
        }
    }
    download(&lead_part.stream, &lead.value.states)
}
