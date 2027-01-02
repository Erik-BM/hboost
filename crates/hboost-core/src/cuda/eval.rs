//! The evaluation data on the lead: its inputs, targets and forecasts, to which every new tree is added there,
//! and the loss or metric of those. The sums are those of `losses`, `group_losses` and `metric_sums`.

use super::device::{address, blocks, bound, launch, maybe, room, upload, CHUNK};
use super::train::{Held, Inputs, Part};
use super::{EvalStart, Score};
use crate::booster::Model;
use crate::grower::{Table, Tree};
use crate::metric::{overall, share};
use crate::params::{Metric, Objective};
use cudarc::driver::{CudaSlice, CudaStream, DeviceRepr, DriverError};
use std::sync::Arc;

/// What the sums add up, as in train.cu. The first ones are losses.
fn kind(objective: &Objective, metric: Option<Metric>) -> u32 {
    match metric {
        None => match objective {
            Objective::L2 => 0,
            Objective::L1 => 1,
            Objective::Huber(_) => 2,
            Objective::Quantile(_) => 3,
            Objective::Classes { .. } => 4,
            Objective::Bid(_) => 5,
            Objective::Mape => 6,
        },
        Some(Metric::Mae) => 7,
        Some(Metric::Mse | Metric::Rmse) => 8,
        Some(Metric::Mape) => 9,
        Some(Metric::Smape) => 10,
        Some(Metric::Wape) => 11,
        Some(Metric::Pinball) => 12,
        Some(Metric::Crps) => 13,
        Some(Metric::LogLoss) => 14,
        Some(Metric::Brier) => 15,
        Some(Metric::ErrorRate) => 16,
    }
}

/// Addresses on the GPU, 0 for what there is not, and what the kernels need to know besides.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct EvalJob {
    y: u64,
    weight: u64,
    levels: u64,
    shares: u64,
    sizes: u64,
    center: u64,
    scale: u64,
    events: u64,
    kind: u32,
    classes: u32,
    n: u32,
    horizon: u32,
    k: u32,
    nq: u32,
    n_events: u32,
    order: i32,
    delta: f32,
    unused: u32,
}

// SAFETY: plain numbers, laid out like the struct in train.cu.
unsafe impl DeviceRepr for EvalJob {}

/// The buffers that `EvalJob` has the addresses of.
struct Buffers {
    y: CudaSlice<f32>,
    weight: Option<CudaSlice<f32>>,
    shares: Option<CudaSlice<f64>>,
    sizes: Option<CudaSlice<f32>>,
    center: Option<CudaSlice<f64>>,
    scale: Option<CudaSlice<f64>>,
    events: Option<CudaSlice<u8>>,
}

pub(super) struct Eval {
    stream: Arc<CudaStream>,
    inputs: Inputs,
    /// Rows of the table.
    rows: usize,
    /// The forecasts, as training has them.
    pred: CudaSlice<f32>,
    /// For a metric, forecasts as `predict` gives them.
    given: Option<CudaSlice<f32>>,
    /// For a metric with groups, every output of `pred` as it was after its best round.
    kept: Option<CudaSlice<f32>>,
    metric: Option<Metric>,
    /// Groups of outputs that stop on their own, 0 if none do.
    groups: usize,
    job: EvalJob,
    _buffers: Buffers,
}

impl Drop for Eval {
    fn drop(&mut self) {
        // Frees need the context. Nothing is left to do about a failure.
        let _ = self.stream.context().bind_to_thread();
    }
}

/// `values` on the GPU, if there are any.
fn some<T: DeviceRepr + Default>(
    stream: &Arc<CudaStream>,
    values: &[T],
) -> Result<Option<CudaSlice<T>>, DriverError> {
    (!values.is_empty())
        .then(|| upload(stream, values))
        .transpose()
}

impl Eval {
    pub fn new(
        lead: &Part,
        held: &mut Held,
        model: &Model,
        start: &EvalStart,
    ) -> Result<Self, DriverError> {
        lead.bind()?;
        let stream = Arc::clone(&lead.stream);
        let inputs = held.eval_inputs(&stream, start.table.bins(), start.table.raw())?;
        let (objective, judge) = (&model.params.objective, start.judge);
        let metric = judge.map(|j| j.metric);
        let (y, weight) = judge.map_or((start.data.y, start.data.weight), |j| (j.y, j.weight));
        let units = judge.and_then(|j| j.units);
        let (classes, k, nq) = (objective.is_classes(), model.n_targets, model.n_quantiles());
        let shares: Vec<f64> = match objective {
            Objective::Quantile(levels) => (0..nq).map(|q| share(levels, q)).collect(),
            _ => vec![],
        };
        // Only a metric needs the forecasts on the scale of the targets.
        let sizes: &[f32] = match metric {
            Some(_) if !classes => &model.sizes,
            _ => &[],
        };
        let events = units.map_or(&[][..], |u| &u.events);
        let flat: Vec<u8> = events.iter().flatten().map(|&b| b.into()).collect();
        let buffers = Buffers {
            y: upload(&stream, y)?,
            weight: weight.map(|w| upload(&stream, w)).transpose()?,
            shares: some(&stream, &shares)?,
            sizes: some(&stream, sizes)?,
            center: some(&stream, units.map_or(&[][..], |u| &u.center))?,
            scale: some(&stream, units.map_or(&[][..], |u| &u.scale))?,
            events: some(&stream, &flat)?,
        };
        let items = start.pred.len() / (k * nq);
        let job = EvalJob {
            y: address(&buffers.y, &stream),
            weight: maybe(&buffers.weight, &stream),
            levels: lead.levels(),
            shares: maybe(&buffers.shares, &stream),
            sizes: maybe(&buffers.sizes, &stream),
            center: maybe(&buffers.center, &stream),
            scale: maybe(&buffers.scale, &stream),
            events: maybe(&buffers.events, &stream),
            kind: kind(objective, metric),
            classes: classes.into(),
            n: items as u32,
            horizon: model.horizon as u32,
            k: k as u32,
            nq: nq as u32,
            n_events: events.len() as u32,
            order: units.map_or(0, |u| u.order.into()),
            delta: match objective {
                Objective::Bid(smoothing) => *smoothing,
                _ => objective.bound(),
            },
            unused: 0,
        };
        let groups = match start.per_output {
            true => k * if classes { 1 } else { nq },
            false => 0,
        };
        Ok(Self {
            inputs,
            rows: start.table.n_rows(),
            pred: upload(&stream, start.pred)?,
            given: match metric {
                // SAFETY: written before it is read.
                Some(_) => Some(unsafe { room(&stream, start.pred.len()) }?),
                None => None,
            },
            kept: match metric {
                Some(_) if groups > 0 => Some(upload(&stream, start.pred)?),
                _ => None,
            },
            metric,
            groups,
            job,
            _buffers: buffers,
            stream,
        })
    }

    /// Starts to add a tree of this stage to the forecasts.
    pub fn add(
        &self,
        lead: &Part,
        table: &Table,
        tree: &Tree,
        stage: usize,
    ) -> Result<(), DriverError> {
        let pred = address(&self.pred, &self.stream);
        let (bins, raw) = (&self.inputs.0, &self.inputs.1);
        lead.add_into(table, tree, stage, bins, raw, pred, self.rows)
    }

    /// Blocks of the sums.
    fn chunks(&self) -> usize {
        (self.job.n as usize).div_ceil(CHUNK)
    }

    /// Starts the sums of the forecasts at `from`: those of all outputs, and then those of every group. Each
    /// has a sum and a denominator for every block.
    fn sums(&self, lead: &Part, from: u64, groups: usize) -> Result<CudaSlice<f64>, DriverError> {
        lead.bind()?;
        let chunks = self.chunks();
        // SAFETY: the kernel writes all of it.
        let mut out = unsafe { room::<f64>(&self.stream, 2 * chunks * (1 + groups)) }?;
        let mut pass = |n_groups: usize, ordered: u32, at: usize| {
            let mut pred = from;
            if let Some(given) = &self.given {
                pred = address(given, &self.stream);
                launch!(
                    self.stream,
                    lead.kernels.eval_forecasts,
                    blocks(self.job.n as usize),
                    &self.job,
                    &from,
                    &ordered,
                    &pred
                )?;
            }
            let to = address(&out.slice_mut(at..), &self.stream);
            launch!(
                self.stream,
                lead.kernels.eval_sums,
                (chunks, n_groups),
                &self.job,
                &lead.classes,
                &pred,
                &(n_groups as u32),
                &(CHUNK as u32),
                &to
            )
        };
        pass(1, 1, 0)?;
        if groups > 0 {
            // A group only counts its own forecasts, so quantiles and targets are not put in order.
            pass(groups, 0, 2 * chunks)?;
        }
        Ok(out)
    }

    /// Starts to judge the forecasts.
    pub fn judge(&self, lead: &Part) -> Result<CudaSlice<f64>, DriverError> {
        self.sums(lead, address(&self.pred, &self.stream), self.groups)
    }

    /// Waits for `judge`, and adds up its blocks.
    pub fn score(&self, out: CudaSlice<f64>) -> Result<Score, DriverError> {
        let found = super::device::download(&self.stream, &out);
        bound(&self.stream, out);
        let mut sums = found?
            .chunks(2 * self.chunks())
            .map(|blocks| {
                let pairs = blocks.as_chunks::<2>().0.iter();
                pairs.fold((0.0, 0.0), |(sum, n), b| (sum + b[0], n + b[1]))
            })
            .collect::<Vec<_>>()
            .into_iter();
        let all = overall(
            self.metric,
            sums.next().expect("there are sums of all outputs"),
        );
        let groups = sums.map(|(sum, n)| (sum / n, n)).collect();
        Ok(Score { all, groups })
    }

    /// Starts to keep the forecasts of the groups that are at their best.
    pub fn keep(&mut self, lead: &Part, better: &[bool]) -> Result<(), DriverError> {
        let Some(kept) = &mut self.kept else {
            return Ok(());
        };
        lead.bind()?;
        let better: Vec<u32> = better.iter().map(|&b| b.into()).collect();
        let better = upload(&self.stream, &better)?;
        launch!(
            self.stream,
            lead.kernels.eval_keep,
            blocks(self.job.n as usize),
            &self.job,
            &self.pred,
            &better,
            kept
        )
    }

    /// The metric of the forecasts that `keep` has kept.
    pub fn judge_kept(&self, lead: &Part) -> Result<f64, DriverError> {
        let kept = self
            .kept
            .as_ref()
            .expect("a metric with groups keeps forecasts");
        let out = self.sums(lead, address(kept, &self.stream), 0)?;
        Ok(self.score(out)?.all)
    }
}
