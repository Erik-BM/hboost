//! What training does with the inputs before the first tree, kept so that it can train several times.

use crate::booster::{FitData, Model};
use crate::cuda::Kept;
use crate::data::Windows;
use crate::grower::Table;
use crate::metric::EvalUnits;
use crate::params::{Objective, Params, Strategy};
use crate::{ensure, Result};

/// The binned inputs of training and evaluation data. `fit_prepared` trains from them with any
/// parameters that agree in those that shape them, and gives the same model as `fit`.
pub struct Prepared {
    shaping: Shaping,
    train_shape: Shape,
    eval_shape: Option<Shape>,
    /// The bins of every channel. What depends on the targets or the other parameters is still empty.
    pub(crate) model: Model,
    pub(crate) train: Table,
    pub(crate) eval: Option<Table>,
    /// What `eval_metric` needs to judge in the units of the user.
    pub(crate) units: Option<EvalUnits>,
    /// What trainings on the GPU share.
    pub(crate) gpu: Kept,
}

impl Prepared {
    pub fn new(params: &Params, train: &FitData, eval: Option<&FitData>) -> Result<Self> {
        params.validate(train)?;
        let model = Model::binned(params, train)?;
        if let Some(e) = eval {
            params.validate(e)?;
            ensure!(
                e.horizon == train.horizon && e.n_targets == train.n_targets,
                "eval targets differ in shape from training"
            );
            model.check_inputs(e.x, e.future)?;
        }
        let table = |d: &FitData| model.table(d.x, d.future, None);
        let (train_table, eval_table) = (table(train), eval.map(table));
        Ok(Self {
            shaping: Shaping::of(params),
            train_shape: Shape::of(train),
            eval_shape: eval.map(Shape::of),
            train: train_table,
            eval: eval_table,
            units: None,
            model,
            gpu: Kept::default(),
        })
    }

    /// Makes `eval_metric` judge in these units instead of those of the evaluation data.
    pub fn judge_in(&mut self, units: EvalUnits) -> Result<()> {
        let shape = self.eval_shape.as_ref();
        ensure!(shape.is_some(), "there is no evaluation data to judge");
        let shape = shape.unwrap();
        let windows = shape.x[1] * shape.n_targets;
        let targets = windows * shape.horizon;
        let fits = |n: usize, want: usize| n == 0 || n == want;
        ensure!(
            fits(units.y.len(), targets)
                && units
                    .weight
                    .as_ref()
                    .is_none_or(|w| w.len() == units.y.len())
                && fits(units.center.len(), windows)
                && units.scale.len() == units.center.len(),
            "the units do not have the shape of the evaluation data"
        );
        self.units = Some(units);
        Ok(())
    }

    /// Refuses parameters and data that would have been prepared differently. The values of the
    /// inputs are not compared.
    pub(crate) fn check(
        &self,
        params: &Params,
        train: &FitData,
        eval: Option<&FitData>,
    ) -> Result<()> {
        if let Some(name) = self.shaping.differs(&Shaping::of(params)) {
            return Err(crate::Error(format!(
                "{name} differs from what the data was prepared with"
            )));
        }
        ensure!(
            Shape::of(train) == self.train_shape,
            "the training data differs in shape from what was prepared"
        );
        ensure!(
            eval.map(Shape::of) == self.eval_shape,
            "the evaluation data differs in shape from what was prepared"
        );
        Ok(())
    }
}

/// The parameters that the bins and tables depend on.
struct Shaping {
    max_bins: usize,
    seed: u64,
    strategy: Strategy,
    rolling_windows: Vec<usize>,
    rolling_stats: Vec<crate::Stat>,
    seasonal_lags: Vec<usize>,
    neighbors: (usize, usize),
    /// Whether the values behind the bins are kept.
    lines: bool,
    objective: Objective,
}

impl Shaping {
    fn of(p: &Params) -> Self {
        Self {
            max_bins: p.max_bins,
            seed: p.seed,
            strategy: p.strategy,
            rolling_windows: p.rolling_windows.clone(),
            rolling_stats: p.rolling_stats.clone(),
            seasonal_lags: p.seasonal_lags.clone(),
            neighbors: p.neighbors,
            lines: p.linear_leaves || p.extrapolate,
            objective: p.objective.clone(),
        }
    }

    /// The name of a parameter in which `other` differs.
    fn differs(&self, other: &Self) -> Option<&'static str> {
        [
            ("max_bins", self.max_bins == other.max_bins),
            ("seed", self.seed == other.seed),
            ("strategy", self.strategy == other.strategy),
            (
                "rolling_windows",
                self.rolling_windows == other.rolling_windows,
            ),
            ("rolling_stats", self.rolling_stats == other.rolling_stats),
            ("seasonal_lags", self.seasonal_lags == other.seasonal_lags),
            ("neighbors", self.neighbors == other.neighbors),
            ("linear_leaves or extrapolate", self.lines == other.lines),
            ("objective", self.objective == other.objective),
        ]
        .into_iter()
        .find_map(|(name, same)| (!same).then_some(name))
    }
}

#[derive(PartialEq)]
struct Shape {
    /// Features, windows, length and stride.
    x: [usize; 4],
    future: Option<[usize; 4]>,
    horizon: usize,
    n_targets: usize,
}

impl Shape {
    fn of(d: &FitData) -> Self {
        let of = |w: &Windows| [w.n_features, w.n_samples, w.length, w.stride];
        Self {
            x: of(d.x),
            future: d.future.map(of),
            horizon: d.horizon,
            n_targets: d.n_targets,
        }
    }
}
