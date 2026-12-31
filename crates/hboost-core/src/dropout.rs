//! DART: every round leaves some earlier ones out, and both then share what was left to explain.

use crate::grower::Tree;
use crate::params::Params;
use crate::rng::Rng;

pub(crate) struct Dropout {
    rate: f64,
    max: usize,
    rng: Rng,
    /// What the trees of every round are multiplied by.
    pub factors: Vec<f32>,
}

impl Dropout {
    pub fn new(params: &Params) -> Self {
        Self {
            rate: params.drop_rate as f64,
            max: params.max_drop,
            // A stream that no stage of a round draws from.
            rng: Rng::stream(params.seed, u64::MAX),
            factors: vec![],
        }
    }

    /// The earlier rounds to leave out of the next one, ascending.
    pub fn draw(&mut self) -> Vec<usize> {
        if self.rate == 0.0 {
            return vec![];
        }
        let (rate, rng) = (self.rate, &mut self.rng);
        let mut out: Vec<usize> = (0..self.factors.len())
            .filter(|_| rng.unit() <= rate)
            .collect();
        if self.max > 0 && out.len() > self.max {
            let kept = self.rng.choose(out.len(), self.max);
            out = kept.into_iter().map(|i| out[i]).collect();
        }
        out
    }
}

/// `tree` with everything it adds to a forecast multiplied by `factor`.
pub(crate) fn scaled(tree: &Tree, factor: f32) -> Tree {
    let mut tree = tree.clone();
    scale(&mut tree, factor);
    tree
}

pub(crate) fn scale(tree: &mut Tree, factor: f32) {
    let values = tree.values.iter_mut().chain(&mut tree.slopes);
    values.for_each(|v| *v *= factor);
}
