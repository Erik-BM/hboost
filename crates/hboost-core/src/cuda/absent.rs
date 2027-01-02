//! Stands in for the GPU in builds without the feature `cuda`. There is never a `Trainer`.

use super::{Score, Start, Tuning};
use crate::binning::Binner;
use crate::booster::Model;
use crate::grower::{Grower, Node, Table, Tree};
use crate::leaves::LeafFit;
use crate::sampling::Draw;
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Kept {}

impl Kept {
    pub fn clear(&self) {}
}

pub(crate) enum Trainer {}

impl Trainer {
    pub fn new(_: Start, _: Tuning) -> Result<Self, String> {
        Err("this build of hBoost only trains on the CPU".into())
    }

    pub fn error(&self) -> Option<String> {
        match *self {}
    }

    pub fn fit_tree<const W: usize>(
        &mut self,
        _: &Model,
        _: &Grower<W>,
        _: &Draw<W>,
        _: usize,
        _: Arc<Vec<u32>>,
    ) -> Option<(Vec<Node>, Vec<LeafFit>, Vec<f64>)> {
        match *self {}
    }

    pub fn add_tree(&mut self, _: &Table, _: &Tree, _: usize, _: usize) {
        match *self {}
    }

    pub fn has_eval(&self) -> bool {
        match *self {}
    }

    pub fn add_eval(&mut self, _: &Table, _: &Tree, _: usize) {
        match *self {}
    }

    pub fn judge(&mut self) -> Option<Score> {
        match *self {}
    }

    pub fn keep(&mut self, _: &[bool]) {
        match *self {}
    }

    pub fn judge_kept(&mut self) -> Option<f64> {
        match *self {}
    }

    pub fn loss(&mut self) -> (f64, Option<Score>) {
        match *self {}
    }

    pub fn sample_forecasts(&mut self, _: &[usize]) -> Option<Vec<f32>> {
        match *self {}
    }

    pub fn set_forecasts(&mut self, _: &[Binner]) {
        match *self {}
    }
}
