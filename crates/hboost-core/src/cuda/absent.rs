//! Stands in for the GPU in builds without the feature `cuda`. There is never a `Gpu`.

use super::{Start, Tuning, Values};
use crate::booster::Model;
use crate::grower::{Cell, Column, Grower, Node, Table, Tree};
use crate::leaves::LeafFit;

pub(crate) enum Gpu {}

pub(crate) enum Filled {}

pub(crate) enum Trainer {}

impl Gpu {
    pub fn new(_: &Table, _: usize, _: usize, _: Tuning) -> Result<Self, String> {
        Err("this build of hBoost only trains on the CPU".into())
    }

    pub fn begin_tree(&mut self) {
        match *self {}
    }

    pub fn error(&self) -> Option<String> {
        match *self {}
    }

    pub fn is_worth(&self, _: usize, _: usize) -> bool {
        match *self {}
    }

    pub fn start<const W: usize>(&mut self, _: &Table, _: &[Column], _: &[u32], _: Values<W>) {
        match *self {}
    }

    pub fn finish(&mut self) -> Option<Filled> {
        match *self {}
    }
}

impl Filled {
    pub fn read<const W: usize>(&self, _: usize, _: &mut [Cell<W>]) {
        match *self {}
    }
}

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
        _: usize,
        _: &[[f32; W]],
        _: &[f32],
        _: Vec<u32>,
    ) -> Option<(Vec<Node>, Vec<LeafFit>, Vec<f64>)> {
        match *self {}
    }

    pub fn add_tree(&mut self, _: &Table, _: &Tree, _: usize) {
        match *self {}
    }

    pub fn loss(&mut self) -> f64 {
        match *self {}
    }
}
