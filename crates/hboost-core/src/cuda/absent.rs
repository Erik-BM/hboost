//! Stands in for the GPU in builds without the feature `cuda`. There is never a `Gpu`.

use super::{Tuning, Values};
use crate::grower::{Cell, Column, Table};

pub(crate) enum Gpu {}

pub(crate) enum Filled {}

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
