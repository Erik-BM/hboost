use crate::{ensure, Result};

/// `n_samples` windows of `length` steps over one row-major `(rows, features)` buffer.
/// Window `i` starts at row `i * stride`, so overlapping windows share storage and
/// independent windows are simply `stride == length`.
#[derive(Debug, Clone)]
pub struct Windows {
    pub(crate) values: Vec<f32>,
    pub(crate) n_features: usize,
    pub(crate) n_samples: usize,
    pub(crate) length: usize,
    pub(crate) stride: usize,
}

impl Windows {
    /// NaN marks a missing value; infinities are rejected.
    pub fn new(
        values: Vec<f32>,
        n_features: usize,
        n_samples: usize,
        length: usize,
        stride: usize,
    ) -> Result<Self> {
        ensure!(
            n_features > 0 && n_samples > 0 && length > 0,
            "windows must not be empty"
        );
        ensure!(
            (1..=length).contains(&stride),
            "stride must be between 1 and the window length"
        );
        let rows = (n_samples - 1) * stride + length;
        ensure!(rows < u32::MAX as usize, "too many time steps");
        ensure!(
            values.len() == rows * n_features,
            "expected {rows} rows x {n_features} features, got {} values",
            values.len()
        );
        ensure!(
            !values.iter().any(|v| v.is_infinite()),
            "inputs must not contain infinities"
        );
        Ok(Self {
            values,
            n_features,
            n_samples,
            length,
            stride,
        })
    }

    pub(crate) fn n_rows(&self) -> usize {
        self.values.len() / self.n_features
    }

    pub(crate) fn at(&self, row: usize, feature: usize) -> f32 {
        self.values[row * self.n_features + feature]
    }

    /// The same windows, each with storage of its own.
    pub(crate) fn unshared(&self) -> Self {
        let width = self.length * self.n_features;
        let values = (0..self.n_samples)
            .flat_map(|i| &self.values[i * self.stride * self.n_features..][..width])
            .copied()
            .collect();
        Self {
            values,
            stride: self.length,
            ..*self
        }
    }

    /// Row of the last step of window `i`.
    pub(crate) fn end(&self, i: usize) -> usize {
        i * self.stride + self.length - 1
    }

    /// The largest offset at which `row` appears inside any window.
    pub(crate) fn max_offset(&self, row: usize) -> usize {
        let first = (row + 1).saturating_sub(self.length).div_ceil(self.stride);
        row - first * self.stride
    }
}
