//! Channels with their bin edges.

use crate::binning::Binner;
use crate::data::Windows;
use crate::features::Channel;
use crate::params::Params;
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

/// Values examined per set of bin edges.
pub(crate) const BIN_SAMPLE: usize = 200_000;

/// A channel with its bin edges, one set per phase of the training stride.
///
/// With stride `k`, a given lag only ever reads buffer rows of one phase modulo `k`. When a
/// window is taken every 24 hours, each lag is tied to one hour of the day, and that hour
/// deserves edges of its own. Columns that move with the forecast step cross phases and need
/// edges that mean the same everywhere, i.e. a single set.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct BinnedChannel {
    pub channel: Channel,
    pub binners: Vec<Binner>,
}

impl BinnedChannel {
    pub fn fit(channel: Channel, x: &Windows, phases: usize, params: &Params) -> Self {
        let values = channel.compute(x);
        let fit_phase = |phase: usize| {
            let offsets: Vec<usize> = (channel.window - 1..x.length)
                .filter(|o| o % phases == phase)
                .collect();
            let total = x.n_samples * offsets.len();
            // Sample (window, offset) pairs rather than buffer rows, so that every value counts
            // as often as the trees will see it.
            let pick = |j: usize| values[j / offsets.len() * x.stride + offsets[j % offsets.len()]];
            let sample = if total <= BIN_SAMPLE {
                (0..total).map(pick).collect()
            } else {
                let mut rng = Rng::new(params.seed);
                (0..BIN_SAMPLE).map(|_| pick(rng.below(total))).collect()
            };
            Binner::fit(sample, params.max_bins)
        };
        Self {
            channel,
            binners: (0..phases).into_par_iter().map(fit_phase).collect(),
        }
    }

    /// The channel's values and their bins. `x` must have a stride that keeps phases apart, see
    /// `aligned`.
    pub fn apply(&self, x: &Windows) -> (Vec<u8>, Vec<f32>) {
        let values = self.channel.compute(x);
        // Rows cycle through the phases from the start of every stride.
        let bins = values
            .chunks(x.stride)
            .flat_map(|row| row.iter().zip(self.binners.iter().cycle()))
            .map(|(&v, binner)| binner.bin(v))
            .collect();
        (bins, values)
    }

    /// Bin count of the column that reads window offset `offset`.
    pub fn n_bins(&self, offset: usize) -> usize {
        self.binners[offset % self.binners.len()].n_bins()
    }
}

/// `x` itself if every buffer row has one phase of the channels' edges, else an unshared copy.
pub(crate) fn aligned<'a>(x: &'a Windows, channels: &[BinnedChannel]) -> Cow<'a, Windows> {
    let phases = channels.iter().map(|c| c.binners.len()).max().unwrap_or(1);
    if x.stride.is_multiple_of(phases) || x.stride == x.length {
        Cow::Borrowed(x)
    } else {
        Cow::Owned(x.unshared())
    }
}
