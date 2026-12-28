/// SplitMix64: small, fast and good enough for sampling.
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The `k`-th of several streams with the same seed; the first one is that of `new`. All streams
    /// walk the same circle of states, so each has to start at an unrelated place on it.
    pub fn stream(seed: u64, k: u64) -> Self {
        match k {
            0 => Self::new(seed),
            _ => Self(Self(seed ^ k.wrapping_mul(0xD6E8_FEB8_6659_FD93)).next()),
        }
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }

    /// In (0, 1].
    pub fn unit(&mut self) -> f64 {
        ((self.next() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal.
    pub fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.unit().ln()).sqrt();
        radius * (std::f64::consts::TAU * self.unit()).cos()
    }

    /// `k` distinct indices out of `n`, ascending.
    pub fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        for i in 0..k.min(n) {
            let j = i + self.below(n - i);
            idx.swap(i, j);
        }
        idx.truncate(k);
        idx.sort_unstable();
        idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_do_not_repeat_each_other() {
        for seed in [0, 1, 42] {
            let mut seen = std::collections::HashSet::new();
            for k in 0..200 {
                let mut rng = Rng::stream(seed, k);
                assert!((0..1000).all(|_| seen.insert(rng.next())), "stream {k}");
            }
        }
        assert_eq!(Rng::stream(7, 0).next(), Rng::new(7).next());
    }
}
