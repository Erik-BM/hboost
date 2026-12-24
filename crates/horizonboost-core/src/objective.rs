use crate::params::Objective;

impl Objective {
    pub(crate) fn n_quantiles(&self) -> usize {
        match self {
            Objective::Quantile(q) => q.len(),
            _ => 1,
        }
    }

    /// The quantile targeted by output `d`, for losses whose optimum is a quantile.
    pub(crate) fn quantile(&self, d: usize) -> Option<f32> {
        match self {
            Objective::Quantile(q) => Some(q[d % q.len()]),
            Objective::L1 => Some(0.5),
            _ => None,
        }
    }

    /// Derivative of the loss with respect to `pred`; the second derivative is taken as 1.
    pub(crate) fn gradient(&self, pred: f32, y: f32, d: usize) -> f32 {
        let r = pred - y;
        match (self, self.quantile(d)) {
            (_, Some(q)) => match r {
                r if r > 0.0 => 1.0 - q,
                r if r < 0.0 => -q,
                _ => 0.0,
            },
            (Objective::Huber(delta), _) => r.clamp(-delta, *delta),
            _ => r,
        }
    }

    pub(crate) fn loss(&self, pred: f32, y: f32, d: usize) -> f64 {
        let r = (pred - y) as f64;
        match self {
            Objective::L2 => r * r,
            Objective::L1 => r.abs(),
            Objective::Huber(delta) => {
                let delta = *delta as f64;
                if r.abs() <= delta {
                    0.5 * r * r
                } else {
                    delta * (r.abs() - 0.5 * delta)
                }
            }
            Objective::Quantile(q) => {
                let q = q[d % q.len()] as f64;
                (-q * r).max((1.0 - q) * r)
            }
        }
    }

    /// Slope (before shrinkage) of the residuals in `(residual, z, weight)` with the first-order
    /// loss it removes and the total weight. Residuals and `z` are centred, so an offset that the
    /// points share does not tilt the line.
    pub(crate) fn slope(&self, d: usize, points: &[(f32, f32, f32)]) -> (f64, f64, f64) {
        let total: f64 = points.iter().map(|p| p.2 as f64).sum();
        if total <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let mut res: Vec<(f32, f32)> = points.iter().map(|p| (p.0, p.2)).collect();
        let level = self.best_constant(d, &mut res).0 as f32;
        let middle = points.iter().map(|p| p.1 as f64 * p.2 as f64).sum::<f64>() / total;
        let centred = points
            .iter()
            .map(|&(r, z, w)| (r - level, z - middle as f32, w));
        let (mut pull, mut zz) = (0.0, 0.0);
        for (r, z, w) in centred.clone() {
            pull -= (w * z * self.gradient(0.0, r, d)) as f64;
            zz += (w * z * z) as f64;
        }
        if zz <= 0.0 {
            return (0.0, 0.0, total);
        }
        let slope = if self.quantile(d).is_some() {
            // |r - b z| = |z| |r / z - b|, so the best slope is a weighted median of the ratios.
            // The least-squares slope finds the point that the line turns around.
            let start = (centred
                .clone()
                .map(|(r, z, w)| (w * z * r) as f64)
                .sum::<f64>()
                / zz) as f32;
            let mut level: Vec<(f32, f32)> = centred
                .clone()
                .map(|(r, z, w)| (r - start * z, w))
                .collect();
            let level = Objective::L1.best_constant(0, &mut level).0 as f32;
            let mut ratios: Vec<(f32, f32)> = centred
                .filter(|p| p.1 != 0.0)
                .map(|(r, z, w)| ((r - level) / z, w * z.abs()))
                .collect();
            Objective::L1.best_constant(0, &mut ratios).0
        } else {
            pull / zz
        };
        (slope, slope * pull, total)
    }

    /// Best constant (before shrinkage) for `(residual, weight)` pairs, with the total weight.
    pub(crate) fn best_constant(&self, d: usize, res: &mut [(f32, f32)]) -> (f64, f64) {
        let total: f64 = res.iter().map(|r| r.1 as f64).sum();
        if total <= 0.0 {
            return (0.0, 0.0);
        }
        if let Some(q) = self.quantile(d) {
            res.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let goal = q as f64 * total * (1.0 - 1e-7);
            let mut seen = 0.0;
            for &(v, w) in res.iter() {
                seen += w as f64;
                if seen >= goal && w > 0.0 {
                    return (v as f64, total);
                }
            }
        }
        let clip = |v: f32| match self {
            Objective::Huber(delta) => v.clamp(-delta, *delta),
            _ => v,
        };
        (
            res.iter()
                .map(|&(v, w)| clip(v) as f64 * w as f64)
                .sum::<f64>()
                / total,
            total,
        )
    }
}
