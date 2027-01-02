use crate::params::{ClassLoss, Objective};

/// Steps towards the best constant for the Huber loss; a few suffice from the median.
const HUBER_STEPS: usize = 50;

/// Cells for the best constant bid per width of its sigmoid, and the most of them.
const CELLS_PER_WIDTH: f64 = 16.0;
const MOST_CELLS: f64 = 2048.0;
/// Further from the threshold, in widths of the sigmoid, it does not change any more.
const FAR: f64 = 50.0;

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// First and second derivative by `pred` of the loss of the bid `exp(pred)` at the threshold
/// `exp(y)`. The second one is at least the bid, as the exact one can turn negative.
pub(crate) fn bid_terms(pred: f32, y: f32, s: f32) -> (f32, f32) {
    let (p, y, s) = (pred as f64, y as f64, s as f64);
    let z = ((y - p) / s).clamp(-FAR, FAR);
    let (b, sigma) = (p.exp(), sigmoid(z));
    let q = sigma * sigmoid(-z);
    let g = -b * (sigma - q / s);
    let h = -b * (sigma - 2.0 * q / s + q * (1.0 - 2.0 * sigma) / (s * s));
    (g as f32, (h.max(b) as f32).max(f32::MIN_POSITIVE))
}

/// The logarithm of the bid that earns the most from `(log threshold, weight)` pairs, with the total
/// weight. Pairs that are close to each other count together.
fn best_bid(s: f32, res: &[(f32, f32)]) -> (f64, f64) {
    let seen = || {
        let counted = res.iter().filter(|r| r.1 > 0.0);
        counted.map(|&(v, w)| (v as f64, w as f64))
    };
    let (mut min, mut max, mut total) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
    for (v, w) in seen() {
        (min, max, total) = (min.min(v), max.max(v), total + w);
    }
    if total <= 0.0 {
        return (0.0, 0.0);
    }
    let s = s as f64;
    let n = ((max - min) / (s / CELLS_PER_WIDTH))
        .ceil()
        .clamp(1.0, MOST_CELLS);
    let (width, n) = ((max - min) / n, n as usize);
    let mut cells = vec![(0.0, 0.0); n];
    for (v, w) in seen() {
        // A width of zero puts everything into the only cell.
        let cell = &mut cells[(((v - min) / width) as usize).min(n - 1)];
        (cell.0, cell.1) = (cell.0 + w, cell.1 + w * v);
    }
    cells.retain(|c| c.0 > 0.0);
    cells.iter_mut().for_each(|c| c.1 /= c.0);
    // The best bid on one threshold lies this far below it.
    let below = s * ((1.0 - s) / s).ln();
    let (mut best, mut most) = (0.0, f64::NEG_INFINITY);
    for i in 0..n {
        let p = min + (i as f64 + 0.5) * width - below;
        let accepted = cells.iter().map(|&(w, v)| w * sigmoid((v - p) / s));
        // Relative to the highest threshold, so that no bid overflows.
        let revenue = (p - max).exp() * accepted.sum::<f64>();
        if revenue > most {
            (best, most) = (p, revenue);
        }
    }
    (best, total)
}

/// Logarithm of the sum of the exponentials.
fn normaliser(scores: &[f32]) -> f32 {
    let top = scores.iter().copied().fold(f32::MIN, f32::max);
    top + scores.iter().map(|s| (s - top).exp()).sum::<f32>().ln()
}

/// Scores of the classes into probabilities.
pub(crate) fn softmax(scores: &mut [f32]) {
    let total = normaliser(scores);
    scores.iter_mut().for_each(|s| *s = (*s - total).exp());
}

impl Objective {
    pub(crate) fn n_quantiles(&self) -> usize {
        match self {
            Objective::Quantile(q) => q.len(),
            Objective::Classes { weights, .. } => weights.len(),
            _ => 1,
        }
    }

    pub(crate) fn is_classes(&self) -> bool {
        matches!(self, Objective::Classes { .. })
    }

    /// Whether the loss has second derivatives of its own, which `terms` gives.
    pub(crate) fn has_terms(&self) -> bool {
        matches!(self, Objective::Classes { .. } | Objective::Bid(_))
    }

    /// First and second derivative of the loss for one target, with respect to every score. Those
    /// of a bid are divided by `unit`.
    pub(crate) fn terms(&self, scores: &[f32], y: f32, unit: f32, out: &mut [(f32, f32)]) {
        match *self {
            Objective::Bid(s) => {
                let (g, h) = bid_terms(scores[0], y, s);
                out[0] = (g / unit, h / unit);
            }
            _ => self.class_terms(scores, y, out),
        }
    }

    /// First and second derivative of the loss with respect to the score of every class. The
    /// second one is an upper bound where the exact one could turn negative.
    pub(crate) fn class_terms(&self, scores: &[f32], y: f32, out: &mut [(f32, f32)]) {
        let Objective::Classes { loss, weights } = self else {
            unreachable!("only classes have terms");
        };
        let (y, total) = (y as usize, normaliser(scores));
        let p = |c: usize| (scores[c] - total).exp();
        let weight = weights[y];
        // How far the loss is from the log loss, whose derivative is `p - 1` for the true class.
        let (pull, extra) = match *loss {
            ClassLoss::LogLoss => (1.0, None),
            ClassLoss::Focal(gamma) => {
                let (p, rest) = (p(y), (1.0 - p(y)).max(1e-6));
                let ln = scores[y] - total;
                (
                    rest.powf(gamma) - gamma * p * rest.powf(gamma - 1.0) * ln,
                    None,
                )
            }
            ClassLoss::OppositePenalty(mu) | ClassLoss::WrongSide(mu) => {
                (1.0, (y != 1).then(|| (mu, 2 - y)))
            }
        };
        // How fast the penalty on the wrong side grows with the score of class `c`.
        let push = |c: usize, wrong: usize| match loss {
            ClassLoss::WrongSide(_) if c == wrong => p(wrong),
            ClassLoss::WrongSide(_) => {
                -p(wrong) * (scores[c] - normaliser(&[scores[1], scores[y]])).exp()
            }
            _ => p(wrong) * (f32::from(c == wrong) - p(c)),
        };
        for (c, out) in out.iter_mut().enumerate() {
            let own = p(c);
            let mut g = pull * (own - f32::from(c == y));
            let mut h = pull * own * (1.0 - own);
            if let Some((mu, wrong)) = extra {
                g += mu * push(c, wrong);
                h *= 1.0 + mu;
            }
            *out = (weight * g, weight * h.max(1e-6));
        }
    }

    /// Loss of the scores of one target and the weight of its class.
    pub(crate) fn class_loss(&self, scores: &[f32], y: f32) -> (f64, f64) {
        let Objective::Classes { loss, weights } = self else {
            unreachable!("only classes have a class loss");
        };
        let (y, total) = (y as usize, normaliser(scores));
        let ln = (scores[y] - total) as f64;
        let value = match *loss {
            ClassLoss::LogLoss => -ln,
            ClassLoss::Focal(gamma) => -(1.0 - ln.exp()).max(0.0).powf(gamma as f64) * ln,
            ClassLoss::OppositePenalty(_) | ClassLoss::WrongSide(_) if y == 1 => -ln,
            ClassLoss::OppositePenalty(mu) => {
                mu as f64 * ((scores[2 - y] - total) as f64).exp() - ln
            }
            ClassLoss::WrongSide(mu) => {
                let right = normaliser(&[scores[1], scores[y]]);
                -(mu as f64) * (right - total) as f64 - ln
            }
        };
        let weight = weights[y] as f64;
        (weight * value, weight)
    }

    /// The quantile targeted by output `d`, for losses whose optimum is a quantile.
    pub(crate) fn quantile(&self, d: usize) -> Option<f32> {
        match self {
            Objective::Quantile(q) => Some(q[d % q.len()]),
            Objective::L1 | Objective::Mape => Some(0.5),
            _ => None,
        }
    }

    /// Errors pull with at most this force, for losses whose optimum is a mean.
    pub(crate) fn bound(&self) -> f32 {
        match self {
            Objective::Huber(delta) => *delta,
            _ => f32::INFINITY,
        }
    }

    /// What the error at a target counts, next to its weight.
    pub(crate) fn importance(&self, y: f32) -> f32 {
        match self {
            Objective::Mape => 1.0 / y.abs().max(1.0),
            _ => 1.0,
        }
    }

    /// `lambda_l1` on the scale of `gradient`, which is half the derivative of absolute errors.
    pub(crate) fn l1_penalty(&self, lambda: f64) -> f64 {
        match self {
            Objective::L1 | Objective::Mape => 0.5 * lambda,
            _ => lambda,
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
            Objective::Mape => r.abs() * self.importance(y) as f64,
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
            Objective::Classes { .. } => unreachable!("see class_loss"),
            Objective::Bid(s) => {
                let (p, y) = (pred as f64, y as f64);
                -p.exp() * sigmoid((y - p) / *s as f64)
            }
        }
    }

    /// Slopes (before shrinkage) of the residuals in `(residuals, z, weights)` with the first-order
    /// loss they remove and the total weights, for several outputs at once. Residuals and `z` are
    /// centred, so an offset that the points share does not tilt the line. Not for quantiles.
    ///
    /// Every output is added up in the order of the points, so its slope does not depend on `L`.
    pub(crate) fn slopes<const L: usize>(
        &self,
        points: impl Iterator<Item = ([f32; L], f32, [f32; L])> + Clone,
    ) -> [(f64, f64, f64); L] {
        let bound = self.bound();
        let (mut total, mut level, mut middle) = ([0.0_f64; L], [0.0_f64; L], [0.0_f64; L]);
        for (r, z, w) in points.clone() {
            for l in 0..L {
                let weight = w[l] as f64;
                total[l] += weight;
                level[l] += r[l].clamp(-bound, bound) as f64 * weight;
                middle[l] += z as f64 * weight;
            }
        }
        let level: [f32; L] = std::array::from_fn(|l| (level[l] / total[l]) as f32);
        let middle: [f32; L] = std::array::from_fn(|l| (middle[l] / total[l]) as f32);
        let (mut pull, mut zz) = ([0.0_f64; L], [0.0_f64; L]);
        for (r, z, w) in points {
            for l in 0..L {
                let (r, z) = (r[l] - level[l], z - middle[l]);
                pull[l] -= (w[l] * z * (0.0 - r).clamp(-bound, bound)) as f64;
                zz[l] += (w[l] * z * z) as f64;
            }
        }
        std::array::from_fn(|l| slope_of(pull[l], zz[l], total[l]))
    }

    /// `slopes` of output `d` for the loss of a quantile.
    pub(crate) fn quantile_slope(&self, d: usize, points: &[(f32, f32, f32)]) -> (f64, f64, f64) {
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
        let slope = Objective::L1.best_constant(0, &mut ratios).0;
        (slope, slope * pull, total)
    }

    /// `leaf_value` of several outputs at once, for `(residuals, weights)` pairs. Not for quantiles.
    pub(crate) fn leaf_values<const L: usize>(
        &self,
        points: impl Iterator<Item = ([f32; L], [f32; L])>,
        penalty: f64,
    ) -> [(f64, f64); L] {
        let bound = self.bound();
        let (mut sum, mut total) = ([0.0_f64; L], [0.0_f64; L]);
        for (r, w) in points {
            for l in 0..L {
                sum[l] += r[l].clamp(-bound, bound) as f64 * w[l] as f64;
                total[l] += w[l] as f64;
            }
        }
        std::array::from_fn(|l| level_of(sum[l], total[l], penalty))
    }

    /// `best_constant` when its absolute value costs `penalty`, given on the scale of `gradient`.
    pub(crate) fn leaf_value(&self, d: usize, res: &mut [(f32, f32)], penalty: f64) -> (f64, f64) {
        let (v, total) = self.best_constant(d, res);
        if penalty <= 0.0 || total <= 0.0 {
            return (v, total);
        }
        let Some(q) = self.quantile(d) else {
            return (towards_zero(v, penalty / total), total);
        };
        // The penalty pulls towards zero from both sides, which moves the level of the quantile.
        let mut at = |goal| value_at(res, goal);
        let goal = quantile_goal(q, total);
        let above = match goal > penalty {
            true => at(goal - penalty).unwrap_or(0.0),
            false => 0.0,
        };
        let below = at(goal + penalty).unwrap_or(0.0);
        (above.max(0.0) + below.min(0.0), total)
    }

    /// Best constant (before shrinkage) for `(residual, weight)` pairs, with the total weight.
    pub(crate) fn best_constant(&self, d: usize, res: &mut [(f32, f32)]) -> (f64, f64) {
        let total: f64 = res.iter().map(|r| r.1 as f64).sum();
        if total <= 0.0 {
            return (0.0, 0.0);
        }
        if let Some(q) = self.quantile(d) {
            if let Some(v) = value_at(res, quantile_goal(q, total)) {
                return (v, total);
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

    /// The constant with the least loss for `(target, weight)` pairs, with the total weight.
    /// `best_constant` finds it at once, except that for Huber it only takes one step from zero.
    pub(crate) fn center(&self, d: usize, res: &mut [(f32, f32)]) -> (f64, f64) {
        let delta = match *self {
            Objective::Huber(delta) => delta,
            Objective::Bid(s) => return best_bid(s, res),
            _ => return self.best_constant(d, res),
        };
        let (mut center, total) = Objective::L1.best_constant(0, &mut res.to_vec());
        sort(res); // Rounding in the sums below depends on the order.
        if total <= 0.0 {
            return (0.0, 0.0);
        }
        for _ in 0..HUBER_STEPS {
            let clip = |v: f32| (v as f64 - center).clamp(-delta as f64, delta as f64);
            let pull: f64 = res.iter().map(|&(v, w)| clip(v) * w as f64).sum();
            center += pull / total;
            if pull.abs() <= 1e-6 * delta as f64 * total {
                break;
            }
        }
        (center, total)
    }
}

/// `v` moved towards zero by `far`, but not past it.
pub(crate) fn towards_zero(v: f64, far: f64) -> f64 {
    v.signum() * (v.abs() - far).max(0.0)
}

/// The value with the most weight among `(value, weight)` pairs, with the total weight. Of several
/// it is the one nearest to the median, which is therefore the mode if no value repeats.
pub(crate) fn mode(res: &mut [(f32, f32)]) -> (f64, f64) {
    let (median, total) = Objective::L1.best_constant(0, &mut res.to_vec());
    sort(res);
    let (mut best, mut most) = (median, 0.0);
    for same in res.chunk_by(|a, b| a.0 == b.0) {
        let (value, weight) = (
            same[0].0 as f64,
            same.iter().map(|r| r.1 as f64).sum::<f64>(),
        );
        let nearer = (value - median).abs() < (best - median).abs();
        if weight > most || (weight == most && nearer) {
            (best, most) = (value, weight);
        }
    }
    (best, total)
}

/// What `slopes` returns for an output, given how strongly its points pull at the slope, how far they
/// are spread along the line, and their total weight.
pub(crate) fn slope_of(pull: f64, spread: f64, total: f64) -> (f64, f64, f64) {
    match (total > 0.0, spread > 0.0) {
        (true, true) => {
            let slope = pull / spread;
            (slope, slope * pull, total)
        }
        (true, false) => (0.0, 0.0, total),
        _ => (0.0, 0.0, 0.0),
    }
}

/// What `leaf_values` returns for an output, given the weighted sum of its residuals.
pub(crate) fn level_of(sum: f64, total: f64, penalty: f64) -> (f64, f64) {
    match total > 0.0 {
        true => (towards_zero(sum / total, penalty / total), total),
        false => (0.0, 0.0),
    }
}

/// Weight up to and including the quantile `q`, a little less to allow for rounding.
pub(crate) fn quantile_goal(q: f32, total: f64) -> f64 {
    q as f64 * total * (1.0 - 1e-7)
}

fn sort(res: &mut [(f32, f32)]) {
    res.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
}

/// So few values are sorted rather than divided further.
const FEW: usize = 32;

/// The least value at which the weights of `(value, weight)` pairs up to it add up to `goal`.
/// Reorders the pairs, but only sorts those around that value.
fn value_at(mut res: &mut [(f32, f32)], goal: f64) -> Option<f64> {
    let mut seen = 0.0;
    while res.len() > FEW {
        let middle = res.len() / 2;
        res.select_nth_unstable_by(middle, |a, b| a.0.total_cmp(&b.0));
        let (lower, upper) = res.split_at_mut(middle);
        let weight: f64 = lower.iter().map(|r| r.1 as f64).sum();
        if weight > 0.0 && seen + weight >= goal {
            res = lower;
        } else {
            seen += weight;
            res = upper;
        }
    }
    sort(res);
    let reached = res.iter().find(|r| {
        seen += r.1 as f64;
        seen >= goal && r.1 > 0.0
    });
    reached.map(|r| r.0 as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::booster::FitData;
    use crate::data::Windows;
    use crate::params::Params;
    use crate::prepared::Prepared;
    use crate::targets::Targets;

    #[test]
    fn a_quantile_does_not_need_sorted_values() {
        let mut rng = crate::rng::Rng::new(1);
        for n in [1, 2, 31, 32, 33, 100, 5000] {
            // Few distinct values, so that many repeat, and some that do not count.
            let mut res: Vec<(f32, f32)> = (0..n)
                .map(|_| {
                    let value = rng.below(n) as f32 - n as f32 / 3.0;
                    (value, rng.below(4) as f32 * 0.3)
                })
                .collect();
            res[n / 2].1 = 1.0;
            let mut sorted = res.clone();
            sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
            let total: f64 = res.iter().map(|r| r.1 as f64).sum();
            for share in [0.0, 1e-9, 0.1, 0.5, 0.9, 1.0 - 1e-7, 1.1] {
                let goal = share * total;
                let mut seen = 0.0;
                let want = sorted.iter().find(|r| {
                    seen += r.1 as f64;
                    seen >= goal && r.1 > 0.0
                });
                let got = value_at(&mut res, goal);
                assert_eq!(got, want.map(|r| r.0 as f64), "{n} values, {share}");
            }
        }
    }

    #[test]
    fn outputs_fitted_together_are_those_of_each_alone() {
        const L: usize = 8;
        let mut rng = crate::rng::Rng::new(2);
        let mut draw = || std::array::from_fn::<f32, L, _>(|_| rng.normal() as f32);
        let mut points: Vec<([f32; L], f32, [f32; L])> = (0..1000)
            .map(|_| (draw(), draw()[0], draw().map(f32::abs)))
            .collect();
        points.iter_mut().for_each(|p| p.2[3] = 0.0); // An output without any target.
        for objective in [Objective::L2, Objective::Huber(0.5)] {
            let slopes = objective.slopes(points.iter().copied());
            let pairs = points.iter().map(|&(r, _, w)| (r, w));
            let values = objective.leaf_values(pairs, 7.0);
            assert_eq!((slopes[3], values[3]), ((0.0, 0.0, 0.0), (0.0, 0.0)));
            for l in 0..L {
                let own = points.iter().map(|&(r, z, w)| ([r[l]], z, [w[l]]));
                assert_eq!(objective.slopes(own), [slopes[l]]);
                let mut own: Vec<_> = points.iter().map(|&(r, _, w)| (r[l], w[l])).collect();
                assert_eq!(objective.leaf_value(l, &mut own, 7.0), values[l]);
            }
        }
    }

    #[test]
    fn class_derivatives_match_small_steps() {
        for loss in [
            ClassLoss::LogLoss,
            ClassLoss::Focal(2.0),
            ClassLoss::Focal(0.5),
            ClassLoss::OppositePenalty(2.5),
            ClassLoss::WrongSide(2.5),
        ] {
            let weights = vec![0.5, 1.0, 2.0];
            let objective = Objective::Classes { loss, weights };
            for scores in [[0.3, -0.5, 0.9], [2.0, 0.0, -1.0], [6.0, 0.5, -1.0]] {
                for y in 0..3 {
                    let mut terms = [(0.0, 0.0); 3];
                    objective.class_terms(&scores, y as f32, &mut terms);
                    for c in 0..3 {
                        let at = |step: f32| {
                            let mut moved = scores;
                            moved[c] += step;
                            objective.class_loss(&moved, y as f32).0
                        };
                        let want = (at(0.01) - at(-0.01)) / 0.02;
                        let got = terms[c].0 as f64;
                        assert!((got - want).abs() < 2e-3, "{loss:?} {y} {c}: {got} {want}");
                        assert!(terms[c].1 > 0.0);
                    }
                }
            }
        }
    }

    /// `L = -b σ(z)` with `b = exp(p)` and `z = (y - p) / s`, with its two derivatives by `p`.
    fn bid_formula(p: f32, y: f32, s: f32) -> (f64, f64, f64, f64) {
        let (p, y, s) = (p as f64, y as f64, s as f64);
        let b = p.exp();
        let sigma = 1.0 / (1.0 + (-(y - p) / s).exp());
        let q = sigma * (1.0 - sigma);
        let g = -b * (sigma - q / s);
        let h = -b * (sigma - 2.0 * q / s + q * (1.0 - 2.0 * sigma) / (s * s));
        (b, -b * sigma, g, h)
    }

    #[test]
    fn bid_derivatives_follow_the_formula() {
        let y = 50.0_f32.ln();
        for s in [0.1_f32, 0.15, 0.5] {
            let objective = Objective::Bid(s);
            let mut floored = 0;
            for step in -60..=60 {
                let p = y + step as f32 * 0.05;
                let (b, loss, g, h) = bid_formula(p, y, s);
                let (got_g, got_h) = bid_terms(p, y, s);
                let (got_g, got_h) = (got_g as f64, got_h as f64);
                let close =
                    |got: f64, want: f64| (got - want).abs() <= 1e-3 * want.abs() + 1e-5 * b;
                assert!(close(got_g, g), "g at {s} {step}: {got_g} {g}");
                assert!(
                    close(got_h, h.max(b)),
                    "h at {s} {step}: {got_h} {}",
                    h.max(b)
                );
                assert!(got_h >= b * (1.0 - 1e-6), "{got_h} below {b}");
                floored += usize::from(h < b);
                let got = objective.loss(p, y, 0);
                assert!((got - loss).abs() <= 1e-5 * b, "{got} {loss}");
                let (low, high) = (p - 1e-3, p + 1e-3);
                let slope = (objective.loss(high, y, 0) - objective.loss(low, y, 0))
                    / (high as f64 - low as f64);
                assert!(
                    (got_g - slope).abs() <= 2e-3 * b,
                    "{s} {step}: {got_g} {slope}"
                );
            }
            assert!(floored > 0, "the floor of h is never used");
        }
    }

    #[test]
    fn bid_derivatives_are_divided_by_the_mean_price() {
        let s = 0.15;
        for (p, y) in [(0.0, 1.0), (1.2, 1.0), (3.0, 3.1)] {
            let (g, h) = bid_terms(p, y, s);
            let mut out = [(0.0, 0.0)];
            Objective::Bid(s).terms(&[p], y, 8.0, &mut out);
            assert!((out[0].0 - g / 8.0).abs() <= 1e-6 * g.abs());
            assert!((out[0].1 - h / 8.0).abs() <= 1e-6 * h.abs());
        }

        // Prices of 2, 4 and 8, and a missing one.
        let y = [2.0_f32.ln(), 4.0_f32.ln(), f32::NAN, 8.0_f32.ln()];
        let x = Windows::new(vec![0.0; 4], 1, 4, 1, 1).unwrap();
        let unit = |objective: Objective, weight: Option<&[f32]>| {
            let d = FitData {
                x: &x,
                future: None,
                y: &y,
                weight,
                init: None,
                horizon: 1,
                n_targets: 1,
            };
            let params = Params {
                objective,
                ..Params::default()
            };
            let prepared = Prepared::new(&params, &d, None).unwrap();
            Targets::new(&prepared.model, &d).unit
        };
        let weight = [1.0, 3.0, 5.0, 2.0];
        let got = unit(Objective::Bid(s), Some(&weight));
        assert!((got - 5.0).abs() < 1e-5, "{got}");
        let got = unit(Objective::Bid(s), None);
        assert!((got - 14.0 / 3.0).abs() < 1e-5, "{got}");
        assert_eq!(unit(Objective::Bid(s), Some(&[0.0; 4])), 1.0);
        assert_eq!(unit(Objective::L2, Some(&weight)), 1.0);
    }

    #[test]
    fn the_best_constant_bid_is_found() {
        for s in [0.1_f32, 0.15, 0.5] {
            // One threshold has its best bid in closed form.
            let y = 20.0_f32.ln();
            let mut res = vec![(y, 2.0), (y, 1.0), (9.0, 0.0)];
            let (got, total) = Objective::Bid(s).center(0, &mut res);
            let s = s as f64;
            let want = y as f64 - s * ((1.0 - s) / s).ln();
            assert!((got - want).abs() < 1e-6, "{got} {want}");
            assert_eq!(total, 3.0);
        }

        let mut rng = crate::rng::Rng::new(3);
        // Two groups of thresholds: the mean of all of them earns much less than the best bid.
        let mut res: Vec<(f32, f32)> = (0..600)
            .map(|i| {
                let median: f32 = if i % 3 == 0 { 20.0 } else { 2.0 };
                let y = median.ln() + 0.3 * rng.normal() as f32;
                (y, 0.5 + rng.below(4) as f32)
            })
            .collect();
        res.push((20.0, 0.0)); // Does not count.
        let revenue = |p: f64| -> f64 {
            let one =
                |&(y, w): &(f32, f32)| w as f64 * p.exp() / (1.0 + (-(y as f64 - p) / 0.15).exp());
            res.iter().map(one).sum()
        };
        let grid = (-2000..5000).map(|i| i as f64 / 1000.0);
        let best = grid
            .max_by(|&a, &b| revenue(a).total_cmp(&revenue(b)))
            .unwrap();
        let (got, total) = Objective::Bid(0.15).center(0, &mut res.clone());
        assert!((got - best).abs() < 0.02, "{got} {best}");
        assert!(revenue(got) >= 0.999 * revenue(best), "{got} {best}");
        let want: f64 = res.iter().map(|r| r.1 as f64).sum();
        assert!((total - want).abs() < 1e-9);

        let mut unseen = vec![(1.0, 0.0), (2.0, 0.0)];
        assert_eq!(Objective::Bid(0.15).center(0, &mut unseen), (0.0, 0.0));
    }
}
