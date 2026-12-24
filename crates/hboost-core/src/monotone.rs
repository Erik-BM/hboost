//! Makes a finished tree respect monotonic constraints.
//!
//! Split search only keeps the average forecast from moving the wrong way. A leaf holds many
//! outputs, later splits can undo what earlier ones respected, and leaves may be tilted. So the
//! values and slopes of every tree are adjusted until each output obeys the constraints everywhere.

use crate::grower::{Column, Line, Node, Tree};

/// Rounds of gentle corrections before `enforce` takes the shortcut that always succeeds.
const SWEEPS: usize = 10;

/// Raising or lowering one constrained input can lead from leaf `low` to leaf `high`, whose
/// forecast must not be lower.
struct Pair {
    low: usize,
    high: usize,
}

/// The bins of one column that reach a leaf.
#[derive(Clone, Copy)]
struct Span {
    col: Column,
    first: u8,
    last: u8,
    missing: bool,
}

struct Leaf {
    at: usize,
    spans: Vec<Span>,
}

/// Whether some row could be in both leaves, going by all columns but `except`.
fn overlap(a: &Leaf, b: &Leaf, except: Column) -> bool {
    a.spans.iter().filter(|s| s.col != except).all(|s| {
        let other = b.spans.iter().find(|o| o.col == s.col);
        other.is_none_or(|o| s.first.max(o.first) <= s.last.min(o.last) || (s.missing && o.missing))
    })
}

/// Leaves below node `at`, lower forecasts first, and all pairs among them.
fn visit(
    nodes: &[Node],
    at: i32,
    spans: &mut Vec<Span>,
    sign: &dyn Fn(Column) -> i8,
    pairs: &mut Vec<Pair>,
) -> Vec<Leaf> {
    if at < 0 {
        return vec![Leaf {
            at: !at as usize,
            spans: spans.clone(),
        }];
    }
    let node = &nodes[at as usize];
    let known = spans.iter().position(|s| s.col == node.col);
    let i = known.unwrap_or_else(|| {
        spans.push(Span {
            col: node.col,
            first: 1,
            last: u8::MAX,
            missing: true,
        });
        spans.len() - 1
    });
    let whole = spans[i];
    spans[i] = Span {
        last: whole.last.min(node.threshold),
        missing: whole.missing && node.missing_left,
        ..whole
    };
    let mut low = visit(nodes, node.left, spans, sign, pairs);
    spans[i] = Span {
        first: whole.first.max(node.threshold.saturating_add(1)),
        missing: whole.missing && !node.missing_left,
        ..whole
    };
    let mut high = visit(nodes, node.right, spans, sign, pairs);
    match known {
        Some(_) => spans[i] = whole,
        None => spans.truncate(i),
    }
    let sign = sign(node.col);
    if sign < 0 {
        std::mem::swap(&mut low, &mut high);
    }
    if sign != 0 {
        for l in &low {
            let above = high.iter().filter(|h| overlap(l, h, node.col));
            pairs.extend(above.map(|h| Pair {
                low: l.at,
                high: h.at,
            }));
        }
    }
    low.extend(high);
    low
}

/// Offsets at which the difference of two lines in the same input can be smallest.
fn turning_points(lines: [&Line; 2]) -> impl Iterator<Item = f32> + '_ {
    lines.into_iter().flat_map(|l| {
        let (from, (low, high)) = (l.from, l.range);
        [from.next_down(), from, from.next_up(), low, high]
    })
}

/// How far the tilts of two leaves can push `high` below `low`, at most; never positive.
fn squeeze(low: Option<(&Line, f32)>, high: Option<(&Line, f32)>) -> f64 {
    let tilt = |(line, slope): (&Line, f32), v: f32| (slope * line.along(v).unwrap_or(0.0)) as f64;
    if let (Some(l), Some(h)) = (low, high) {
        if l.0.col == h.0.col {
            let ends = [f32::MIN, f32::MAX];
            return turning_points([l.0, h.0])
                .chain(ends)
                .map(|v| tilt(h, v) - tilt(l, v))
                .fold(0.0, f64::min);
        }
    }
    let extreme = |leaf: Option<(&Line, f32)>, sign: f64| {
        leaf.map_or(0.0, |leaf| {
            turning_points([leaf.0, leaf.0])
                .map(|v| sign * tilt(leaf, v))
                .fold(0.0, f64::max)
        })
    };
    -extreme(low, 1.0) - extreme(high, -1.0)
}

/// Changes the leaves of `tree` as little as needed to make every output obey `sign`, which gives
/// the direction of each column. `weights` tells how much each leaf counts.
pub(crate) fn enforce(tree: &mut Tree, dims: usize, weights: &[f64], sign: &dyn Fn(Column) -> i8) {
    if tree.nodes.is_empty() {
        return;
    }
    let mut pairs = vec![];
    let order = visit(&tree.nodes, 0, &mut vec![], sign, &mut pairs);
    let mut rank = vec![0; order.len()];
    for (i, leaf) in order.iter().enumerate() {
        rank[leaf.at] = i;
    }
    pairs.sort_unstable_by_key(|p| (rank[p.low], rank[p.high]));

    for d in 0..dims {
        let values: Vec<f32> = tree.values.iter().skip(d).step_by(dims).copied().collect();
        for (leaf, v) in ordered(values, &pairs, weights).into_iter().enumerate() {
            tree.values[leaf * dims + d] = v;
        }
        for sweep in 0.. {
            if tree.lines.is_empty() {
                break;
            }
            let mut changed = false;
            for p in &pairs {
                let at = |leaf: usize| leaf * dims + d;
                let line = |leaf: usize| {
                    tree.lines[leaf]
                        .as_ref()
                        .map(|l| (l, tree.slopes[at(leaf)]))
                };
                let gap = tree.values[at(p.high)] as f64 - tree.values[at(p.low)] as f64;
                let squeeze = squeeze(line(p.low), line(p.high));
                if gap + squeeze < 0.0 {
                    // The last resort leaves both flat, so this ends.
                    let keep = if sweep < SWEEPS {
                        0.999 * gap / -squeeze
                    } else {
                        0.0
                    };
                    tree.slopes[at(p.low)] *= keep as f32;
                    tree.slopes[at(p.high)] *= keep as f32;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
}

/// Values near `v` for which `low <= high` in every pair. The pairs are sorted by their low leaf,
/// in an order in which every low leaf comes before its high one.
///
/// Leaves in the wrong order become equal and stay so. Otherwise the next correction could push
/// them apart again, and no later tree may take back a mistake in a constrained direction.
fn ordered(mut v: Vec<f32>, pairs: &[Pair], weights: &[f64]) -> Vec<f32> {
    let tied: Vec<bool> = pairs.iter().map(|p| v[p.low] > v[p.high]).collect();
    for _ in 0..SWEEPS {
        let mut changed = false;
        for (&Pair { low, high }, tied) in pairs.iter().zip(&tied) {
            if v[low] > v[high] || (*tied && v[low] != v[high]) {
                let (a, b) = (weights[low].max(1e-9), weights[high].max(1e-9));
                let mean = (v[low] as f64 * a + v[high] as f64 * b) / (a + b);
                (v[low], v[high]) = (mean as f32, mean as f32);
                changed = true;
            }
        }
        if !changed {
            return v;
        }
    }
    // The largest value below each leaf and the smallest above it are both in order, and so is
    // the middle between them.
    let (mut floor, mut ceiling) = (v.clone(), v);
    for p in pairs {
        floor[p.high] = floor[p.high].max(floor[p.low]);
    }
    for p in pairs.iter().rev() {
        ceiling[p.low] = ceiling[p.low].min(ceiling[p.high]);
    }
    floor
        .iter()
        .zip(ceiling)
        .map(|(a, b)| 0.5 * (a + b))
        .collect()
}
