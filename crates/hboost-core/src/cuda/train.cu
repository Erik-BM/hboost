// Everything a tree needs besides its histograms and leaves: gradients, splits, rows, forecasts and loss.
//
// Sums of floating point numbers are added up in a fixed order, so every run gives the same model: a
// thread has its own share of a block, the shares are added one after the other, and the CPU adds up the
// blocks.

#include "common.h"

// Which side of a node the bins of a column go to.
struct Question {
    Slot slot;
    u32 threshold;
    u32 missing_left;
    u32 steps;
    u32 unused;
};

static __device__ __forceinline__ bool goes_left(const u8 *bins, const Question &q, u32 row) {
    const u32 bin = bins[place_of_row(q.slot, q.steps, row)];
    return bin == 0 ? q.missing_left != 0 : bin <= q.threshold;
}

// Objective::Classes in params.rs. `strength` is the gamma or mu of its loss.
// For bids, `strength` is the smoothing.
struct Classes {
    const float *weights;
    u32 kind;
    float strength;
};

#define LOG_LOSS 0
#define FOCAL 1
#define OPPOSITE_PENALTY 2
#define WRONG_SIDE 3

// Logarithm of the sum of the exponentials.
static __device__ __forceinline__ float normaliser(const float *scores, u32 n) {
    float top = scores[0];
    for (u32 c = 1; c < n; c++) {
        top = scores[c] > top ? scores[c] : top;
    }
    float sum = 0.0f;
    for (u32 c = 0; c < n; c++) {
        sum += expf(scores[c] - top);
    }
    return top + logf(sum);
}

// `Objective::class_terms` for every target of a tree: the first and second derivative by the score of each
// class. Those of missing targets are zero.
extern "C" __global__ void class_terms(Targets t, Classes classes, u32 n, float *terms) {
    const u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    const u32 k = t.each;
    terms += (u64)row * t.dims * 2;
    for (u32 d = 0; d < t.dims; d += k, terms += 2 * k) {
        const float target = t.y[(u64)row * t.y_width + t.targets[d]];
        if (target != target) {
            for (u32 c = 0; c < 2 * k; c++) {
                terms[c] = 0.0f;
            }
            continue;
        }
        const float *scores = t.pred + (u64)row * t.width + t.outputs[d];
        const u32 y = (u32)target;
        const float total = normaliser(scores, k), weight = classes.weights[y];
        float pull = 1.0f, mu = 0.0f, wrong_p = 0.0f, both = 0.0f;
        u32 wrong = k;
        if (classes.kind == FOCAL) {
            const float gamma = classes.strength, p = expf(scores[y] - total);
            const float rest = 1.0f - p > 1e-6f ? 1.0f - p : 1e-6f;
            pull = powf(rest, gamma) - gamma * p * powf(rest, gamma - 1.0f) * (scores[y] - total);
        } else if (classes.kind != LOG_LOSS && y != 1) {
            mu = classes.strength;
            wrong = 2 - y;
            wrong_p = expf(scores[wrong] - total);
            const float right[2] = {scores[1], scores[y]};
            both = normaliser(right, 2);
        }
        for (u32 c = 0; c < k; c++) {
            const float own = expf(scores[c] - total);
            float g = pull * (own - (c == y ? 1.0f : 0.0f));
            float h = pull * own * (1.0f - own);
            if (wrong < k) {
                // How fast the penalty on the wrong side grows with this score.
                float push;
                if (classes.kind == OPPOSITE_PENALTY) {
                    push = wrong_p * ((c == wrong ? 1.0f : 0.0f) - own);
                } else {
                    push = c == wrong ? wrong_p : -wrong_p * expf(scores[c] - both);
                }
                g += mu * push;
                h *= 1.0f + mu;
            }
            terms[2 * c] = weight * g;
            terms[2 * c + 1] = weight * (h > 1e-6f ? h : 1e-6f);
        }
    }
}

// Further from the threshold, in widths of the sigmoid, it does not change any more.
#define FAR 50.0

static __device__ __forceinline__ double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

// `bid_terms` in objective.rs for every target of a tree, divided by the unit as `Objective::terms` does.
// Those of missing targets are zero.
extern "C" __global__ void bid_terms(Targets t, float smoothing, float unit, u32 n, float *terms) {
    const u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    terms += (u64)row * t.dims * 2;
    for (u32 d = 0; d < t.dims; d++, terms += 2) {
        const float target = t.y[(u64)row * t.y_width + t.targets[d]];
        if (target != target) {
            terms[0] = 0.0f;
            terms[1] = 0.0f;
            continue;
        }
        const double p = t.pred[(u64)row * t.width + t.outputs[d]], y = target, s = smoothing;
        double z = (y - p) / s;
        z = z < -FAR ? -FAR : z > FAR ? FAR : z;
        const double b = exp(p), sigma = sigmoid(z);
        const double q = sigma * sigmoid(-z);
        const double g = -b * (sigma - q / s);
        const double h = -b * (sigma - 2.0 * q / s + q * (1.0 - 2.0 * sigma) / (s * s));
        // The exact second derivative can turn negative, so it is at least the bid, and never zero.
        const float floored = (float)(h > b ? h : b);
        terms[0] = (float)g / unit;
        terms[1] = (floored > 1.17549435e-38f ? floored : 1.17549435e-38f) / unit;
    }
}

// `grad` has a block of `n` numbers for each axis of the sketch, and one for the weights.
template <int W>
static __device__ __forceinline__ void gradients(const Targets &t, const float *hess, const float *projection,
                                                 u32 n, float *grad) {
    const u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    float out[W];
    for (int k = 0; k < W; k++) {
        out[k] = 0.0f;
    }
    for (u32 d = 0; d < t.dims; d++) {
        const u64 at = (u64)row * t.y_width + t.targets[d];
        const float y = t.y[at];
        if (y != y) {
            continue;
        }
        const float own = t.terms ? t.terms[((u64)row * t.dims + d) * 2]
                                  : gradient_of(t, t.pred[(u64)row * t.width + t.outputs[d]] - y, d);
        const float g = weight_of(t, row, at) * own;
        for (int k = 0; k < W; k++) {
            out[k] += g * projection[d * W + k];
        }
    }
    for (int k = 0; k < W; k++) {
        grad[(u64)k * n + row] = out[k];
    }
    grad[(u64)W * n + row] = t.bag ? hess[row] * t.bag[row / t.steps] : hess[row];
}

// For every `chunk` of the rows the largest value of each axis and of the weights, then the sum of the
// weights and that of all squares.
template <int W>
static __device__ __forceinline__ void measure(const float *grad, u32 stride, const u32 *rows, u32 n,
                                               u32 chunk, double *out) {
    const u32 first = blockIdx.x * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    double own[W + 3];
    for (int k = 0; k < W + 3; k++) {
        own[k] = 0.0;
    }
    for (u32 i = first + threadIdx.x; i < end; i += blockDim.x) {
        for (int k = 0; k <= W; k++) {
            const double v = grad[(u64)k * stride + rows[i]];
            const double size = v < 0.0 ? -v : v;
            // Also for NaN, which is larger than nothing.
            if (!(size <= own[k])) {
                own[k] = size <= 3.5e38 ? size : 1.0 / 0.0;
            }
            if (k < W) {
                own[W + 2] += v * v;
            } else {
                own[W + 1] += v;
            }
        }
    }
    gather<W + 3>(own, out + (u64)blockIdx.x * (W + 3), W + 1);
}

struct Scales {
    double of[18];
};

// The integers that histograms add up: the closest ones to the scaled values, and the count.
template <int W>
static __device__ __forceinline__ void quantize(const float *grad, u32 n, const Scales &scales, u32 *values) {
    const u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    // At this size, the last bit of a number stands for one.
    const double shift = 6755399441055744.0;
    for (int k = 0; k <= W; k++) {
        const u64 at = (u64)k * n + row;
        values[at] = (u32)__double2loint(grad[at] * scales.of[k] + shift);
    }
    values[(u64)(W + 1) * n + row] = (u32)scales.of[W + 1];
}

// How splits are found, for the tree and for up to two leaves.
struct Search {
    // What sums of integers are multiplied with.
    double unit[18];
    // How to get the gradient of the average output.
    double average[16];
    double l1;
    double l2;
    double min_gain;
    double min_n;
    double min_h;
    double noise[2];
    u64 seed[2];
    u32 wanted[2];
    u32 columns;
    // The first ones are constant within a window. Those have room for `window_bins` bins each in a histogram,
    // and the others behind them for `step_bins`.
    u32 windowed;
    u32 window_bins;
    u32 step_bins;
};

// Where the bins of a column start in a histogram.
static __device__ __forceinline__ u64 start_of(const Search &s, u32 col) {
    return col < s.windowed ? (u64)col * s.window_bins
                            : (u64)s.windowed * s.window_bins + (u64)(col - s.windowed) * s.step_bins;
}

// The most bins that a column has.
static __device__ __forceinline__ u32 room_of(const Search &s) {
    return s.step_bins > s.window_bins ? s.step_bins : s.window_bins;
}

struct Found {
    double gain;
    double key;
    // Rows that go left.
    u32 left;
    u32 threshold;
    u32 missing_left;
    u32 is_split;
};

// SplitMix64, as in rng.rs.
struct Rng {
    u64 state;

    // Moves on as if it had given this many normal numbers.
    __device__ __forceinline__ void skip(u64 normals) {
        state += 2 * normals * 0x9E3779B97F4A7C15ull;
    }
    __device__ __forceinline__ double unit() {
        state += 0x9E3779B97F4A7C15ull;
        u64 z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        return (double)((z >> 11) + 1) / 9007199254740992.0;
    }

    __device__ __forceinline__ double normal() {
        const double radius = sqrt(-2.0 * log(unit()));
        return radius * cos(6.283185307179586 * unit());
    }
};

// The sums of some bins: the axes of the sketch, the weights and the count.
template <int W>
struct Cell {
    i64 v[W + 2];

    __device__ __forceinline__ void clear() {
        for (int k = 0; k < W + 2; k++) {
            v[k] = 0;
        }
    }
    __device__ __forceinline__ void add(const i64 *o) {
        for (int k = 0; k < W + 2; k++) {
            v[k] += o[k];
        }
    }
    // Reads one of `n` cells whose sums of the same kind are next to each other.
    __device__ __forceinline__ void read(const i64 *cells, u32 n, u32 cell) {
        for (int k = 0; k < W + 2; k++) {
            v[k] = cells[k * n + cell];
        }
    }
    __device__ __forceinline__ Cell plus(const Cell &o) const {
        Cell out;
        for (int k = 0; k < W + 2; k++) {
            out.v[k] = v[k] + o.v[k];
        }
        return out;
    }
    __device__ __forceinline__ Cell minus(const Cell &o) const {
        Cell out;
        for (int k = 0; k < W + 2; k++) {
            out.v[k] = v[k] - o.v[k];
        }
        return out;
    }
    __device__ __forceinline__ double h(const Search &s) const {
        return v[W] * s.unit[W];
    }
    __device__ __forceinline__ double n(const Search &s) const {
        return v[W + 1] * s.unit[W + 1];
    }
    __device__ __forceinline__ bool is_allowed(const Search &s) const {
        return n(s) >= s.min_n && h(s) > 0.0 && h(s) >= s.min_h;
    }
    __device__ __forceinline__ double score(const Search &s) const {
        double sum = 0.0;
        for (int k = 0; k < W; k++) {
            double g = v[k] * s.unit[k];
            if (s.l1 > 0.0) {
                g = fabs(g) - s.l1;
                g = g > 0.0 ? g : 0.0;
            }
            sum += g * g;
        }
        return sum / (h(s) + s.l2);
    }
    __device__ __forceinline__ double average(const Search &s) const {
        double g = 0.0;
        for (int k = 0; k < W; k++) {
            g += v[k] * s.unit[k] * s.average[k];
        }
        return -g / (h(s) + s.l2);
    }
};

// Whether moving from the lower to the higher values of a column moves the average forecast against its
// constraint.
template <int W>
static __device__ __forceinline__ bool against(const Search &s, int sign, const Cell<W> &lower,
                                               const Cell<W> &higher) {
    return sign != 0 && higher.v[W + 1] > 0 && higher.v[W] > 0 &&
           sign * (higher.average(s) - lower.average(s)) < 0.0;
}

static __device__ __forceinline__ Found nothing() {
    const Found none = {0.0, 0.0, 0, 0, 0, 0};
    return none;
}

// The search does one column per block, with a thread for every bin or for several. They share the sums
// of a leaf over the bins up to each one, the sums of the same kind next to each other. Bin 0 has the
// missing values, which the others do not count. Behind that are what the splits after every bin gain,
// two numbers for each, and a few more; see `best_threshold` and `question`. `Trainer::searchers` in
// train.rs has the size.
extern __shared__ i64 room[];

#define IMPOSSIBLE (-1.0 / 0.0)

// Puts the sums of a leaf there, and its score.
template <int W>
static __device__ __forceinline__ void add_up(const Search &s, const i64 *cells, u32 n_bins, double *score) {
    const u32 V = W + 2, n = room_of(s);
    for (u32 b = threadIdx.x; b < n_bins; b += blockDim.x) {
        for (u32 k = 0; k < V; k++) {
            room[k * n + b] = cells[b * V + k];
        }
    }
    __syncthreads();
    for (u32 k = threadIdx.x; k < V; k += blockDim.x) {
        i64 sum = 0;
        for (u32 b = 1; b < n_bins; b++) {
            sum += room[k * n + b];
            room[k * n + b] = sum;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Cell<W> missing, present;
        missing.read(room, n, 0);
        present.clear();
        if (n_bins > 1) {
            present.read(room, n, n_bins - 1);
        }
        *score = present.plus(missing).score(s);
    }
    __syncthreads();
}

// The first of the splits that are best, two for each bin, or 0. Only the first thread gets it. `keys`
// has room for as many numbers as `gains`.
static __device__ __forceinline__ u32 choose(const Search &s, const double *gains, double *keys, u32 n_bins,
                                             double before, double noise, u64 seed, double *key) {
    const u32 n = 2 * n_bins;
    if (noise > 0.0) {
        // Every split that gains enough draws a number, one after the other.
        u64 *ranks = (u64 *)keys;
        if (threadIdx.x == 0) {
            u64 rank = 0;
            for (u32 i = 2; i < n; i++) {
                ranks[i] = rank;
                rank += gains[i] > s.min_gain;
            }
        }
        __syncthreads();
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
            if (i >= 2 && gains[i] > s.min_gain) {
                Rng rng = {seed};
                rng.skip(ranks[i]);
                const double reached = before + gains[i];
                keys[i] = sqrt(reached > 0.0 ? reached : 0.0) + noise * rng.normal();
            }
        }
        __syncthreads();
    }
    u32 best = 0;
    if (threadIdx.x == 0) {
        const double *by = noise > 0.0 ? keys : gains;
        for (u32 i = 2; i < n; i++) {
            if (gains[i] > s.min_gain && (best == 0 || by[i] > *key)) {
                best = i;
                *key = by[i];
            }
        }
    }
    return best;
}

// `best_threshold` in grower.rs.
template <int W>
static __device__ void best_threshold(const Search &s, const i64 *cells, u32 n_bins, int sign, double noise,
                                      u64 seed, Found *found) {
    const u32 V = W + 2, n = room_of(s);
    double *gains = (double *)room + V * n, *keys = gains + 2 * n, *score = keys + 2 * n;
    add_up<W>(s, cells, n_bins, score);
    const double parent = *score;
    const i64 *counts = room + (W + 1) * n;
    Cell<W> missing;
    missing.read(room, n, 0);
    const bool has_missing = missing.v[W + 1] > 0;
    for (u32 b = threadIdx.x; b < n_bins; b += blockDim.x) {
        gains[2 * b] = gains[2 * b + 1] = IMPOSSIBLE;
        if (b == 0 || counts[b] == (b > 1 ? counts[b - 1] : 0)) {
            continue;  // Same partition as the previous threshold.
        }
        Cell<W> left, present;
        left.read(room, n, b);
        present.read(room, n, n_bins - 1);
        const Cell<W> right = present.minus(left);
        if (left.n(s) + missing.n(s) < s.min_n || right.n(s) + missing.n(s) < s.min_n ||
            against(s, sign, left, right)) {
            continue;
        }
        if (has_missing) {
            const Cell<W> more = left.plus(missing), rest = right.plus(missing);
            if (more.is_allowed(s) && right.is_allowed(s)) {
                gains[2 * b] = more.score(s) + right.score(s) - parent;
            }
            if (left.is_allowed(s) && rest.is_allowed(s)) {
                gains[2 * b + 1] = left.score(s) + rest.score(s) - parent;
            }
        } else if (left.is_allowed(s) && right.is_allowed(s)) {
            gains[2 * b] = left.score(s) + right.score(s) - parent;
        }
    }
    __syncthreads();
    double key = 0.0;
    const u32 best = choose(s, gains, keys, n_bins, parent, noise, seed, &key);
    if (threadIdx.x == 0) {
        Found out = nothing();
        if (best) {
            const u32 from = best / 2;
            i64 left = counts[from];
            // Nothing missing here in training: send later gaps to the larger side.
            out.missing_left = has_missing ? best % 2 == 0 : left >= counts[n_bins - 1] - left;
            left += out.missing_left ? missing.v[W + 1] : 0;
            out.gain = gains[best];
            out.key = key;
            out.left = (u32)(left * s.unit[W + 1]);
            out.is_split = 1;
            // `middle_of_gap` in grower.rs.
            u32 next = from + 1;
            while (next < n_bins && counts[next] == counts[from]) {
                next++;
            }
            out.threshold = next < n_bins ? from + (next - from - 1) / 2 : n_bins - 1;
        }
        *found = out;
    }
    __syncthreads();
}

// The best split of a column of a leaf. Given the histogram of its parent, also turns that into the one of
// its sibling, whose splits come after those of the leaf.
template <int W>
static __device__ __forceinline__ void search(const Search &s, const i64 *own, i64 *parent, const u32 *n_bins,
                                              const int *signs, Found *found) {
    const u32 col = blockIdx.x, V = W + 2;
    const u64 first = start_of(s, col) * V;
    own += first;
    if (parent) {
        parent += first;
        for (u32 b = threadIdx.x; b < n_bins[col]; b += blockDim.x) {
            for (u32 k = 0; k < V; k++) {
                parent[b * V + k] -= own[b * V + k];
            }
        }
        __syncthreads();
    }
    if (s.wanted[0]) {
        best_threshold<W>(s, own, n_bins[col], signs[col], s.noise[0], s.seed[0] + col + 1, found + col);
    }
    if (s.wanted[1]) {
        best_threshold<W>(s, parent, n_bins[col], signs[col], s.noise[1], s.seed[1] + col + 1,
                          found + s.columns + col);
    }
}

// The gain of a split with the missing values on one side or 0 if that is not allowed.
template <int W>
static __device__ __forceinline__ double gain_or_zero(const Search &s, const Cell<W> &left,
                                                      const Cell<W> &right, double parent) {
    return left.is_allowed(s) && right.is_allowed(s) ? left.score(s) + right.score(s) - parent : 0.0;
}

// `best_common_threshold` in grower.rs: the split of a column that gains the most over several leaves.
template <int W>
static __device__ __forceinline__ void question(const Search &s, const i64 *const *leaves, u32 n_leaves,
                                                const u32 *n_bins, const int *signs, Found *found) {
    const u32 col = blockIdx.x, V = W + 2, n = room_of(s);
    const u32 bins = n_bins[col];
    double *gains = (double *)room + V * n, *rows = gains + 2 * n, *score = rows + n, *parents = score + 1;
    const i64 *counts = room + (W + 1) * n;
    for (u32 b = threadIdx.x; b < bins; b += blockDim.x) {
        gains[2 * b] = gains[2 * b + 1] = rows[b] = 0.0;
    }
    if (threadIdx.x == 0) {
        *parents = 0.0;
    }
    __syncthreads();
    for (u32 l = 0; l < n_leaves; l++) {
        add_up<W>(s, leaves[l] + start_of(s, col) * V, bins, score);
        const double parent = *score;
        Cell<W> missing;
        missing.read(room, n, 0);
        if (threadIdx.x == 0) {
            *parents += parent;
        }
        for (u32 b = threadIdx.x; b < bins; b += blockDim.x) {
            if (b == 0) {
                rows[0] += missing.n(s);
                continue;
            }
            rows[b] += (counts[b] - (b > 1 ? counts[b - 1] : 0)) * s.unit[W + 1];
            if (counts[b] == 0) {
                continue;
            }
            Cell<W> left, present;
            left.read(room, n, b);
            present.read(room, n, bins - 1);
            const Cell<W> right = present.minus(left);
            if (!against(s, signs[col], left, right)) {
                gains[2 * b] += gain_or_zero(s, left.plus(missing), right, parent);
                gains[2 * b + 1] += gain_or_zero(s, left, right.plus(missing), parent);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // From here on, `rows` adds up. Splits behind an empty bin are the same as before it.
        double total = 0.0, seen = 0.0;
        for (u32 b = 1; b < bins; b++) {
            total += rows[b];
        }
        for (u32 b = 1; b < bins; b++) {
            seen += rows[b];
            if (rows[b] == 0.0) {
                gains[2 * b] = gains[2 * b + 1] = IMPOSSIBLE;
            } else if (rows[0] == 0.0) {
                gains[2 * b] = 2.0 * seen >= total ? gains[2 * b] : gains[2 * b + 1];
                gains[2 * b + 1] = IMPOSSIBLE;
            }
            rows[b] = seen;
        }
    }
    __syncthreads();
    // The sums of the last leaf are not needed any more.
    double key = 0.0;
    const u32 best =
        choose(s, gains, (double *)room, bins, *parents, s.noise[0], s.seed[0] + col + 1, &key);
    if (threadIdx.x == 0) {
        Found out = nothing();
        if (best) {
            const u32 from = best / 2;
            out.gain = gains[best];
            out.key = key;
            out.missing_left = rows[0] > 0.0 ? best % 2 == 0 : 2.0 * rows[from] >= rows[bins - 1];
            out.is_split = 1;
            u32 next = from + 1;
            while (next < bins && rows[next] == rows[from]) {
                next++;
            }
            out.threshold = next < bins ? from + (next - from - 1) / 2 : bins - 1;
        }
        found[col] = out;
    }
}

// What each of several leaves gains from the same split, which is none where it is not allowed.
template <int W>
static __device__ __forceinline__ void gains(const Search &s, const i64 *const *leaves, u32 n_leaves,
                                             u32 col, u32 bins, int sign, u32 threshold, u32 missing_left,
                                             Found *found) {
    const u32 leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= n_leaves) {
        return;
    }
    const int V = W + 2;
    const i64 *cells = leaves[leaf] + start_of(s, col) * V;
    Cell<W> missing, lower, higher;
    missing.clear();
    lower.clear();
    higher.clear();
    missing.add(cells);
    for (u32 b = 1; b < bins; b++) {
        (b <= threshold ? lower : higher).add(cells + b * V);
    }
    const Cell<W> left = missing_left ? lower.plus(missing) : lower;
    const Cell<W> right = missing_left ? higher : higher.plus(missing);
    Found out = nothing();
    if (left.is_allowed(s) && right.is_allowed(s) && !against(s, sign, lower, higher)) {
        out.gain = left.score(s) + right.score(s) - left.plus(right).score(s);
        out.left = (u32)left.n(s);
        out.is_split = 1;
    }
    found[leaf] = out;
}

// How many of each `chunk` of the rows go left.
extern "C" __global__ void count_left(const u8 *bins, Question question, const u32 *rows, u32 n, u32 chunk,
                                      u32 *counts) {
    __shared__ u32 all;
    const u32 first = blockIdx.x * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    if (threadIdx.x == 0) {
        all = 0;
    }
    __syncthreads();
    u32 own = 0;
    for (u32 i = first + threadIdx.x; i < end; i += blockDim.x) {
        own += goes_left(bins, question, rows[i]);
    }
    atomicAdd(&all, own);
    __syncthreads();
    if (threadIdx.x == 0) {
        counts[blockIdx.x] = all;
    }
}

// Writes the rows that go left to the start of `to` and the others from `left` on, all in their old
// order. `counts` are those of `count_left`.
extern "C" __global__ void move_rows(const u8 *bins, Question question, const u32 *rows, u32 n, u32 chunk,
                                     const u32 *counts, u32 left, u32 *to) {
    __shared__ u32 lefts[THREADS], before[THREADS];
    const u32 thread = threadIdx.x, threads = blockDim.x;
    const u32 first = blockIdx.x * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    // A thread takes neighbours, which stay neighbours.
    const u32 share = chunk / threads;
    const u32 own = first + thread * share < end ? first + thread * share : end;
    const u32 own_end = end - own < share ? end : own + share;
    u32 count = 0;
    for (u32 i = own; i < own_end; i++) {
        count += goes_left(bins, question, rows[i]);
    }
    lefts[thread] = count;
    u32 blocks = 0;
    for (u32 b = thread; b < blockIdx.x; b += threads) {
        blocks += counts[b];
    }
    before[thread] = blocks;
    __syncthreads();
    // Rows before those of this thread that go left.
    u32 l = 0;
    for (u32 t = 0; t < threads; t++) {
        l += before[t] + (t < thread ? lefts[t] : 0);
    }
    u32 r = left + own - l;
    for (u32 i = own; i < own_end; i++) {
        const u32 row = rows[i];
        if (goes_left(bins, question, row)) {
            to[l++] = row;
        } else {
            to[r++] = row;
        }
    }
}

struct Node {
    Question question;
    // Another node, or a leaf `~child` if negative.
    int left;
    int right;
};

// How the trees of a stage move forecasts, if they do not have all outputs of a row; see `Model::add_stage`.
struct Spread {
    // What a change of the tree's target is for that and every later one.
    const float *rates;
    // What a change of each target is for the next one.
    const float *across;
    // Targets of a step, and quantiles or classes of a target.
    u32 n_targets;
    u32 each;
    // Where the tree starts.
    u32 step;
    u32 target;
    u32 chain;
    u32 causal;
    int gap_sign;
    // Whether inputs are constrained.
    u32 constrained;
};

// `value` of target `t`, moved to the allowed side of the target `before` it.
static __device__ __forceinline__ float beyond(const Spread &s, u32 t, float value, float before) {
    const float limit = before * s.across[t];
    if (s.gap_sign == 0) {
        return value;
    }
    return s.gap_sign > 0 ? (value > limit ? value : limit) : (value < limit ? value : limit);
}

// Adds a tree to the forecasts of all rows.
extern "C" __global__ void add_tree(const u8 *bins, const float *raw, const Node *nodes, u32 n_nodes,
                                    const Job *lines, const float *values, const float *slopes, float *pred,
                                    u32 n, u32 width, u32 dims, Spread s) {
    const u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    int at = n_nodes == 0 ? ~0 : 0;
    while (at >= 0) {
        at = goes_left(bins, nodes[at].question, row) ? nodes[at].left : nodes[at].right;
    }
    const u32 leaf = ~at;
    const Job line = lines[leaf];
    float along = 0.0f;
    if (line.has_line) {
        const float v = value_at(raw, line, row);
        along = applies(line, v) ? within(line, v) - line.middle : 0.0f;
    }
    pred += (u64)row * width;
    values += (u64)leaf * dims;
    slopes += (u64)leaf * dims;
    if (dims == width) {
        for (u32 d = 0; d < dims; d++) {
            pred[d] = pred[d] + values[d] + slopes[d] * along;
        }
        return;
    }
    const u32 per_step = s.n_targets * s.each;
    // Later steps start from this one.
    for (u32 step = s.step; step < width / per_step; step++) {
        float *p = pred + step * per_step;
        const u32 first = s.chain && !s.causal ? step * s.each : 0;
        if (!s.chain) {
            for (u32 d = 0; d < per_step; d++) {
                p[d] += values[d] + slopes[d] * along;
            }
            continue;
        }
        for (u32 q = 0; q < s.each; q++) {
            float change = values[first + q] + slopes[first + q] * along;
            const bool is_cut = s.target > 0 && s.gap_sign != 0;
            if (is_cut && s.constrained) {
                // What is cut off here depends on where this target was, and passing that on could move later
                // ones against a constraint. So each is cut off by itself.
                for (u32 t = s.target; t < s.n_targets; t++) {
                    const u32 o = t * s.each + q;
                    p[o] = beyond(s, t, p[o] + change * s.rates[t - s.target], p[o - s.each]);
                }
                continue;
            }
            if (is_cut) {
                const float old = p[s.target * s.each + q];
                change = beyond(s, s.target, old + change, p[(s.target - 1) * s.each + q]) - old;
            }
            // Later targets start from this one.
            for (u32 t = s.target; t < s.n_targets; t++) {
                p[t * s.each + q] += change * s.rates[t - s.target];
            }
        }
    }
}

#define SQUARED 0
#define ABSOLUTE 1
#define HUBER 2
#define QUANTILE 3
#define CLASSES 4
#define BID 5

// `Objective::class_loss`, with the weight of the class.
static __device__ __forceinline__ double class_loss(const float *scores, u32 k, u32 y, const Classes &classes) {
    const float total = normaliser(scores, k);
    const double ln = scores[y] - total, strength = classes.strength;
    double loss = -ln;
    if (classes.kind == FOCAL) {
        const double rest = 1.0 - exp(ln);
        loss = -pow(rest > 0.0 ? rest : 0.0, strength) * ln;
    } else if (classes.kind == OPPOSITE_PENALTY && y != 1) {
        loss = strength * exp((double)(scores[2 - y] - total)) - ln;
    } else if (classes.kind == WRONG_SIDE && y != 1) {
        const float right[2] = {scores[1], scores[y]};
        loss = -strength * (double)(normaliser(right, 2) - total) - ln;
    }
    return classes.weights[y] * loss;
}

// For every `chunk` of the rows the weighted loss.
extern "C" __global__ void loss(Targets t, Classes classes, u32 kind, u32 n, u32 chunk, double *out) {
    const u32 first = blockIdx.x * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    double own[1] = {0.0};
    for (u32 i = first + threadIdx.x; i < end; i += blockDim.x) {
        const float *pred = t.pred + (u64)i * t.width;
        for (u32 a = 0; a < t.y_width; a++, pred += t.each) {
            const u64 at = (u64)i * t.y_width + a;
            const float y = t.y[at];
            if (y != y) {
                continue;
            }
            const double w = t.weight ? t.weight[at] : 1.0;
            if (kind == CLASSES) {
                own[0] += w * class_loss(pred, t.each, (u32)y, classes);
                continue;
            }
            for (u32 q = 0; q < t.each; q++) {
                const double r = pred[q] - y, size = fabs(r), limit = t.delta;
                double loss = size;
                if (kind == SQUARED) {
                    loss = r * r;
                } else if (kind == HUBER) {
                    loss = size <= limit ? 0.5 * r * r : limit * (size - 0.5 * limit);
                } else if (kind == QUANTILE) {
                    const double share = t.quantiles[q];
                    loss = r > 0.0 ? (1.0 - share) * r : -share * r;
                } else if (kind == BID) {
                    const double p = pred[q], s = classes.strength;
                    loss = -exp(p) * sigmoid((y - p) / s);
                }
                own[0] += w * loss;
            }
        }
    }
    gather<1>(own, out + blockIdx.x);
}

// What the sums of the evaluation data add up, as `kind` in eval.rs numbers them. The first losses are those
// above, and MAPE is one more.
#define RELATIVE 6
#define MEAN_ABSOLUTE 7
#define MEAN_SQUARED 8
#define MEAN_RELATIVE 9
#define SYMMETRIC 10
#define WEIGHTED_ABSOLUTE 11
#define PINBALL 12
#define CRPS 13
#define CLASS_LOG_LOSS 14
#define BRIER 15
#define ERROR_RATE 16

// Keeps the logarithm of a probability of 0 finite.
#define TINY 1e-15

// The evaluation data, of which an item is a step of a window: `k` targets with `nq` quantiles or classes each.
// `y` and `weight` have `k` numbers for every item, and forecasts `k * nq`.
struct EvalJob {
    const float *y;
    const float *weight;
    const float *levels;
    const double *shares;
    // What `predict` needs: the sizes of balanced targets, what normalised windows were shifted and scaled by, and
    // the classes that pass each threshold. Null if there is nothing to do.
    const float *sizes;
    const double *center;
    const double *scale;
    const u8 *events;
    u32 kind;
    u32 classes;
    u32 n;
    u32 horizon;
    u32 k;
    u32 nq;
    u32 n_events;
    // 1 if forecasts come with ascending targets, -1 with descending ones, 0 as they are.
    int order;
    // Where the Huber loss turns linear, or the smoothing of bids.
    float delta;
    u32 unused;
};

// Orders as `f32::total_cmp` does.
static __device__ __forceinline__ int rank_of(float v) {
    const int bits = __float_as_int(v);
    return bits ^ (int)((u32)(bits >> 31) >> 1);
}

static __device__ __forceinline__ void sort(float *v, u32 n, u32 stride) {
    for (u32 i = 1; i < n; i++) {
        const float x = v[i * stride];
        u32 j = i;
        for (; j > 0 && rank_of(v[(j - 1) * stride]) > rank_of(x); j--) {
            v[j * stride] = v[(j - 1) * stride];
        }
        v[j * stride] = x;
    }
}

// `Model::as_predicted` in metric.rs: the forecasts as `predict` gives them, or unsorted without `ordered`.
extern "C" __global__ void eval_forecasts(EvalJob e, const float *pred, u32 ordered, float *out) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.n) {
        return;
    }
    const u32 k = e.k, nq = e.nq, width = k * nq;
    pred += (u64)i * width;
    out += (u64)i * width;
    if (e.classes) {
        for (u32 t = 0; t < width; t += nq) {
            const float total = normaliser(pred + t, nq);
            for (u32 c = t; c < t + nq; c++) {
                out[c] = expf(pred[c] - total);
            }
        }
        return;
    }
    for (u32 o = 0; o < width; o++) {
        out[o] = pred[o];
    }
    if (ordered && nq > 1) {
        for (u32 t = 0; t < width; t += nq) {
            sort(out + t, nq, 1);
        }
    }
    if (e.sizes) {
        for (u32 o = 0; o < width; o++) {
            out[o] *= e.sizes[o / nq];
        }
    }
    if (e.center) {
        for (u32 o = 0; o < width; o++) {
            const u64 own = (u64)(i / e.horizon) * k + o / nq;
            out[o] = (float)((double)out[o] * e.scale[own] + e.center[own]);
        }
    }
    if (ordered && e.order != 0) {
        const float sign = (float)e.order;
        for (u32 o = 0; o < width; o++) {
            out[o] *= sign;
        }
        for (u32 q = 0; q < nq; q++) {
            sort(out + q, k, nq);
        }
        for (u32 o = 0; o < width; o++) {
            out[o] *= sign;
        }
    }
}

// `class_score` in metric.rs.
static __device__ __forceinline__ double class_score(const EvalJob &e, u32 y, const float *p) {
    if (e.n_events == 0) {
        if (e.kind == CLASS_LOG_LOSS) {
            return -log(fmax((double)p[y], TINY));
        }
        if (e.kind == BRIER) {
            double sum = 0.0;
            for (u32 c = 0; c < e.nq; c++) {
                const double error = (double)p[c] - (c == y ? 1.0 : 0.0);
                sum += error * error;
            }
            return sum;
        }
        u32 best = 0;
        for (u32 c = 1; c < e.nq; c++) {
            best = p[c] > p[best] ? c : best;
        }
        return best != y ? 1.0 : 0.0;
    }
    double total = 0.0;
    for (u32 event = 0; event < e.n_events; event++) {
        const u8 *passes = e.events + (u64)event * e.nq;
        double beyond = 0.0;
        for (u32 c = 0; c < e.nq; c++) {
            if (passes[c]) {
                beyond += p[c];
            }
        }
        const double forecast = (double)(float)fmin(beyond, 1.0);
        const double passed = passes[y] ? 1.0 : 0.0;
        if (e.kind == CLASS_LOG_LOSS) {
            total += -log(fmax(passes[y] ? forecast : 1.0 - forecast, TINY));
        } else {
            total += (forecast - passed) * (forecast - passed);
        }
    }
    return total / e.n_events;
}

// What forecast `p` of quantile `q` adds to the sum and the denominator, before the weight of its target `y`.
static __device__ __forceinline__ void score_of(const EvalJob &e, float y, float p, u32 q, double *sum, double *n) {
    *n = 1.0;
    if (e.kind < MEAN_ABSOLUTE) {
        // `Objective::loss`.
        const double r = p - y, size = fabs(r), limit = e.delta;
        *sum = size;
        if (e.kind == SQUARED) {
            *sum = r * r;
        } else if (e.kind == HUBER) {
            *sum = size <= limit ? 0.5 * r * r : limit * (size - 0.5 * limit);
        } else if (e.kind == QUANTILE) {
            const double level = e.levels[q];
            *sum = fmax(-level * r, (1.0 - level) * r);
        } else if (e.kind == BID) {
            *sum = -exp((double)p) * sigmoid(((double)y - p) / limit);
        } else if (e.kind == RELATIVE) {
            *sum = size * (double)(1.0f / fmaxf(fabsf(y), 1.0f));
        }
        return;
    }
    const double target = y, forecast = p, error = fabs(target - forecast);
    *sum = error;
    if (e.kind == PINBALL || e.kind == CRPS) {
        const double level = e.levels[q], miss = target - forecast;
        *sum = fmax(level * miss, (level - 1.0) * miss);
        if (e.kind == CRPS) {
            *sum = 2.0 * e.shares[q] * *sum;
            *n = e.shares[q];
        }
    } else if (e.kind == MEAN_SQUARED) {
        *sum = error * error;
    } else if (e.kind == MEAN_RELATIVE) {
        *sum = error / fmax(fabs(target), 1.0);
    } else if (e.kind == SYMMETRIC) {
        const double size = fabs(target) + fabs(forecast);
        *sum = size > 0.0 ? 2.0 * error / size : 0.0;
    } else if (e.kind == WEIGHTED_ABSOLUTE) {
        *n = fabs(target);
    }
}

// For every `chunk` of the items the weighted sum and denominator of one group of outputs, or of all outputs if
// there is one group. A group is a target and quantile, or a target for classes; see `Model::group`.
extern "C" __global__ void eval_sums(EvalJob e, Classes classes, const float *pred, u32 n_groups, u32 chunk,
                                     double *out) {
    const u32 first = blockIdx.x * chunk, group = blockIdx.y;
    const u32 end = e.n - first < chunk ? e.n : first + chunk;
    u32 t0 = 0, t1 = e.k, q0 = 0, q1 = e.nq;
    if (n_groups > 1) {
        t0 = e.classes ? group : group / e.nq;
        t1 = t0 + 1;
        if (!e.classes) {
            q0 = group % e.nq;
            q1 = q0 + 1;
        }
    }
    double own[2] = {0.0, 0.0};
    for (u32 i = first + threadIdx.x; i < end; i += blockDim.x) {
        for (u32 t = t0; t < t1; t++) {
            const u64 at = (u64)i * e.k + t;
            const float y = e.y[at];
            if (y != y) {
                continue;
            }
            const double w = e.weight ? e.weight[at] : 1.0;
            const float *p = pred + (u64)i * e.k * e.nq + t * e.nq;
            if (e.classes) {
                if (e.kind == CLASSES) {
                    own[0] += w * class_loss(p, e.nq, (u32)y, classes);
                    own[1] += w * classes.weights[(u32)y];
                } else {
                    own[0] += w * class_score(e, (u32)y, p);
                    own[1] += w;
                }
                continue;
            }
            for (u32 q = q0; q < q1; q++) {
                double sum, n;
                score_of(e, y, p[q], q, &sum, &n);
                own[0] += w * sum;
                own[1] += w * n;
            }
        }
    }
    gather<2>(own, out + 2 * ((u64)group * gridDim.x + blockIdx.x));
}

// Copies the forecasts of the groups that are at their best.
extern "C" __global__ void eval_keep(EvalJob e, const float *pred, const u32 *better, float *kept) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e.n) {
        return;
    }
    const u32 width = e.k * e.nq;
    for (u32 o = 0; o < width; o++) {
        if (better[e.classes ? o / e.nq : o]) {
            kept[(u64)i * width + o] = pred[(u64)i * width + o];
        }
    }
}

// Which of several models the forecasts of a row come from that `neighbors` read: the one that never saw its
// targets.
struct Folds {
    const float *const *preds;
    u32 n_folds;
    u32 n_windows;
    u32 steps;
    u32 width;
    // Of the part of the rows, whose rows are numbered from 0. `n_windows` is of all parts.
    u32 first_window;
    u32 unused;
};

static __device__ __forceinline__ const float *honest(const Folds &f, u32 row) {
    const u32 fold = (u32)((u64)(row / f.steps + f.first_window) * f.n_folds / f.n_windows);
    return f.preds[fold] + (u64)row * f.width;
}

// The forecasts of these rows.
extern "C" __global__ void read_forecasts(Folds f, const u32 *rows, u32 n, float *out) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float *pred = honest(f, rows[i]);
        for (u32 o = 0; o < f.width; o++) {
            out[(u64)i * f.width + o] = pred[o];
        }
    }
}

// Writes the bins of all forecasts to where the columns `slots` read, one for each output. They have 256 edges
// each, the first `n_edges` of which count.
extern "C" __global__ void bin_forecasts(Folds f, u32 n, const Slot *slots, const float *edges, const u32 *n_edges,
                                         u8 *bins) {
    const u32 row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }
    const float *pred = honest(f, row);
    for (u32 o = 0; o < f.width; o++) {
        const float *own = edges + o * 256;
        u32 low = 0, high = n_edges[o];
        while (low < high) {
            const u32 middle = (low + high) / 2;
            if (own[middle] < pred[o]) {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        bins[place_of_row(slots[o], f.steps, row)] = pred[o] != pred[o] ? 0 : 1 + low;
    }
}

// Named after the width of the sketch.
#define KERNELS(W)                                                                                           \
    extern "C" __global__ void gradients_##W(Targets targets, const float *hess, const float *projection,    \
                                             u32 n, float *grad) {                                           \
        gradients<W>(targets, hess, projection, n, grad);                                                    \
    }                                                                                                        \
    extern "C" __global__ void measure_##W(const float *grad, u32 stride, const u32 *rows, u32 n, u32 chunk, \
                                           double *out) {                                                    \
        measure<W>(grad, stride, rows, n, chunk, out);                                                       \
    }                                                                                                        \
    extern "C" __global__ void quantize_##W(const float *grad, u32 n, Scales scales, u32 *values) {          \
        quantize<W>(grad, n, scales, values);                                                                \
    }                                                                                                        \
    extern "C" __global__ void search_##W(Search s, const i64 *own, i64 *parent, const u32 *n_bins,          \
                                          const int *signs, Found *found) {                                  \
        search<W>(s, own, parent, n_bins, signs, found);                                                     \
    }                                                                                                        \
    extern "C" __global__ void question_##W(Search s, const i64 *const *leaves, u32 n_leaves,                \
                                            const u32 *n_bins, const int *signs, Found *found) {             \
        question<W>(s, leaves, n_leaves, n_bins, signs, found);                                              \
    }                                                                                                        \
    extern "C" __global__ void gains_##W(Search s, const i64 *const *leaves, u32 n_leaves, u32 col,          \
                                         u32 bins, int sign, u32 threshold, u32 missing_left,                \
                                         Found *found) {                                                     \
        gains<W>(s, leaves, n_leaves, col, bins, sign, threshold, missing_left, found);                      \
    }

KERNELS(1)
KERNELS(2)
KERNELS(4)
KERNELS(8)
KERNELS(16)
