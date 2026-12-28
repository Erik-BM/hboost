// Everything a tree needs besides its histograms: gradients, splits, rows, leaves, forecasts and loss.
//
// Sums of floating point numbers are added up in a fixed order, so every run gives the same model: a
// thread has its own share of a block, the shares are added one after the other, and the CPU adds up the
// blocks. Structs mirror those in train.rs.

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define THREADS 256
// Outputs that one block of the kernels for leaves does.
#define LANES 4

// The input of window `i` is at `first + i * stride`.
struct Slot {
    u64 first;
    u64 stride;
};

// Which side of a node the bins of a column go to.
struct Question {
    Slot slot;
    u32 threshold;
    u32 missing_left;
};

static __device__ __forceinline__ bool goes_left(const u8 *bins, const Question &q, u32 window) {
    const u32 bin = bins[q.slot.first + window * q.slot.stride];
    return bin == 0 ? q.missing_left != 0 : bin <= q.threshold;
}

static __device__ __forceinline__ float clamp(float v, float limit) {
    return v > limit ? limit : v < -limit ? -limit : v;
}

// Adds up what every thread of the block has in `own`, of which each thread does a few. The first ones
// are the largest instead, if `largest` says so.
template <int K>
static __device__ __forceinline__ void gather(const double *own, double *out, int largest = 0) {
    __shared__ double parts[K][THREADS];
    for (int k = 0; k < K; k++) {
        parts[k][threadIdx.x] = own[k];
    }
    __syncthreads();
    for (u32 k = threadIdx.x; k < K; k += blockDim.x) {
        double all = parts[k][0];
        for (u32 t = 1; t < blockDim.x; t++) {
            const double part = parts[k][t];
            all = (int)k >= largest ? all + part : part > all ? part : all;
        }
        out[k] = all;
    }
}

// Targets, forecasts and weights, a row of `width` for every window.
struct Targets {
    const float *y;
    const float *pred;
    // Null if all targets, or all windows, count the same.
    const float *weight;
    const float *bag;
    // Where the outputs of the tree are in a row.
    const u32 *outputs;
    u32 width;
    u32 dims;
    // What residuals are cut off at.
    float delta;
    u32 unused;
};

static __device__ __forceinline__ float weight_of(const Targets &t, u32 window, u64 at) {
    const float given = t.weight ? t.weight[at] : 1.0f;
    return t.bag ? given * t.bag[window] : given;
}

// `grad` has a block of `n` numbers for each axis of the sketch, and one for the weights.
template <int W>
static __device__ __forceinline__ void gradients(const Targets &t, const float *hess,
                                                 const float *projection, u32 n, float *grad) {
    const u32 window = blockIdx.x * blockDim.x + threadIdx.x;
    if (window >= n) {
        return;
    }
    float out[W];
    for (int k = 0; k < W; k++) {
        out[k] = 0.0f;
    }
    for (u32 d = 0; d < t.dims; d++) {
        const u64 at = (u64)window * t.width + t.outputs[d];
        const float y = t.y[at];
        if (y != y) {
            continue;
        }
        const float g = weight_of(t, window, at) * clamp(t.pred[at] - y, t.delta);
        for (int k = 0; k < W; k++) {
            out[k] += g * projection[d * W + k];
        }
    }
    for (int k = 0; k < W; k++) {
        grad[(u64)k * n + window] = out[k];
    }
    grad[(u64)W * n + window] = t.bag ? hess[window] * t.bag[window] : hess[window];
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
    const u32 window = blockIdx.x * blockDim.x + threadIdx.x;
    if (window >= n) {
        return;
    }
    // At this size, the last bit of a number stands for one.
    const double shift = 6755399441055744.0;
    for (int k = 0; k <= W; k++) {
        const u64 at = (u64)k * n + window;
        values[at] = (u32)__double2loint(grad[at] * scales.of[k] + shift);
    }
    values[(u64)(W + 1) * n + window] = (u32)scales.of[W + 1];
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
    u32 max_bins;
};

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
    const u32 V = W + 2, n = s.max_bins;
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
    const u32 V = W + 2, n = s.max_bins;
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
    const u64 first = (u64)col * s.max_bins * V;
    own += first;
    if (parent) {
        parent += first;
        for (u32 b = threadIdx.x; b < s.max_bins; b += blockDim.x) {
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
    const u32 col = blockIdx.x, V = W + 2, n = s.max_bins;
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
        add_up<W>(s, leaves[l] + (u64)col * n * V, bins, score);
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
    const i64 *cells = leaves[leaf] + (u64)col * s.max_bins * V;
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

// Rows from `start` on, and the line that may go through them.
struct Job {
    Slot slot;
    u32 start;
    // The line covers values above `from`, or those below it.
    float from;
    u32 above;
    // It is flat outside these.
    float low;
    float high;
    float middle;
    u32 has_line;
    u32 unused;
};

// The part of a job that one block does.
struct Unit {
    u32 job;
    u32 start;
    u32 end;
};

static __device__ __forceinline__ bool applies(const Job &job, float v) {
    return job.above ? v > job.from : v < job.from;
}

static __device__ __forceinline__ float within(const Job &job, float v) {
    v = v > job.low ? v : job.low;
    return v < job.high ? v : job.high;
}

static __device__ __forceinline__ float value_at(const float *raw, const Job &job, u32 window) {
    return raw[job.slot.first + window * job.slot.stride];
}

// Minus the lowest value that a line covers, the highest one, and how many there are.
extern "C" __global__ void extent(const float *raw, const Job *jobs, const Unit *units, const u32 *rows,
                                  double *out) {
    const Unit unit = units[blockIdx.x];
    const Job job = jobs[unit.job];
    double own[3] = {-1e300, -1e300, 0.0};
    for (u32 i = unit.start + threadIdx.x; i < unit.end; i += blockDim.x) {
        const float v = value_at(raw, job, rows[i]);
        if (applies(job, v)) {
            own[0] = -v > own[0] ? -v : own[0];
            own[1] = v > own[1] ? v : own[1];
            own[2] += 1.0;
        }
    }
    gather<3>(own, out + (u64)blockIdx.x * 3, 2);
}

// The sum of the values that a line covers, times the weights of their rows, and the sum of these.
extern "C" __global__ void middle(const float *raw, const Job *jobs, const Unit *units, const u32 *rows,
                                  const float *row_weight, const float *bag, double *out) {
    const Unit unit = units[blockIdx.x];
    const Job job = jobs[unit.job];
    double own[2] = {0.0, 0.0};
    for (u32 i = unit.start + threadIdx.x; i < unit.end; i += blockDim.x) {
        const u32 row = rows[i];
        const float v = value_at(raw, job, row);
        if (applies(job, v)) {
            float w = row_weight ? row_weight[row] : 1.0f;
            w = bag ? w * bag[row] : w;
            own[0] += (double)w * within(job, v);
            own[1] += w;
        }
    }
    gather<2>(own, out + (u64)blockIdx.x * 2);
}

// What the `d`-th output of a row still lacks, and its weight. A missing target has none.
static __device__ __forceinline__ float lack_of(const Targets &t, u32 window, u32 d, float &w) {
    const u64 at = (u64)window * t.width + t.outputs[d];
    const float lack = t.y[at] - t.pred[at];
    if (lack != lack) {
        w = 0.0f;
        return 0.0f;
    }
    w = weight_of(t, window, at);
    return lack;
}

// For every output the sum of the weights, that of what rows lack beyond `values` and the line with
// `slopes`, and that of the line's input. With `only_line` just for rows that it covers.
extern "C" __global__ void level(const float *raw, const Job *jobs, const Unit *units, const u32 *rows,
                                 Targets t, u32 only_line, const float *values, const float *slopes,
                                 double *out) {
    const Unit unit = units[blockIdx.x];
    const Job job = jobs[unit.job];
    const u32 first = blockIdx.y * LANES;
    const u32 lanes = t.dims - first < LANES ? t.dims - first : LANES;
    double own[3 * LANES];
    for (int k = 0; k < 3 * LANES; k++) {
        own[k] = 0.0;
    }
    values += (u64)unit.job * t.dims + first;
    slopes += (u64)unit.job * t.dims + first;
    for (u32 i = unit.start + threadIdx.x; i < unit.end; i += blockDim.x) {
        const u32 row = rows[i];
        float z = 0.0f, along = 0.0f;
        if (job.has_line) {
            const float v = value_at(raw, job, row);
            if (applies(job, v)) {
                z = within(job, v);
                along = z - job.middle;
            } else if (only_line) {
                continue;
            }
        }
        for (u32 l = 0; l < lanes; l++) {
            float w;
            const float lack = lack_of(t, row, first + l, w);
            const float r = lack - values[l] - slopes[l] * along;
            own[l * 3] += w;
            own[l * 3 + 1] += (double)clamp(r, t.delta) * w;
            own[l * 3 + 2] += (double)z * w;
        }
    }
    __shared__ double sums[3 * LANES];
    gather<3 * LANES>(own, sums);
    __syncthreads();
    for (u32 k = threadIdx.x; k < lanes * 3; k += blockDim.x) {
        out[((u64)blockIdx.x * t.dims + first) * 3 + k] = sums[k];
    }
}

// For every output how strongly the rows pull at the slope of a line, and how far they are spread along
// it. `levels` and `middles` centre them.
extern "C" __global__ void pull(const float *raw, const Job *jobs, const Unit *units, const u32 *rows,
                                Targets t, const float *values, const float *levels, const float *middles,
                                double *out) {
    const Unit unit = units[blockIdx.x];
    const Job job = jobs[unit.job];
    const u32 first = blockIdx.y * LANES;
    const u32 lanes = t.dims - first < LANES ? t.dims - first : LANES;
    const u64 at = (u64)unit.job * t.dims + first;
    double own[2 * LANES];
    for (int k = 0; k < 2 * LANES; k++) {
        own[k] = 0.0;
    }
    for (u32 i = unit.start + threadIdx.x; i < unit.end; i += blockDim.x) {
        const u32 row = rows[i];
        const float v = value_at(raw, job, row);
        if (!applies(job, v)) {
            continue;
        }
        for (u32 l = 0; l < lanes; l++) {
            float w;
            const float r = lack_of(t, row, first + l, w) - values[at + l] - levels[at + l];
            const float z = within(job, v) - middles[at + l];
            own[l * 2] -= w * z * clamp(0.0f - r, t.delta);
            own[l * 2 + 1] += w * z * z;
        }
    }
    __shared__ double sums[2 * LANES];
    gather<2 * LANES>(own, sums);
    __syncthreads();
    for (u32 k = threadIdx.x; k < lanes * 2; k += blockDim.x) {
        out[((u64)blockIdx.x * t.dims + first) * 2 + k] = sums[k];
    }
}

struct Node {
    Question question;
    // Another node, or a leaf `~child` if negative.
    int left;
    int right;
};

// Adds a tree to the forecasts of all windows. Its outputs go to those from `first` on, and to every
// `dims` after them.
extern "C" __global__ void add_tree(const u8 *bins, const float *raw, const Node *nodes, u32 n_nodes,
                                    const Job *lines, const float *values, const float *slopes, float *pred,
                                    u32 n, u32 width, u32 dims, u32 first) {
    const u32 window = blockIdx.x * blockDim.x + threadIdx.x;
    if (window >= n) {
        return;
    }
    int at = n_nodes == 0 ? ~0 : 0;
    while (at >= 0) {
        at = goes_left(bins, nodes[at].question, window) ? nodes[at].left : nodes[at].right;
    }
    const u32 leaf = ~at;
    const Job line = lines[leaf];
    float along = 0.0f;
    if (line.has_line) {
        const float v = value_at(raw, line, window);
        along = applies(line, v) ? within(line, v) - line.middle : 0.0f;
    }
    pred += (u64)window * width;
    for (u32 d = 0; d < dims; d++) {
        const float value = values[(u64)leaf * dims + d], slope = slopes[(u64)leaf * dims + d];
        if (dims == width) {
            pred[d] = pred[d] + value + slope * along;
            continue;
        }
        const float change = value + slope * along;
        for (u32 o = first + d; o < width; o += dims) {
            pred[o] += change;
        }
    }
}

// For every `chunk` of the windows the weighted loss, and the weights.
extern "C" __global__ void loss(const float *y, const float *pred, const float *weight, u32 width, u32 n,
                                u32 chunk, u32 is_huber, float delta, double *out) {
    const u32 first = blockIdx.x * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    double own[2] = {0.0, 0.0};
    for (u32 i = first + threadIdx.x; i < end; i += blockDim.x) {
        for (u32 o = 0; o < width; o++) {
            const u64 at = (u64)i * width + o;
            const float target = y[at];
            if (target != target) {
                continue;
            }
            const double w = weight ? weight[at] : 1.0;
            const double r = pred[at] - target;
            const double size = r < 0.0 ? -r : r, limit = delta;
            const double own_loss = !is_huber       ? r * r
                                    : size <= limit ? 0.5 * r * r
                                                    : limit * (size - 0.5 * limit);
            own[0] += w * own_loss;
            own[1] += w;
        }
    }
    gather<2>(own, out + (u64)blockIdx.x * 2);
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
