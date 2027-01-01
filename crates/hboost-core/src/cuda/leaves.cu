// What leaves hold: their values, and the lines that they follow. leaves.rs starts these kernels.
//
// Sums of floating point numbers are added up in a fixed order; see `gather`. Medians and quantiles add up
// integers instead, whose order does not matter.

#include "common.h"

// Outputs that one block does.
#define LANES 4

// The part of a job that one block does.
struct Unit {
    u32 job;
    u32 start;
    u32 end;
};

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
            w = bag ? w * bag[row / job.steps] : w;
            own[0] += (double)w * within(job, v);
            own[1] += w;
        }
    }
    gather<2>(own, out + (u64)blockIdx.x * 2);
}

// What the `d`-th output of a row still lacks, and its weight. A missing target has none.
static __device__ __forceinline__ float lack_of(const Targets &t, u32 row, u32 d, float &w) {
    const u64 at = (u64)row * t.y_width + t.targets[d];
    const float y = t.y[at];
    if (y != y) {
        w = 0.0f;
        return 0.0f;
    }
    w = weight_of(t, row, at);
    if (t.terms) {
        // A Newton step: the loss is close to a squared error with the second derivative as weight.
        const float *term = t.terms + ((u64)row * t.dims + d) * 2;
        w = w * term[1];
        if (!(term[1] > 0.0f)) {
            return 0.0f;  // The class has no weight.
        }
        return -term[0] / term[1];
    }
    return y - t.pred[(u64)row * t.width + t.outputs[d]];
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
// it. `levels` and `middles` centre them. For quantiles (K = 4) also what the least-squares slope needs, and the
// sum of the weights times the distances from the middle.
template <int K>
static __device__ __forceinline__ void pull_at(const float *raw, const Job *jobs, const Unit *units,
                                               const u32 *rows, const Targets &t, const float *values,
                                               const float *levels, const float *middles, double *out) {
    const Unit unit = units[blockIdx.x];
    const Job job = jobs[unit.job];
    const u32 first = blockIdx.y * LANES;
    const u32 lanes = t.dims - first < LANES ? t.dims - first : LANES;
    const u64 at = (u64)unit.job * t.dims + first;
    double own[K * LANES];
    for (int k = 0; k < K * LANES; k++) {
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
            own[l * K] -= w * z * gradient_of(t, 0.0f - r, first + l);
            own[l * K + 1] += w * z * z;
            if (K == 4) {
                own[l * K + 2] += w * z * r;
                own[l * K + 3] += w * fabsf(z);
            }
        }
    }
    __shared__ double sums[K * LANES];
    gather<K * LANES>(own, sums);
    __syncthreads();
    for (u32 k = threadIdx.x; k < lanes * K; k += blockDim.x) {
        out[((u64)blockIdx.x * t.dims + first) * K + k] = sums[k];
    }
}

extern "C" __global__ void pull(const float *raw, const Job *jobs, const Unit *units, const u32 *rows,
                                Targets t, const float *values, const float *levels, const float *middles,
                                double *out) {
    pull_at<2>(raw, jobs, units, rows, t, values, levels, middles, out);
}

extern "C" __global__ void pull_quantile(const float *raw, const Job *jobs, const Unit *units, const u32 *rows,
                                         Targets t, const float *values, const float *levels,
                                         const float *middles, double *out) {
    pull_at<4>(raw, jobs, units, rows, t, values, levels, middles, out);
}

// Quantiles are found digit by digit. `tally` adds up the weights of the numbers that begin with the digits
// found so far, by their next digit of 8 bits. `pick` chooses the one in which the wanted share of the weight
// is reached. After four rounds that is all of a number, exactly.

#define DIGITS 256

// The numbers whose quantiles are wanted, of which every job has some for each of `dims` outputs.
#define ALL_ROWS 0      // What rows lack beyond their value on the line, which only moves those that it covers.
#define COVERED_ROWS 1  // The same, for rows that the line covers.
#define RATIOS 2        // The slopes that would take them to their targets, for the same rows.
#define INPUTS 3        // Not that, but the values that the line covers. They all count the same.

struct Points {
    // Of each job and output; see `point`.
    const float *values;
    const float *levels;
    const float *middles;
    const float *tilts;
    // Brings weights up to integers.
    const double *scales;
    u32 kind;
    u32 dims;
};

struct State {
    // The weight that numbers up to the wanted one have.
    double goal;
    // The digits found so far, and the weight of all numbers below them.
    u32 digits;
    u32 seen;
    // Whether there are any.
    u32 found;
    u32 unused;
};

// Orders integers like the numbers.
static __device__ __forceinline__ u32 key_of(float v) {
    const u32 bits = __float_as_uint(v);
    return bits >> 31 ? ~bits : bits | 0x80000000u;
}

// The number that a row has for output `d`, and its weight, which is 0 if it does not count. The job's own
// parameters start at `at`. `z` is the input of its line, if that covers the row.
static __device__ __forceinline__ float point(const Targets &t, const Points &p, const Job &job, u64 at, u32 row,
                                              u32 d, bool covered, float z, float &w) {
    if (p.kind == INPUTS) {
        w = 1.0f;
        return z;
    }
    const float r = lack_of(t, row, d, w) - p.values[at + d] - p.levels[at + d];
    if (p.kind == ALL_ROWS) {
        return r - p.tilts[at + d] * (covered ? within(job, z) - job.middle : 0.0f);
    }
    const float along = within(job, z) - p.middles[at + d];
    if (p.kind == COVERED_ROWS) {
        return r - p.tilts[at + d] * along;
    }
    // Here, `tilts` has the level that the points are turned around.
    w = along != 0.0f ? w * fabsf(along) : 0.0f;
    return (r - p.tilts[at + d]) / along;
}

extern "C" __global__ void tally(const float *raw, const Job *jobs, const Unit *units, const u32 *rows, Targets t,
                                 Points p, const State *states, u32 round, u32 *tallies) {
    __shared__ u32 sums[LANES * DIGITS];
    const Unit unit = units[blockIdx.x];
    const Job job = jobs[unit.job];
    const u32 first = blockIdx.y * LANES;
    const u32 lanes = p.dims - first < LANES ? p.dims - first : LANES;
    const u64 at = (u64)unit.job * p.dims;
    for (u32 i = threadIdx.x; i < LANES * DIGITS; i += blockDim.x) {
        sums[i] = 0;
    }
    __syncthreads();
    const u32 shift = 24 - 8 * round;
    // What does not depend on the row, read once per lane.
    double scale_d[LANES];
    float scale_f[LANES];
    bool scale_exact[LANES];
    u32 digits[LANES];
    bool found[LANES];
    for (u32 l = 0; l < lanes; l++) {
        const u32 d = first + l;
        const State state = states[at + d];
        scale_d[l] = p.scales[at + d];
        scale_f[l] = (float)scale_d[l];
        scale_exact[l] = (double)scale_f[l] == scale_d[l];
        digits[l] = state.digits;
        found[l] = state.found;
    }
    for (u32 i = unit.start + threadIdx.x; i < unit.end; i += blockDim.x) {
        const u32 row = rows[i];
        const float z = job.has_line ? value_at(raw, job, row) : 0.0f;
        const bool covered = job.has_line && applies(job, z);
        if (!covered && p.kind != ALL_ROWS) {
            continue;
        }
        for (u32 l = 0; l < lanes; l++) {
            const u32 d = first + l;
            float w;
            const float v = point(t, p, job, at, row, d, covered, z, w);
            if (!(w > 0.0f)) {
                continue;
            }
            const u32 key = key_of(v);
            if (round > 0 && (!found[l] || (key >> shift) >> 8 != digits[l])) {
                continue;
            }
            // `(u32)(w * scale + 0.5)`. A scale is a power of two, so `w * scale` is exact in float unless it
            // overflows or turns subnormal; the float path is then the same, and `v - f` is exact too. Otherwise
            // (the scale is not a float, or the product is out of the normal range) the double path is kept.
            const float product = w * scale_f[l];
            u32 whole;
            if (scale_exact[l] && product >= 1.17549435e-38f && product < 2147483648.0f) {
                const float f = floorf(product);
                whole = (u32)f + (product - f >= 0.5f ? 1u : 0u);
            } else {
                whole = (u32)(w * scale_d[l] + 0.5);
            }
            // Whatever counts at all counts something.
            atomicAdd(sums + l * DIGITS + ((key >> shift) & (DIGITS - 1)), whole > 0 ? whole : 1);
        }
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < lanes * DIGITS; i += blockDim.x) {
        if (sums[i] > 0) {
            atomicAdd(tallies + (at + first) * DIGITS + i, sums[i]);
        }
    }
}

// Adds the `n` tallies that another part made.
extern "C" __global__ void add_tallies(const u32 *from, u32 n, u32 *to) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        to[i] += from[i];
    }
}

// Of each of `n` quantiles the next digit. `goals` has the share of the weight that numbers up to it have, and
// what to add to that.
extern "C" __global__ void pick(const u32 *tallies, const double *goals, u32 n, u32 round, State *states) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    tallies += (u64)i * DIGITS;
    State state = states[i];
    if (round == 0) {
        double all = 0.0;
        for (u32 b = 0; b < DIGITS; b++) {
            all += tallies[b];
        }
        // `quantile_goal` in objective.rs.
        state.goal = goals[2 * i] * all * (1.0 - 1e-7) + goals[2 * i + 1];
        state.digits = state.seen = 0;
        state.found = 1;
        state.unused = 0;
    } else if (!state.found) {
        return;
    }
    state.found = 0;
    for (u32 b = 0; b < DIGITS; b++) {
        if (tallies[b] > 0 && (double)state.seen + tallies[b] >= state.goal) {
            state.digits = state.digits << 8 | b;
            state.found = 1;
            break;
        }
        state.seen += tallies[b];
    }
    states[i] = state;
}
