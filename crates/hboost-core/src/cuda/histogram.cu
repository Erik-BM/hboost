// Histograms of one leaf, over many columns at once.
//
// A block takes a few columns and up to `chunk` rows. It adds them up in shared memory, and then adds its
// result to the 64-bit sums of the leaf. Everything is an integer, so the order in which threads get there
// does not matter.
//
// Where steps are rows of their own, most columns still are constant within a window. They only need one
// entry for each, the sum of its rows.

#include "common.h"

extern __shared__ u32 cells[];

// `V` numbers per row: the sketched gradients, the weight and the count. `values` has a block of `stride`
// integers for each of them. If `by_row`, it holds those of all rows, otherwise only those of the `n` rows of
// the leaf, in their order. `found` may say that there are fewer. The sums in shared memory have 32 bits, which
// `chunk` rows must not overflow. The result is multiplied by two `shift` times.
template <int V>
static __device__ __forceinline__ void fill(const u8 *bins, const Slot *slots, u32 columns, const u32 *rows, u32 n,
                                            const u32 *found, u32 steps, const u32 *values, u32 stride, u32 by_row,
                                            u32 shift, u32 max_bins, u32 per_block, u32 chunk, u32 unit, u64 *sums) {
    const u32 thread = threadIdx.x, threads = blockDim.x;
    // With `unit`, every weight is one, so it is the count: the weight is not added up, and is taken from the count.
    const u32 weight = V - 2;
    const u32 first_column = blockIdx.x * per_block;
    const u32 own = columns - first_column < per_block ? columns - first_column : per_block;
    const u32 first = blockIdx.y * chunk;
    n = found ? *found : n;
    if (first >= n) {
        return;
    }
    const u32 end = n - first < chunk ? n : first + chunk;
    const u32 size = own * max_bins * V;

    for (u32 i = thread; i < size; i += threads) {
        cells[i] = 0;
    }
    __syncthreads();

    for (u32 i = first + thread; i < end; i += threads) {
        const u32 row = rows[i];
        const u32 window = steps == 1 ? row : row / steps, step = steps == 1 ? 0 : row % steps;
        const u32 from = by_row ? row : i;
        int own_values[V];
        for (int v = 0; v < V; v++) {
            own_values[v] = (int)values[(u64)v * stride + from];
        }
        // Neighbouring threads start at different columns. Their rows are often neighbours in time and fall
        // into the same bin of a column, where they would wait for each other.
        u32 c = thread % own;
        for (u32 k = 0; k < own; k++) {
            const u64 at = place_of(slots[first_column + c], window, step);
            u32 *cell = cells + (c * max_bins + bins[at]) * V;
            for (int v = 0; v < V; v++) {
                if (unit && v == (int)weight) {
                    continue;
                }
                atomicAdd(cell + v, (u32)own_values[v]);
            }
            c = c + 1 == own ? 0 : c + 1;
        }
    }
    __syncthreads();

    u64 *out = sums + (u64)first_column * max_bins * V;
    for (u32 i = thread; i < size; i += threads) {
        // The weight of a unit is the count, which is the next number of its bin.
        const bool from_count = unit && i % V == weight;
        const u64 sum = (u64)(i64)(int)cells[from_count ? i + 1 : i] << shift;
        if (sum != 0) {
            atomicAdd(out + i, sum);
        }
    }
}

// Adds the histograms of another part, number by number.
extern "C" __global__ void add_sums(const i64 *from, u32 n, i64 *to) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        to[i] += from[i];
    }
}

// Copies the values of the rows of a leaf into the order of the leaf: `out[v * n + i]` is value `v` of the
// `i`-th row. Columns that read the values by row would otherwise each read them again.
extern "C" __global__ void gather_values(const u32 *values, u32 stride, const u32 *rows, u32 n, u32 channels,
                                         u32 *out) {
    const u64 at = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (u64)channels * n) {
        return;
    }
    const u32 v = (u32)(at / n), i = (u32)(at % n);
    out[at] = values[(u64)v * stride + rows[i]];
}

static __device__ __forceinline__ bool starts_window(const u32 *rows, u32 i, u32 steps) {
    return i == 0 || rows[i] / steps != rows[i - 1] / steps;
}

// How many windows begin in each `chunk` of the rows of a leaf.
extern "C" __global__ void count_windows(const u32 *rows, u32 n, u32 steps, u32 chunk, u32 *counts) {
    __shared__ u32 all;
    const u32 first = blockIdx.x * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    if (threadIdx.x == 0) {
        all = 0;
    }
    __syncthreads();
    u32 own = 0;
    for (u32 i = first + threadIdx.x; i < end; i += blockDim.x) {
        own += starts_window(rows, i, steps);
    }
    atomicAdd(&all, own);
    __syncthreads();
    if (threadIdx.x == 0) {
        counts[blockIdx.x] = all;
    }
}

// The windows of a leaf in order, the sums of their rows and how many there are. The rows of a window follow
// each other. Sums are divided by two `shift` times, so that they are no larger than the values of a row can
// be. `counts` are those of `count_windows`.
template <int V>
static __device__ __forceinline__ void add_windows(const u32 *rows, u32 n, u32 steps, const u32 *values,
                                                   u32 stride, u32 shift, u32 chunk, const u32 *counts,
                                                   u32 *windows, u32 *out, u32 out_stride, u32 *found) {
    __shared__ u32 begin[THREADS], before[THREADS];
    const u32 thread = threadIdx.x, threads = blockDim.x;
    const u32 first = blockIdx.x * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    // A thread takes neighbours.
    const u32 share = chunk / threads;
    const u32 own = first + thread * share < end ? first + thread * share : end;
    const u32 own_end = end - own < share ? end : own + share;
    u32 count = 0;
    for (u32 i = own; i < own_end; i++) {
        count += starts_window(rows, i, steps);
    }
    begin[thread] = count;
    u32 blocks = 0;
    for (u32 b = thread; b < blockIdx.x; b += threads) {
        blocks += counts[b];
    }
    before[thread] = blocks;
    __syncthreads();
    u32 at = 0;
    for (u32 t = 0; t < threads; t++) {
        at += before[t] + (t < thread ? begin[t] : 0);
    }
    if (end == n && thread + 1 == threads) {
        *found = at + count;
    }
    for (u32 i = own; i < own_end; i++) {
        if (!starts_window(rows, i, steps)) {
            continue;
        }
        const u32 window = rows[i] / steps;
        i64 sums[V];
        for (int v = 0; v < V; v++) {
            sums[v] = 0;
        }
        // The last one may go on in the next block.
        for (u32 j = i; j < n && rows[j] / steps == window; j++) {
            for (int v = 0; v < V; v++) {
                sums[v] += (int)values[(u64)v * stride + rows[j]];
            }
        }
        windows[at] = window;
        for (int v = 0; v < V; v++) {
            out[(u64)v * out_stride + at] = (u32)((sums[v] + (((i64)1 << shift) >> 1)) >> shift);
        }
        at++;
    }
}

// Named after the width of the sketch.
#define KERNELS(W)                                                                                            \
    extern "C" __global__ void histogram_##W(                                                                 \
        const u8 *bins, const Slot *slots, u32 columns, const u32 *rows, u32 n, const u32 *found, u32 steps,  \
        const u32 *values, u32 stride, u32 by_row, u32 shift, u32 max_bins, u32 per_block, u32 chunk,         \
        u32 unit, u64 *sums) {                                                                                          \
        fill<W + 2>(bins, slots, columns, rows, n, found, steps, values, stride, by_row, shift, max_bins,     \
                    per_block, chunk, unit, sums);                                                                  \
    }                                                                                                         \
    extern "C" __global__ void add_windows_##W(const u32 *rows, u32 n, u32 steps, const u32 *values,          \
                                               u32 stride, u32 shift, u32 chunk, const u32 *counts,           \
                                               u32 *windows, u32 *out, u32 out_stride, u32 *found) {          \
        add_windows<W + 2>(rows, n, steps, values, stride, shift, chunk, counts, windows, out, out_stride,    \
                           found);                                                                            \
    }

KERNELS(1)
KERNELS(2)
KERNELS(4)
KERNELS(8)
KERNELS(16)
