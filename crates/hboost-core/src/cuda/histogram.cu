// Histograms of one leaf, over many columns at once.
//
// A block takes a few columns and up to `chunk` windows. It adds them up in shared memory, and then
// adds its result to the 64-bit sums of the leaf. Everything is an integer, so the order in which
// threads get there does not matter.

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

// Mirrors `DeviceSlot` in gpu.rs. The bin of window `i` is `bins[first + i * stride]`.
struct Slot {
    u64 first;
    u64 stride;
};

extern __shared__ u32 cells[];

// `V` numbers per window: the sketched gradients, the weight and the count. `values` has a block of
// `stride` integers for each of them. If `by_window`, it holds those of all windows, otherwise only
// those of the `n` windows of the leaf, in their order. The sums in shared memory have 32 bits, which
// `chunk` windows must not overflow.
template <int V>
static __device__ __forceinline__ void fill(const u8 *bins, const Slot *slots, u32 columns,
                                            const u32 *windows, u32 n, const u32 *values, u32 stride,
                                            u32 by_window, u32 max_bins, u32 per_block, u32 chunk,
                                            u64 *sums) {
    const u32 thread = threadIdx.x, threads = blockDim.x;
    const u32 first_column = blockIdx.x * per_block;
    const u32 own = columns - first_column < per_block ? columns - first_column : per_block;
    const u32 first = blockIdx.y * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    const u32 size = own * max_bins * V;

    for (u32 i = thread; i < size; i += threads) {
        cells[i] = 0;
    }
    __syncthreads();

    for (u32 i = first + thread; i < end; i += threads) {
        const u32 window = windows[i];
        const u32 from = by_window ? window : i;
        int own_values[V];
        for (int v = 0; v < V; v++) {
            own_values[v] = (int)values[(u64)v * stride + from];
        }
        // Neighbouring threads start at different columns. Their windows are often neighbours in time
        // and fall into the same bin of a column, where they would wait for each other.
        u32 c = thread % own;
        for (u32 k = 0; k < own; k++) {
            const Slot slot = slots[first_column + c];
            const u64 at = slot.first + window * slot.stride;
            u32 *cell = cells + (c * max_bins + bins[at]) * V;
            for (int v = 0; v < V; v++) {
                atomicAdd(cell + v, (u32)own_values[v]);
            }
            c = c + 1 == own ? 0 : c + 1;
        }
    }
    __syncthreads();

    u64 *out = sums + (u64)first_column * max_bins * V;
    for (u32 i = thread; i < size; i += threads) {
        const u64 sum = (u64)(long long)(int)cells[i];
        if (sum != 0) {
            atomicAdd(out + i, sum);
        }
    }
}

#define KERNEL(NAME, V)                                                                            \
    extern "C" __global__ void NAME(const u8 *bins, const Slot *slots, u32 columns,                \
                                    const u32 *windows, u32 n, const u32 *values, u32 stride,      \
                                    u32 by_window, u32 max_bins, u32 per_block, u32 chunk,         \
                                    u64 *sums) {                                                   \
        fill<V>(bins, slots, columns, windows, n, values, stride, by_window, max_bins, per_block,  \
                chunk, sums);                                                                      \
    }

// Named after the width of the sketch.
KERNEL(histogram_1, 3)
KERNEL(histogram_2, 4)
KERNEL(histogram_4, 6)
KERNEL(histogram_8, 10)
KERNEL(histogram_16, 18)
