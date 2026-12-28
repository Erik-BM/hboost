// Histograms of one leaf, over many columns at once.
//
// A block takes a few columns and up to `chunk` rows. It adds them up in shared memory, and then
// adds its result to the 64-bit sums of the leaf. Everything is an integer, so the order in which
// threads get there does not matter.

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

// Mirrors `DeviceSlot` in mod.rs.
struct Slot {
    u64 offset;
    u32 anchor;
    u32 unused;
};

extern __shared__ u32 cells[];

// Adds to a 64-bit sum that is kept as two words, the lower one first.
static __device__ __forceinline__ void add_wide(u32 *cell, int value) {
    const u32 low = (u32)value;
    const u32 old = atomicAdd(cell, low);
    const u32 high = (value < 0 ? ~0u : 0u) + (old + low < old ? 1u : 0u);
    if (high != 0) {
        atomicAdd(cell + 1, high);
    }
}

// `V` numbers per row: the sketched gradients, the weight and the count. `input` holds the `n` rows
// of the leaf, and then `n` integers for each of these numbers. With `WIDE`, shared memory holds
// 64-bit sums, otherwise 32-bit ones that `chunk` rows must not overflow.
template <int V, bool WIDE>
static __device__ __forceinline__ void fill(const u8 *bins, const u32 *anchors, u32 table_rows,
                                            const Slot *slots, u32 columns, const u32 *input, u32 n,
                                            u32 max_bins, u32 per_block, u32 chunk, u64 *sums) {
    const int WORDS = WIDE ? 2 : 1;
    const u32 thread = threadIdx.x, threads = blockDim.x;
    const u32 first_column = blockIdx.x * per_block;
    const u32 own = columns - first_column < per_block ? columns - first_column : per_block;
    const u32 first = blockIdx.y * chunk;
    const u32 end = n - first < chunk ? n : first + chunk;
    const u32 size = own * max_bins * V;

    for (u32 i = thread; i < size * WORDS; i += threads) {
        cells[i] = 0;
    }
    __syncthreads();

    for (u32 i = first + thread; i < end; i += threads) {
        const u32 row = input[i];
        int values[V];
        for (int v = 0; v < V; v++) {
            values[v] = (int)input[(u64)(v + 1) * n + i];
        }
        // Neighbouring threads start at different columns. Their rows are often neighbours in time
        // and fall into the same bin of a column, where they would wait for each other.
        u32 c = thread % own;
        for (u32 k = 0; k < own; k++) {
            const Slot slot = slots[first_column + c];
            // Wraps around like the offsets of the CPU.
            const u64 at = anchors[(u64)slot.anchor * table_rows + row] + slot.offset;
            u32 *cell = cells + (c * max_bins + bins[at]) * (V * WORDS);
            for (int v = 0; v < V; v++) {
                if (WIDE) {
                    add_wide(cell + 2 * v, values[v]);
                } else {
                    atomicAdd(cell + v, (u32)values[v]);
                }
            }
            c = c + 1 == own ? 0 : c + 1;
        }
    }
    __syncthreads();

    u64 *out = sums + (u64)first_column * max_bins * V;
    for (u32 i = thread; i < size; i += threads) {
        const u64 sum = WIDE ? (u64)cells[2 * i + 1] << 32 | cells[2 * i]
                             : (u64)(long long)(int)cells[i];
        if (sum != 0) {
            atomicAdd(out + i, sum);
        }
    }
}

#define KERNEL(NAME, V, WIDE)                                                                      \
    extern "C" __global__ void NAME(const u8 *bins, const u32 *anchors, u32 table_rows,            \
                                    const Slot *slots, u32 columns, const u32 *input, u32 n,       \
                                    u32 max_bins, u32 per_block, u32 chunk, u64 *sums) {           \
        fill<V, WIDE>(bins, anchors, table_rows, slots, columns, input, n, max_bins, per_block,    \
                      chunk, sums);                                                                \
    }

// Named after the width of the sketch.
KERNEL(narrow_1, 3, false)
KERNEL(narrow_2, 4, false)
KERNEL(narrow_4, 6, false)
KERNEL(narrow_8, 10, false)
KERNEL(narrow_16, 18, false)
KERNEL(wide_1, 3, true)
KERNEL(wide_2, 4, true)
KERNEL(wide_4, 6, true)
KERNEL(wide_8, 10, true)
KERNEL(wide_16, 18, true)
