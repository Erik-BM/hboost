// What the kernels have in common. Every file includes it once.
//
// Structs mirror those in device.rs, train.rs and leaves.rs.

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define THREADS 256

// Where a column reads. Row `r` is step `r % steps` of window `r / steps`, and `steps` is 1 if rows are whole
// windows. Columns that all steps of a window share have a `period` of 1, seasonal ones that of the season, and
// others move with the step.
struct Slot {
    u64 first;
    u32 stride;
    u32 period;
};

static __device__ __forceinline__ u64 place_of(const Slot &slot, u32 window, u32 step) {
    return slot.first + (u64)window * slot.stride + (step < slot.period ? step : step % slot.period);
}

static __device__ __forceinline__ u64 place_of_row(const Slot &slot, u32 steps, u32 row) {
    return steps == 1 ? place_of(slot, row, 0) : place_of(slot, row / steps, row % steps);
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

// What a tree is fitted to: a line of `y_width` targets and one of `width` forecasts for every row.
struct Targets {
    const float *y;
    const float *pred;
    // Laid out like `y`, and one for every window. Null if all are equal.
    const float *weight;
    const float *bag;
    // For classes and bids, the first and second derivative for every row and output of the tree. Otherwise null.
    const float *terms;
    // Where the outputs of the tree are among the forecasts of a row, and what targets they are for.
    const u32 *outputs;
    const u32 *targets;
    // Null if the best constant is a mean.
    const float *quantiles;
    u32 width;
    u32 y_width;
    u32 dims;
    // Quantiles or classes of each target.
    u32 each;
    // Rows of a window.
    u32 steps;
    // What residuals are cut off at.
    float delta;
};

static __device__ __forceinline__ float weight_of(const Targets &t, u32 row, u64 at) {
    const float given = t.weight ? t.weight[at] : 1.0f;
    return t.bag ? given * t.bag[row / t.steps] : given;
}

// `Objective::gradient` for a forecast that is too high by `r`.
static __device__ __forceinline__ float gradient_of(const Targets &t, float r, u32 d) {
    if (t.quantiles) {
        const float q = t.quantiles[d % t.each];
        return r > 0.0f ? 1.0f - q : r < 0.0f ? -q : 0.0f;
    }
    return clamp(r, t.delta);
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
    u32 steps;
};

static __device__ __forceinline__ bool applies(const Job &job, float v) {
    return job.above ? v > job.from : v < job.from;
}

static __device__ __forceinline__ float within(const Job &job, float v) {
    v = v > job.low ? v : job.low;
    return v < job.high ? v : job.high;
}

static __device__ __forceinline__ float value_at(const float *raw, const Job &job, u32 row) {
    return raw[place_of_row(job.slot, job.steps, row)];
}
