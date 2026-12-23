// Eight-coordinate OM31 PCS primitives. No allocations, host field feedback,
// copies or joins occur in these entry points. They do not admit a proof.
#include "commitment/blake2s_protocol.cuh"
#include "common/circle_twiddle.cuh"
#include "custody.cuh"
#include "om31.cuh"
#include "pcs.h"
namespace stwo::cuda::rv64 {
__device__ __forceinline__ OM31 fri_pair(OM31 a, OM31 b, uint32_t inv_x, OM31 alpha) {
    return add(add(a, b), mul(alpha, scale(sub(a, b), inv_x)));
}
__device__ __forceinline__ OM31 fri_square(OM31 x) {
    const auto a = q::square(x.c0), b = q::square(x.c1);
    return {q::add(a, mul_u(b)), q::sub(q::square(q::add(x.c0, x.c1)), q::add(a, b))};
}
template <uint32_t Steps> __global__ void fri_fold_kernel(StwoRv64FriFold job) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= (job.count >> Steps)) return;
    constexpr unsigned width = Steps == 1 ? 2 : 4;
    OM31 values[1u << (Steps - 1)];
    OM31 alpha = from_words(job.alpha);
#pragma unroll
    for (unsigned block = 0; block < (1u << Steps); block += width) {
        OM31 group[width];
        load_rows(job.input.words + (row << Steps) + block, job.input.stride, group);
        const auto *tw = job.twiddles + job.offsets[0];
#pragma unroll
        for (unsigned i = 0; i < width; i += 2) {
            const uint32_t index = (row << (Steps - 1)) + (block + i) / 2;
            const uint32_t x = job.first_is_circle ? stwo::cuda::circle_twiddle(tw, index) : tw[index];
            values[(block + i) / 2] = fri_pair(group[i], group[i + 1], x, alpha);
        }
    }
#pragma unroll
    for (unsigned level = 1; level < Steps; ++level) {
        alpha = fri_square(alpha);
#pragma unroll
        for (unsigned i = 0; i < (1u << (Steps - 1 - level)); ++i) {
            const uint32_t index = (row << (Steps - 1 - level)) + i;
            values[i] = fri_pair(values[2 * i], values[2 * i + 1], job.twiddles[job.offsets[level] + index], alpha);
        }
    }
    if (Steps == 1 && job.accumulate_circle)
        values[0] = add(values[0], mul(fri_square(alpha), load(job.output.words, job.output.stride, row)));
    store(job.output.words, job.output.stride, row, values[0]);
}
template <bool Prefixed, uint32_t LeafLog>
__global__ void fri_leaf_kernel(StwoRv64Plane input, uint32_t count, uint32_t *output) {
    using namespace stwo::cuda::blake2s;
    const uint32_t leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= (count >> LeafLog)) return;
    alignas(16) uint32_t hash[8];
    initialize_leaf_for<Prefixed>(hash);
    constexpr unsigned rows = 1u << LeafLog, width = rows > 4 ? 4 : rows;
#pragma unroll
    for (unsigned first = 0; first < rows; first += width) {
        OM31 group[width];
        load_rows(input.words + leaf * rows + first, input.stride, group);
#pragma unroll
        for (unsigned r = 0; r < width; r += 2) {
            uint32_t message[16]{};
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
                message[c] = coordinate(group[r], c);
                if constexpr (width > 1) message[c + 8] = coordinate(group[r + 1], c);
            }
            const unsigned end = first + r + (width == 1 ? 1 : 2);
            compress(hash, message, (Prefixed ? kDomainPrefixBytes : 0) + 32ull * end,
                     end == rows ? 0xffffffffu : 0);
        }
    }
    // The output alignment is checked at admission.
    memcpy(__builtin_assume_aligned(output + 8 * leaf, 32), hash, sizeof(hash));
}
template <bool Prefixed>
int launch_leaves(Custody &c, StwoRv64Plane input, uint32_t count, uint32_t log, uint32_t *out) {
    const uint32_t grid = ((count >> log) + threads - 1) / threads;
    switch (log) {
#define STWO_FRI_LEAF_CASE(L)                                                                      \
    case L:                                                                                        \
        fri_leaf_kernel<Prefixed, L><<<grid, threads, 0, c.stream>>>(input, count, out);           \
        break
        STWO_FRI_LEAF_CASE(0);
        STWO_FRI_LEAF_CASE(1);
        STWO_FRI_LEAF_CASE(2);
        STWO_FRI_LEAF_CASE(3);
        STWO_FRI_LEAF_CASE(4);
#undef STWO_FRI_LEAF_CASE
    }
    return int(cudaPeekAtLastError());
}
} // namespace stwo::cuda::rv64
using namespace stwo::cuda::rv64;
extern "C" int stwo_rv64_fri_fold_on(void *context, uint32_t lane, const StwoRv64FriFold *p) {
    if (!p)
        return int(cudaErrorInvalidValue);
    const auto j = *p;
    if (!power2(j.count) || j.count > max_count || j.steps < 1 || j.steps > 4 ||
        j.count < (1u << j.steps) || j.first_is_circle > 1 || j.accumulate_circle > 1 ||
        (j.accumulate_circle && (!j.first_is_circle || j.steps != 1)))
        return int(cudaErrorInvalidValue);
    for (uint32_t s = 0; s < j.steps; ++s) {
        const uint64_t n = j.count >> (s + 1);
        const uint64_t need = j.first_is_circle && s == 0 ? 2 * ((n + 3) / 4) : n;
        if (j.offsets[s] > j.twiddle_words || need > j.twiddle_words - j.offsets[s])
            return int(cudaErrorInvalidValue);
    }
    Custody c(context, lane);
    if (!c.plane(j.input, j.count, 8, false) || !c.plane(j.output, j.count >> j.steps, 8, true) ||
        !c.range(j.twiddles, j.twiddle_words, false) || !c.range(j.alpha, 8, false))
        return c.status;
    const uint32_t grid = ((j.count >> j.steps) + threads - 1) / threads;
    switch (j.steps) {
#define STWO_FRI_FOLD_CASE(N)                                                                      \
    case N:                                                                                        \
        fri_fold_kernel<N><<<grid, threads, 0, c.stream>>>(j);                                     \
        break
        STWO_FRI_FOLD_CASE(1);
        STWO_FRI_FOLD_CASE(2);
        STWO_FRI_FOLD_CASE(3);
        STWO_FRI_FOLD_CASE(4);
#undef STWO_FRI_FOLD_CASE
    }
    return int(cudaPeekAtLastError());
}
extern "C" int stwo_rv64_fri_leaves_on(void *context, uint32_t lane, StwoRv64Plane input,
                                       uint32_t count, uint32_t leaf_log, uint32_t prefixed,
                                       uint32_t *output, uint64_t hashes) {
    if (!power2(count) || count > max_count || leaf_log > 4 || count < (1u << leaf_log) ||
        prefixed > 1 || hashes < (count >> leaf_log) || reinterpret_cast<uintptr_t>(output) % 32)
        return int(cudaErrorInvalidValue);
    Custody c(context, lane);
    if (!c.plane(input, count, 8, false) || !c.range(output, uint64_t(count >> leaf_log) * 8, true))
        return c.status;
    return prefixed ? launch_leaves<true>(c, input, count, leaf_log, output)
                    : launch_leaves<false>(c, input, count, leaf_log, output);
}
