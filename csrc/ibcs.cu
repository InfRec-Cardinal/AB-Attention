// Intra-Block Clustering Selector (IBCS): paper Section 3.1.
// Stages: cluster_queries -> pool_keys -> ibcs_lse -> ibcs_scores.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/block/block_reduce.cuh>
#include <torch/extension.h>

#include "ops.h"
#include "flashinfer/permuted_smem.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

using Bf16 = __nv_bfloat16;
using SwizzledSmem = flashinfer::smem_t<flashinfer::SwizzleMode::k128B>;
using MmaMode = flashinfer::mma::MMAMode;

constexpr int kHeadDim = 128;
constexpr int kQueryBlockSize = 128;
constexpr int kQueryCentroids = 8;
constexpr int kSamplingBlockSize = 4;
constexpr int kKeyRepresentatives = 2;
constexpr float kLogRepSize = 1.0f;  // log2(2) tokens per pooled key representative
constexpr int kKeyBlocksPerTile = 8;
constexpr int kMmaTile = 16;
constexpr int kMmaTilesHeadDim = kHeadDim / kMmaTile;
constexpr int kFragmentElements = 8;
constexpr int kBf16PerVector = sizeof(uint4) / sizeof(Bf16);
constexpr int kVectorsPerRow = kHeadDim / kBf16PerVector;
constexpr size_t kStageBytes = kMmaTile * kHeadDim * sizeof(Bf16);
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kScoreThreads = kQueryCentroids * 32;
constexpr int kQBlocksPerGroup = 2;
constexpr size_t kSharedBytes = (2 + kWarps) * kStageBytes;

static_assert(kQueryCentroids * kQBlocksPerGroup == kMmaTile);
static_assert(kKeyRepresentatives * kKeyBlocksPerTile == kMmaTile);

using ArgMaxValue = cub::KeyValuePair<int, float>;
using QueryBlockReduce = cub::BlockReduce<ArgMaxValue, kThreads>;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffU, v, mask);
    return v;
}

__device__ __forceinline__ void mma_qk_tile(
    SwizzledSmem k_smem, uint32_t (&q_frag)[kMmaTilesHeadDim][4],
    float (&score_frag)[kFragmentElements], int lane) {
#pragma unroll
    for (int mma_k = 0; mma_k < kMmaTilesHeadDim; ++mma_k) {
        uint32_t k_frag[4];
        const int row = 8 * (lane / 16) + lane % 8;
        const int vector_col = mma_k * 2 + (lane % 16) / 8;
        k_smem.ldmatrix_m8n8x4(
            SwizzledSmem::get_permuted_offset<kVectorsPerRow>(row, vector_col), k_frag);
        if (mma_k == 0) {
            flashinfer::mma::mma_sync_m16n16k16_row_col_f16f16f32<Bf16, MmaMode::kInit>(
                score_frag, q_frag[mma_k], k_frag);
        } else {
            flashinfer::mma::mma_sync_m16n16k16_row_col_f16f16f32<Bf16>(
                score_frag, q_frag[mma_k], k_frag);
        }
    }
}

__device__ __forceinline__ int block_argmax(
    float value, int index, QueryBlockReduce::TempStorage& storage) {
    return QueryBlockReduce(storage).Reduce(ArgMaxValue{index, value}, cub::ArgMax{}).key;
}

__global__ __launch_bounds__(kHeadDim)
void cluster_queries_kernel(
    const Bf16* __restrict__ q, Bf16* __restrict__ packed_q, half* __restrict__ populations,
    int64_t seq_len, int64_t q_blocks) {
    __shared__ Bf16 queries[kQueryBlockSize * kHeadDim];
    __shared__ float mean[kHeadDim];
    __shared__ float min_distance[kQueryBlockSize];
    __shared__ int assignments[kQueryBlockSize];
    __shared__ int center;
    __shared__ int counts[kQueryCentroids];
    __shared__ QueryBlockReduce::TempStorage argmax_storage;

    const int dim = threadIdx.x;
    const int warp = dim / 32;
    const int lane = dim & 31;
    const int64_t q_block = blockIdx.x;
    const int64_t bh = blockIdx.y;
    const int64_t token_base = q_block * kQueryBlockSize;
    const int valid_queries = static_cast<int>(
        min(static_cast<int64_t>(kQueryBlockSize), seq_len - token_base));

    float sum = 0.0f;
#pragma unroll
    for (int query = 0; query < kQueryBlockSize; ++query) {
        Bf16 value = __float2bfloat16_rn(0.0f);
        if (query < valid_queries) {
            value = q[(bh * seq_len + token_base + query) * kHeadDim + dim];
            sum += __bfloat162float(value);
        }
        queries[query * kHeadDim + dim] = value;
    }
    mean[dim] = sum / static_cast<float>(valid_queries);
    __syncthreads();

    for (int query = warp; query < valid_queries; query += kWarps) {
        float dist = 0.0f;
        for (int d = lane; d < kHeadDim; d += 32) {
            const float delta = __bfloat162float(queries[query * kHeadDim + d]) - mean[d];
            dist += delta * delta;
        }
        dist = warp_sum(dist);
        if (lane == 0) min_distance[query] = dist;
    }
    __syncthreads();

    const int first_center = block_argmax(
        dim < valid_queries ? min_distance[dim] : -INFINITY, dim, argmax_storage);
    if (dim == 0) center = first_center;
    __syncthreads();
    if (dim < valid_queries) {
        min_distance[dim] = INFINITY;
        assignments[dim] = 0;
    }
    __syncthreads();

#pragma unroll
    for (int slot = 0; slot < kQueryCentroids; ++slot) {
        for (int query = warp; query < valid_queries; query += kWarps) {
            float dist = 0.0f;
            for (int d = lane; d < kHeadDim; d += 32) {
                const float delta = __bfloat162float(queries[query * kHeadDim + d]) -
                                    __bfloat162float(queries[center * kHeadDim + d]);
                dist += delta * delta;
            }
            dist = warp_sum(dist);
            if (lane == 0 && dist < min_distance[query]) {
                min_distance[query] = dist;
                assignments[query] = slot;
            }
        }
        __syncthreads();
        if (slot + 1 < kQueryCentroids) {
            const int next = block_argmax(
                dim < valid_queries ? min_distance[dim] : -INFINITY, dim, argmax_storage);
            if (dim == 0) center = next;
            __syncthreads();
        }
    }

    if (dim < kQueryCentroids) counts[dim] = 0;
    __syncthreads();
    if (dim < valid_queries) atomicAdd(&counts[assignments[dim]], 1);
    __syncthreads();
    if (dim < kQueryCentroids) {
        populations[(bh * q_blocks + q_block) * kQueryCentroids + dim] =
            __float2half_rn(static_cast<float>(counts[dim]));
    }
    __syncthreads();

    float centroid_sum[kQueryCentroids] = {};
    // Select over all 8 clusters to avoid local-memory spills from dynamic indexing.
    for (int query = 0; query < valid_queries; ++query) {
        const float value = __bfloat162float(queries[query * kHeadDim + dim]);
        const int cluster = assignments[query];
#pragma unroll
        for (int slot = 0; slot < kQueryCentroids; ++slot) {
            centroid_sum[slot] += (slot == cluster) ? value : 0.0f;
        }
    }
    const int64_t output_base = (bh * q_blocks + q_block) * kQueryCentroids * kHeadDim;
#pragma unroll
    for (int c = 0; c < kQueryCentroids; ++c) {
        packed_q[output_base + c * kHeadDim + dim] = counts[c] > 0
            ? __float2bfloat16_rn(centroid_sum[c] / static_cast<float>(counts[c]))
            : __float2bfloat16_rn(0.0f);
    }
}

__global__ __launch_bounds__(kHeadDim)
void pool_keys_kernel(const Bf16* __restrict__ k, Bf16* __restrict__ packed_k, int64_t fine_blocks) {
    const int dim = threadIdx.x;
    const int64_t idx = blockIdx.y * fine_blocks + blockIdx.x;
    const int64_t src = idx * kSamplingBlockSize * kHeadDim;
    const int64_t dst = idx * kKeyRepresentatives * kHeadDim;
#pragma unroll
    for (int rep = 0; rep < kKeyRepresentatives; ++rep) {
        const int first = rep * 2;
        const float mean = 0.5f * (__bfloat162float(k[src + first * kHeadDim + dim]) +
                                   __bfloat162float(k[src + (first + 1) * kHeadDim + dim]));
        packed_k[dst + rep * kHeadDim + dim] = __float2bfloat16_rn(mean);
    }
}

__device__ __forceinline__ void load_q_centroid_pair(
    const Bf16* __restrict__ packed_q, SwizzledSmem q_smem,
    int lane, int64_t bh, int64_t q_block_base, int64_t q_blocks, float qk_scale_log2) {
    constexpr int kTileVectors = kMmaTile * kVectorsPerRow;
    for (int v = lane; v < kTileVectors; v += 32) {
        const int row = v / kVectorsPerRow;
        const int col = v - row * kVectorsPerRow;
        const int64_t q_block = q_block_base + row / kQueryCentroids;
        const int centroid = row % kQueryCentroids;
        uint4 packed = make_uint4(0, 0, 0, 0);
        Bf16* values = reinterpret_cast<Bf16*>(&packed);
        if (q_block < q_blocks) {
            const int64_t base = ((bh * q_blocks + q_block) * kQueryCentroids + centroid) *
                                 kHeadDim + col * kBf16PerVector;
#pragma unroll
            for (int e = 0; e < kBf16PerVector; ++e) {
                values[e] = __float2bfloat16_rn(__bfloat162float(packed_q[base + e]) * qk_scale_log2);
            }
        }
        q_smem.base[SwizzledSmem::get_permuted_offset<kVectorsPerRow>(row, col)] = packed;
    }
}

__device__ __forceinline__ void stage_pooled_keys_async(
    const Bf16* __restrict__ packed_k, SwizzledSmem k_smem,
    int thread, int64_t bh, int fine_block_base, int fine_blocks) {
    constexpr int kTileVectors = kMmaTile * kVectorsPerRow;
    for (int v = thread; v < kTileVectors; v += kThreads) {
        const int row = v / kVectorsPerRow;
        const int col = v - row * kVectorsPerRow;
        const int fine_block = min(fine_block_base + row / kKeyRepresentatives, fine_blocks - 1);
        const int rep = row % kKeyRepresentatives;
        const int64_t base = ((bh * fine_blocks + fine_block) * kKeyRepresentatives + rep) *
                             kHeadDim + col * kBf16PerVector;
        k_smem.load_128b_async(
            SwizzledSmem::get_permuted_offset<kVectorsPerRow>(row, col), packed_k + base);
    }
}

__device__ __forceinline__ float pair_lse(float left, float right) {
    const float hi = fmaxf(left, right);
    return hi + log2f(fmaxf(exp2f(left - hi) + exp2f(right - hi), 1.0e-20f));
}

__device__ __forceinline__ void combine_lse(
    float& hi, float& den, float other_hi, float other_den = 1.0f) {
    const float next = fmaxf(hi, other_hi);
    den = den * exp2f(hi - next) + other_den * exp2f(other_hi - next);
    hi = next;
}

__global__ __launch_bounds__(kThreads)
void ibcs_lse_kernel(
    const Bf16* __restrict__ packed_q, const Bf16* __restrict__ packed_k,
    half* __restrict__ output, float* __restrict__ row_max, float* __restrict__ row_den,
    int64_t q_blocks, int fine_blocks, float qk_scale_log2) {
    extern __shared__ __align__(32) unsigned char smem_raw[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int64_t bh = blockIdx.y;
    const int64_t q_block_base = (static_cast<int64_t>(blockIdx.x) * kWarps + warp) * kQBlocksPerGroup;
    SwizzledSmem q_stage(smem_raw + (2 + warp) * kStageBytes);
    SwizzledSmem k_stage0(smem_raw);
    SwizzledSmem k_stage1(smem_raw + kStageBytes);

    load_q_centroid_pair(packed_q, q_stage, lane, bh, q_block_base, q_blocks, qk_scale_log2);
    __syncwarp();
    uint32_t q_frag[kMmaTilesHeadDim][4];
#pragma unroll
    for (int mma_k = 0; mma_k < kMmaTilesHeadDim; ++mma_k) {
        q_stage.ldmatrix_m8n8x4(
            SwizzledSmem::get_permuted_offset<kVectorsPerRow>(lane % 16, mma_k * 2 + lane / 16),
            q_frag[mma_k]);
    }
    __syncwarp();

    stage_pooled_keys_async(packed_k, k_stage0, threadIdx.x, bh, 0, fine_blocks);
    flashinfer::cp_async::commit_group();
    const int tile_count = (fine_blocks + kKeyBlocksPerTile - 1) / kKeyBlocksPerTile;
    // Empty lanes use finite -FLT_MAX so cross-lane merges never form -inf - -inf.
    float maximum[kQBlocksPerGroup] = {-FLT_MAX, -FLT_MAX};
    float denominator[kQBlocksPerGroup] = {0.0f, 0.0f};

    for (int tile = 0; tile < tile_count; ++tile) {
        const bool use0 = (tile & 1) == 0;
        SwizzledSmem cur = use0 ? k_stage0 : k_stage1;
        SwizzledSmem nxt = use0 ? k_stage1 : k_stage0;
        flashinfer::cp_async::wait_group<0>();
        __syncthreads();
        if (tile + 1 < tile_count) {
            stage_pooled_keys_async(
                packed_k, nxt, threadIdx.x, bh, (tile + 1) * kKeyBlocksPerTile, fine_blocks);
            flashinfer::cp_async::commit_group();
        }

        alignas(16) float score_frag[kFragmentElements];
        mma_qk_tile(cur, q_frag, score_frag, lane);

#pragma unroll
        for (int query = 0; query < kQBlocksPerGroup; ++query) {
            const int64_t q_block = q_block_base + query;
            if (q_block >= q_blocks) continue;
            const int64_t row_base =
                ((bh * q_blocks + q_block) * kQueryCentroids + lane / 4) * fine_blocks;
#pragma unroll
            for (int key = 0; key < 2; ++key) {
                const int f = 4 * key + 2 * query;
                const int block = tile * kKeyBlocksPerTile + (lane & 3) + 4 * key;
                if (block < fine_blocks) {
                    // Round to FP16 before accumulating to match stored LSEs.
                    const half stored = __float2half_rn(pair_lse(
                        score_frag[f] + kLogRepSize, score_frag[f + 1] + kLogRepSize));
                    output[row_base + block] = stored;
                    combine_lse(maximum[query], denominator[query], __half2float(stored));
                }
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int mask = 1; mask <= 2; mask <<= 1) {
#pragma unroll
        for (int query = 0; query < kQBlocksPerGroup; ++query) {
            combine_lse(maximum[query], denominator[query],
                        __shfl_xor_sync(0xffffffffU, maximum[query], mask),
                        __shfl_xor_sync(0xffffffffU, denominator[query], mask));
        }
    }
    if ((lane & 3) == 0) {
        const int centroid = lane / 4;
#pragma unroll
        for (int query = 0; query < kQBlocksPerGroup; ++query) {
            if (q_block_base + query >= q_blocks) continue;
            const int64_t slot = (bh * q_blocks + q_block_base + query) * kQueryCentroids + centroid;
            row_max[slot] = maximum[query];
            row_den[slot] = denominator[query];
        }
    }
}

__global__ __launch_bounds__(kScoreThreads)
void ibcs_scores_kernel(
    const half* __restrict__ lse, const half* __restrict__ populations,
    const float* __restrict__ lse_max, const float* __restrict__ lse_den,
    float* __restrict__ scores, int fine_blocks) {
    __shared__ float row_max[kQueryCentroids], row_den[kQueryCentroids], row_weight[kQueryCentroids];
    const int64_t row = blockIdx.x;
    if (threadIdx.x < kQueryCentroids) {
        const int c = threadIdx.x;
        row_max[c] = lse_max[row * kQueryCentroids + c];
        row_den[c] = lse_den[row * kQueryCentroids + c];
        row_weight[c] = __half2float(populations[row * kQueryCentroids + c]);
    }
    __syncthreads();

    float total_weight = 0.0f;
#pragma unroll
    for (int c = 0; c < kQueryCentroids; ++c) total_weight += row_weight[c];
    for (int blk = threadIdx.x; blk < fine_blocks; blk += kScoreThreads) {
        float score = 0.0f;
#pragma unroll
        for (int c = 0; c < kQueryCentroids; ++c) {
            const float value = __half2float(lse[(row * kQueryCentroids + c) * fine_blocks + blk]);
            score += row_weight[c] * exp2f(value - row_max[c]) / row_den[c];
        }
        scores[row * fine_blocks + blk] = score / total_weight;
    }
}

template <typename T>
T* tensor_ptr(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

}  // namespace

torch::Tensor ibcs_cuda(torch::Tensor q, torch::Tensor k) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda(), "q and k must be CUDA tensors");
    TORCH_CHECK(q.device() == k.device(), "q and k must use the same CUDA device");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous(), "q and k must be contiguous");
    TORCH_CHECK(q.sizes() == k.sizes() && q.dim() == 4,
                "q and k must have matching [batch, heads, tokens, 128] shapes");
    TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16 &&
                k.scalar_type() == at::ScalarType::BFloat16, "IBCS requires bfloat16 q/k");
    TORCH_CHECK(q.size(3) == kHeadDim, "IBCS requires head_dim=128");
    TORCH_CHECK(q.size(2) % kSamplingBlockSize == 0, "sequence length must be divisible by 4");

    const int64_t batch = q.size(0), heads = q.size(1), bh = batch * heads, seq_len = q.size(2);
    const int64_t q_blocks = (seq_len + kQueryBlockSize - 1) / kQueryBlockSize;
    const int64_t fine_blocks = seq_len / kSamplingBlockSize;
    TORCH_CHECK(fine_blocks > 0 && fine_blocks <= 32768, "KV4 block count must be in [1, 32768]");
    const int64_t rows = bh * q_blocks;
    const int64_t q_groups = (q_blocks + kQBlocksPerGroup - 1) / kQBlocksPerGroup;

    c10::cuda::CUDAGuard guard(q.device());
    auto f16 = q.options().dtype(torch::kFloat16), f32 = q.options().dtype(torch::kFloat32);
    auto packed_q = torch::empty({batch, heads, q_blocks, kQueryCentroids, kHeadDim}, q.options());
    auto q_pops = torch::empty({batch, heads, q_blocks, kQueryCentroids}, f16);
    auto packed_k = torch::empty({batch, heads, fine_blocks, kKeyRepresentatives, kHeadDim}, k.options());
    auto lse = torch::empty({rows, kQueryCentroids, fine_blocks}, f16);
    auto lse_max = torch::empty({rows, kQueryCentroids}, f32);
    auto lse_den = torch::empty_like(lse_max);
    auto scores = torch::empty({rows, fine_blocks}, f32);
    auto stream = at::cuda::getCurrentCUDAStream();

    cluster_queries_kernel<<<dim3(q_blocks, bh), kHeadDim, 0, stream>>>(
        tensor_ptr<const Bf16>(q), tensor_ptr<Bf16>(packed_q),
        tensor_ptr<half>(q_pops), seq_len, q_blocks);
    pool_keys_kernel<<<dim3(fine_blocks, bh), kHeadDim, 0, stream>>>(
        tensor_ptr<const Bf16>(k), tensor_ptr<Bf16>(packed_k), fine_blocks);
    const float qk_scale_log2 = static_cast<float>(
        std::pow(static_cast<double>(kHeadDim), -0.5) * 1.4426950408889634);
    ibcs_lse_kernel<<<dim3((q_groups + kWarps - 1) / kWarps, bh), kThreads, kSharedBytes, stream>>>(
        tensor_ptr<const Bf16>(packed_q), tensor_ptr<const Bf16>(packed_k),
        tensor_ptr<half>(lse), lse_max.data_ptr<float>(), lse_den.data_ptr<float>(),
        q_blocks, static_cast<int>(fine_blocks), qk_scale_log2);
    ibcs_scores_kernel<<<static_cast<unsigned int>(rows), kScoreThreads, 0, stream>>>(
        tensor_ptr<const half>(lse), tensor_ptr<const half>(q_pops),
        lse_max.data_ptr<float>(), lse_den.data_ptr<float>(),
        scores.data_ptr<float>(), static_cast<int>(fine_blocks));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return scores;
}
