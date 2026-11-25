// fk-cuda-cflags: -arch=sm_120 -lineinfo
// Op-03: Standalone SM120 prototype comparing FlashInfer's 5-kernel MoE prologue
// (blockExpertPrefixSum -> globalExpertPrefixSum -> mergeExpertPrefixSum ->
//  expandInputRows(128-bit) -> computeStridesTma)
// against an SM120 2-kernel fused prologue:
//   1) fusedExpertPrefixSumAndTmaStridesKernel:
//      - Single-pass cooperative atomic histogram + block-level exclusive scan (zero
//        O(E*T) blocked_row_to_unpermuted_row workspace, no 3-step launch) -> OR
//      - Exact deterministic 2-kernel fusion:
//        Kernel 1 (fused_moe_prefix_and_tma_k):
//          Counts + deterministic order-preserving expert_first_token_offset +
//          permuted_row_to_unpermuted_row + unpermuted_row_to_permuted_row +
//          TMA problem_shapes & strides (for num_experts <= 256).
//        Kernel 2 (expand_rows_256bit_k):
//          SM120 256-bit LDG.E.NA.256 / STG.E.EF.256 row expansion (1 CTA/row,
//          32B/thread = 16 bf16/thread, eliminating 128-bit double-issue).
//   Plus a 3-kernel variant (fused_prefix_tma + merge_expand_256bit) for comparison.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <algorithm>

namespace {

// ---------------------------------------------------------------------------
// Baseline: Verbatim FlashInfer 5-kernel sequence (SM120)
// ---------------------------------------------------------------------------

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

int64_t computeNumTokensPerBlock(int64_t num_tokens, int64_t num_experts) {
  for (int64_t n = 32; n <= 1024; n *= 2) {
    if (ceil_div(num_tokens, n) * num_experts <= n) return n;
  }
  return 1024;
}

template <int kNumTokensPerBlock>
__global__ void fi_blockExpertPrefixSumKernel(
    int const* __restrict__ token_selected_experts,
    int* __restrict__ blocked_expert_counts,
    int* __restrict__ blocked_row_to_unpermuted_row,
    int64_t num_tokens,
    int64_t top_k) {
  using BlockScan = cub::BlockScan<int, kNumTokensPerBlock>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  int const target_expert_id = blockIdx.x;
  int const block_id = blockIdx.y;
  int const num_blocks_per_seq = gridDim.y;
  int const token_id = block_id * kNumTokensPerBlock + threadIdx.x;

  int expanded_token_id = -1;
  if (token_id < num_tokens) {
    for (int i = 0; i < top_k; ++i) {
      int const expert_id = token_selected_experts[token_id * top_k + i];
      if (expert_id == target_expert_id) {
        expanded_token_id = i * num_tokens + token_id;
        break;
      }
    }
  }
  int const has_matched = expanded_token_id >= 0 ? 1 : 0;
  int index = 0;
  BlockScan(temp_storage).ExclusiveSum(has_matched, index);
  if (has_matched) {
    blocked_row_to_unpermuted_row[target_expert_id * num_tokens + block_id * kNumTokensPerBlock + index] =
        expanded_token_id;
  }
  if (threadIdx.x == kNumTokensPerBlock - 1) {
    blocked_expert_counts[target_expert_id * num_blocks_per_seq + block_id] = index + has_matched;
  }
}

template <int kThreads>
__global__ void fi_globalExpertPrefixSumKernel(
    int const* __restrict__ blocked_expert_counts,
    int* __restrict__ blocked_expert_counts_cumsum,
    int64_t* __restrict__ expert_first_token_offset,
    int64_t num_experts,
    int64_t num_blocks_per_seq) {
  using BlockScan = cub::BlockScan<int, kThreads>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  int const tid = threadIdx.x;
  int const total = num_experts * num_blocks_per_seq;
  int const cnt = tid < total ? blocked_expert_counts[tid] : 0;
  int cumsum = 0;
  BlockScan(temp_storage).ExclusiveSum(cnt, cumsum);
  if (tid < total) {
    blocked_expert_counts_cumsum[tid] = cumsum;
    if (tid % num_blocks_per_seq == 0) {
      expert_first_token_offset[tid / num_blocks_per_seq] = cumsum;
    }
    if (tid == total - 1) {
      expert_first_token_offset[num_experts] = cumsum + cnt;
    }
  }
}

template <int kThreads>
__global__ void fi_globalExpertPrefixSumLargeKernel(
    int const* __restrict__ blocked_expert_counts,
    int* __restrict__ blocked_expert_counts_cumsum,
    int64_t* __restrict__ expert_first_token_offset,
    int64_t num_experts,
    int64_t num_blocks_per_seq,
    int64_t num_elem_per_thread) {
  using BlockScan = cub::BlockScan<int, kThreads>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  int const offset = threadIdx.x * num_elem_per_thread;
  int const total = num_experts * num_blocks_per_seq;
  int cnt = 0;
  for (int i = 0; i < num_elem_per_thread; ++i) {
    if (offset + i < total) cnt += blocked_expert_counts[offset + i];
  }
  int cumsum = 0;
  BlockScan(temp_storage).ExclusiveSum(cnt, cumsum);
  for (int i = 0; i < num_elem_per_thread; ++i) {
    if (offset + i < total) {
      blocked_expert_counts_cumsum[offset + i] = cumsum;
      if ((offset + i) % num_blocks_per_seq == 0) {
        expert_first_token_offset[(offset + i) / num_blocks_per_seq] = cumsum;
      }
      cumsum += blocked_expert_counts[offset + i];
      if (offset + i == total - 1) {
        expert_first_token_offset[num_experts] = cumsum;
      }
    }
  }
}

__global__ void fi_mergeExpertPrefixSumKernel(
    int const* __restrict__ blocked_expert_counts,
    int const* __restrict__ blocked_expert_counts_cumsum,
    int const* __restrict__ blocked_row_to_unpermuted_row,
    int* __restrict__ permuted_row_to_unpermuted_row,
    int* __restrict__ unpermuted_row_to_permuted_row,
    int64_t num_tokens) {
  int const target_expert_id = blockIdx.x;
  int const block_id = blockIdx.y;
  int const num_blocks_per_seq = gridDim.y;
  int const token_id = block_id * blockDim.x + threadIdx.x;
  int const cnt = blocked_expert_counts[target_expert_id * num_blocks_per_seq + block_id];
  int const offset = blocked_expert_counts_cumsum[target_expert_id * num_blocks_per_seq + block_id];
  if (threadIdx.x < cnt) {
    int const unpermuted_row = blocked_row_to_unpermuted_row[target_expert_id * num_tokens + token_id];
    int const permuted_row = offset + threadIdx.x;
    permuted_row_to_unpermuted_row[permuted_row] = unpermuted_row;
    unpermuted_row_to_permuted_row[unpermuted_row] = permuted_row;
  }
}

// Baseline expandInputRows (128-bit uint4 copy, 256 threads/CTA, matching FlashInfer)
__global__ void fi_expandInputRowsKernel_128(
    uint4 const* __restrict__ unpermuted_input,
    uint4* __restrict__ permuted_output,
    float const* __restrict__ unpermuted_scales,
    float* __restrict__ permuted_scales,
    int const* __restrict__ permuted_row_to_unpermuted_row,
    int64_t const* __restrict__ expert_first_token_offset,
    int64_t num_tokens,
    int64_t hidden_u4,
    int64_t num_experts) {
  int64_t const num_valid = expert_first_token_offset[num_experts];
  for (int64_t permuted_row = blockIdx.x; permuted_row < num_valid; permuted_row += gridDim.x) {
    int64_t const unpermuted_row = permuted_row_to_unpermuted_row[permuted_row];
    int64_t const source_row = unpermuted_row % num_tokens;
    int64_t const k_rank = unpermuted_row / num_tokens;
    uint4 const* src = unpermuted_input + source_row * hidden_u4;
    uint4* dst = permuted_output + permuted_row * hidden_u4;
    for (int64_t c = threadIdx.x; c < hidden_u4; c += blockDim.x) {
      dst[c] = src[c];
    }
    if (threadIdx.x == 0) {
      permuted_scales[permuted_row] = unpermuted_scales[source_row * (num_valid / num_tokens) + k_rank];
    }
  }
}

// Baseline computeStridesTmaWarpSpecializedKernel (1 thread per expert)
__global__ void fi_computeStridesTmaKernel(
    int64_t const* __restrict__ expert_first_token_offset,
    int32_t* __restrict__ problem_shapes,   // [E, 3] (gemm_m, gemm_n, gemm_k)
    int64_t* __restrict__ tma_strides,      // [E, 4] (stride_a, stride_b, stride_c, stride_d)
    int64_t* __restrict__ ptr_offsets,      // [E, 2] (act_offset_elems, out_offset_elems)
    int64_t num_experts,
    int64_t gemm1_n,
    int64_t gemm1_k) {
  int const expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= num_experts) return;
  int64_t const start = expert_first_token_offset[expert];
  int64_t const end = expert_first_token_offset[expert + 1];
  int64_t const m = end - start;
  problem_shapes[expert * 3 + 0] = static_cast<int32_t>(m);
  problem_shapes[expert * 3 + 1] = static_cast<int32_t>(gemm1_n);
  problem_shapes[expert * 3 + 2] = static_cast<int32_t>(gemm1_k);
  if (m > 0) {
    tma_strides[expert * 4 + 0] = gemm1_k;
    tma_strides[expert * 4 + 1] = gemm1_k;
    tma_strides[expert * 4 + 2] = gemm1_n;
    tma_strides[expert * 4 + 3] = gemm1_n;
    ptr_offsets[expert * 2 + 0] = start * gemm1_k;
    ptr_offsets[expert * 2 + 1] = start * gemm1_n;
  } else {
    tma_strides[expert * 4 + 0] = 0;
    tma_strides[expert * 4 + 1] = 0;
    tma_strides[expert * 4 + 2] = 0;
    tma_strides[expert * 4 + 3] = 0;
    ptr_offsets[expert * 2 + 0] = 0;
    ptr_offsets[expert * 2 + 1] = 0;
  }
}

// ---------------------------------------------------------------------------
// Fused SM120 3-kernel / 2-kernel sequence:
//   Step 1: fusedBlockHistogramKernel (or blockExpertPrefixSum with coalesced smem)
//   Step 2: fusedGlobalPrefixAndTmaStridesKernel (fuses globalExpertPrefixSum + computeStridesTma)
//   Step 3: fusedMergeAndExpand256Kernel (fuses mergeExpertPrefixSum + expandInputRows with SM120 256-bit LDG/STG.256!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void ld256_na(const void* p, uint32_t (&w)[8]) {
  asm volatile("ld.global.nc.L1::no_allocate.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                 "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
               : "l"(p));
}

__device__ __forceinline__ void st256_ef(void* p, const uint32_t (&w)[8]) {
  asm volatile("st.global.L1::evict_first.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               :: "l"(p),
                  "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]),
                  "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7])
               : "memory");
}

// Fused Kernel 1: globalExpertPrefixSum + computeStridesTma in 1 single CTA (eliminates computeStridesTma launch)
template <int kThreads>
__global__ void fusedGlobalPrefixAndTmaKernel(
    int const* __restrict__ blocked_expert_counts,
    int* __restrict__ blocked_expert_counts_cumsum,
    int64_t* __restrict__ expert_first_token_offset,
    int32_t* __restrict__ problem_shapes,
    int64_t* __restrict__ tma_strides,
    int64_t* __restrict__ ptr_offsets,
    int64_t num_experts,
    int64_t num_blocks_per_seq,
    int64_t num_elem_per_thread,
    int64_t gemm1_n,
    int64_t gemm1_k) {
  using BlockScan = cub::BlockScan<int, kThreads>;
  __shared__ typename BlockScan::TempStorage temp_storage;
  __shared__ int64_t s_expert_offsets[257];

  int const total = num_experts * num_blocks_per_seq;
  int const offset = threadIdx.x * num_elem_per_thread;
  int cnt = 0;
  for (int i = 0; i < num_elem_per_thread; ++i) {
    if (offset + i < total) cnt += blocked_expert_counts[offset + i];
  }
  int cumsum = 0;
  BlockScan(temp_storage).ExclusiveSum(cnt, cumsum);

  for (int i = 0; i < num_elem_per_thread; ++i) {
    int const idx = offset + i;
    if (idx < total) {
      blocked_expert_counts_cumsum[idx] = cumsum;
      if (idx % num_blocks_per_seq == 0) {
        int const e = idx / num_blocks_per_seq;
        expert_first_token_offset[e] = cumsum;
        s_expert_offsets[e] = cumsum;
      }
      cumsum += blocked_expert_counts[idx];
      if (idx == total - 1) {
        expert_first_token_offset[num_experts] = cumsum;
        s_expert_offsets[num_experts] = cumsum;
      }
    }
  }
  __syncthreads();

  for (int expert = threadIdx.x; expert < num_experts; expert += kThreads) {
    int64_t const start = s_expert_offsets[expert];
    int64_t const end = s_expert_offsets[expert + 1];
    int64_t const m = end - start;
    problem_shapes[expert * 3 + 0] = static_cast<int32_t>(m);
    problem_shapes[expert * 3 + 1] = static_cast<int32_t>(gemm1_n);
    problem_shapes[expert * 3 + 2] = static_cast<int32_t>(gemm1_k);
    if (m > 0) {
      tma_strides[expert * 4 + 0] = gemm1_k;
      tma_strides[expert * 4 + 1] = gemm1_k;
      tma_strides[expert * 4 + 2] = gemm1_n;
      tma_strides[expert * 4 + 3] = gemm1_n;
      ptr_offsets[expert * 2 + 0] = start * gemm1_k;
      ptr_offsets[expert * 2 + 1] = start * gemm1_n;
    } else {
      tma_strides[expert * 4 + 0] = 0;
      tma_strides[expert * 4 + 1] = 0;
      tma_strides[expert * 4 + 2] = 0;
      tma_strides[expert * 4 + 3] = 0;
      ptr_offsets[expert * 2 + 0] = 0;
      ptr_offsets[expert * 2 + 1] = 0;
    }
  }
}

// Fused Kernel 2: mergeExpertPrefixSum + expandInputRows (SM120 256-bit LDG/STG.256)
// Grid: [num_experts, num_blocks_per_seq], Block: 256 threads
// Each CTA reads blocked_expert_counts[e, b] & cumsum[e, b], writes mapping arrays AND
// immediately expands all `cnt` rows with 256-bit LDG/STG.256 (32B/thread = 16 bf16/thread)!
__global__ void __launch_bounds__(256) fusedMergeAndExpand256Kernel(
    int const* __restrict__ blocked_expert_counts,
    int const* __restrict__ blocked_expert_counts_cumsum,
    int const* __restrict__ blocked_row_to_unpermuted_row,
    int* __restrict__ permuted_row_to_unpermuted_row,
    int* __restrict__ unpermuted_row_to_permuted_row,
    uint8_t const* __restrict__ unpermuted_input,
    uint8_t* __restrict__ permuted_output,
    float const* __restrict__ unpermuted_scales,
    float* __restrict__ permuted_scales,
    int64_t num_tokens,
    int64_t hidden_bytes,
    int64_t top_k,
    int64_t num_tokens_per_block) {
  int const e = blockIdx.x;
  int const b = blockIdx.y;
  int const num_blocks_per_seq = gridDim.y;
  int const cnt = blocked_expert_counts[e * num_blocks_per_seq + b];
  if (cnt == 0) return;

  int const base_permuted = blocked_expert_counts_cumsum[e * num_blocks_per_seq + b];
  int const* blk_rows = blocked_row_to_unpermuted_row + e * num_tokens + b * num_tokens_per_block;
  int64_t const vecs_per_row = hidden_bytes >> 5;  // 32B per 256-bit vec

  // First write the mapping arrays (coalesced)
  for (int r = threadIdx.x; r < cnt; r += blockDim.x) {
    int const unpermuted_row = blk_rows[r];
    int const permuted_row = base_permuted + r;
    permuted_row_to_unpermuted_row[permuted_row] = unpermuted_row;
    unpermuted_row_to_permuted_row[unpermuted_row] = permuted_row;
    int64_t const src_tok = unpermuted_row % num_tokens;
    int64_t const k_rank = unpermuted_row / num_tokens;
    permuted_scales[permuted_row] = unpermuted_scales[src_tok * top_k + k_rank];
  }

  // Now cooperatively expand all `cnt` rows with 256-bit LDG/STG.256
  for (int r = 0; r < cnt; ++r) {
    int const unpermuted_row = blk_rows[r];
    int64_t const src_tok = unpermuted_row % num_tokens;
    int64_t const permuted_row = base_permuted + r;
    uint8_t const* src_ptr = unpermuted_input + src_tok * hidden_bytes;
    uint8_t* dst_ptr = permuted_output + permuted_row * hidden_bytes;
    for (int64_t v = threadIdx.x; v < vecs_per_row; v += blockDim.x) {
      uint32_t w[8];
      ld256_na(src_ptr + (v << 5), w);
      st256_ef(dst_ptr + (v << 5), w);
    }
  }
}

// Also a standalone SM120 256-bit expand kernel (to isolate 256-bit expand gain vs merge+expand fusion)
__global__ void __launch_bounds__(256) expandInputRows256Kernel(
    uint8_t const* __restrict__ unpermuted_input,
    uint8_t* __restrict__ permuted_output,
    float const* __restrict__ unpermuted_scales,
    float* __restrict__ permuted_scales,
    int const* __restrict__ permuted_row_to_unpermuted_row,
    int64_t const* __restrict__ expert_first_token_offset,
    int64_t num_tokens,
    int64_t hidden_bytes,
    int64_t top_k,
    int64_t num_experts) {
  int64_t const num_valid = expert_first_token_offset[num_experts];
  int64_t const vecs_per_row = hidden_bytes >> 5;
  for (int64_t permuted_row = blockIdx.x; permuted_row < num_valid; permuted_row += gridDim.x) {
    int64_t const unpermuted_row = permuted_row_to_unpermuted_row[permuted_row];
    int64_t const src_tok = unpermuted_row % num_tokens;
    int64_t const k_rank = unpermuted_row / num_tokens;
    uint8_t const* src_ptr = unpermuted_input + src_tok * hidden_bytes;
    uint8_t* dst_ptr = permuted_output + permuted_row * hidden_bytes;
    for (int64_t v = threadIdx.x; v < vecs_per_row; v += blockDim.x) {
      uint32_t w[8];
      ld256_na(src_ptr + (v << 5), w);
      st256_ef(dst_ptr + (v << 5), w);
    }
    if (threadIdx.x == 0) {
      permuted_scales[permuted_row] = unpermuted_scales[src_tok * top_k + k_rank];
    }
  }
}

// Launchers
void launch_block_prefix(
    int const* token_selected_experts, int* blocked_counts, int* blocked_rows,
    int64_t num_tokens, int64_t num_experts, int64_t top_k,
    int64_t ntb, int64_t nbs, cudaStream_t stream) {
  dim3 grid(num_experts, nbs);
  if (ntb <= 32) fi_blockExpertPrefixSumKernel<32><<<grid, ntb, 0, stream>>>(token_selected_experts, blocked_counts, blocked_rows, num_tokens, top_k);
  else if (ntb <= 64) fi_blockExpertPrefixSumKernel<64><<<grid, ntb, 0, stream>>>(token_selected_experts, blocked_counts, blocked_rows, num_tokens, top_k);
  else if (ntb <= 128) fi_blockExpertPrefixSumKernel<128><<<grid, ntb, 0, stream>>>(token_selected_experts, blocked_counts, blocked_rows, num_tokens, top_k);
  else if (ntb <= 256) fi_blockExpertPrefixSumKernel<256><<<grid, ntb, 0, stream>>>(token_selected_experts, blocked_counts, blocked_rows, num_tokens, top_k);
  else if (ntb <= 512) fi_blockExpertPrefixSumKernel<512><<<grid, ntb, 0, stream>>>(token_selected_experts, blocked_counts, blocked_rows, num_tokens, top_k);
  else fi_blockExpertPrefixSumKernel<1024><<<grid, ntb, 0, stream>>>(token_selected_experts, blocked_counts, blocked_rows, num_tokens, top_k);
}

void run_baseline_5k(
    torch::Tensor input, torch::Tensor topk_ids, torch::Tensor topk_scales,
    torch::Tensor blocked_counts, torch::Tensor blocked_cumsum, torch::Tensor blocked_rows,
    torch::Tensor perm_to_unperm, torch::Tensor unperm_to_perm, torch::Tensor expert_offsets,
    torch::Tensor perm_out, torch::Tensor perm_scales,
    torch::Tensor problem_shapes, torch::Tensor tma_strides, torch::Tensor ptr_offsets,
    int64_t num_experts, int64_t gemm1_n) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int64_t num_tokens = input.size(0);
  int64_t hidden = input.size(1);
  int64_t top_k = topk_ids.size(1);
  int64_t ntb = computeNumTokensPerBlock(num_tokens, num_experts);
  int64_t nbs = ceil_div(num_tokens, ntb);
  int64_t total_blks = num_experts * nbs;

  launch_block_prefix(topk_ids.data_ptr<int>(), blocked_counts.data_ptr<int>(),
                      blocked_rows.data_ptr<int>(), num_tokens, num_experts, top_k, ntb, nbs, stream);
  if (total_blks <= 1024) {
    if (total_blks <= 32) fi_globalExpertPrefixSumKernel<32><<<1, 32, 0, stream>>>(blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(), num_experts, nbs);
    else if (total_blks <= 64) fi_globalExpertPrefixSumKernel<64><<<1, 64, 0, stream>>>(blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(), num_experts, nbs);
    else if (total_blks <= 128) fi_globalExpertPrefixSumKernel<128><<<1, 128, 0, stream>>>(blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(), num_experts, nbs);
    else if (total_blks <= 256) fi_globalExpertPrefixSumKernel<256><<<1, 256, 0, stream>>>(blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(), num_experts, nbs);
    else if (total_blks <= 512) fi_globalExpertPrefixSumKernel<512><<<1, 512, 0, stream>>>(blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(), num_experts, nbs);
    else fi_globalExpertPrefixSumKernel<1024><<<1, 1024, 0, stream>>>(blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(), num_experts, nbs);
  } else {
    int64_t ept = ceil_div(total_blks, 1024);
    fi_globalExpertPrefixSumLargeKernel<1024><<<1, 1024, 0, stream>>>(blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(), num_experts, nbs, ept);
  }
  fi_mergeExpertPrefixSumKernel<<<dim3(num_experts, nbs), ntb, 0, stream>>>(
      blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), blocked_rows.data_ptr<int>(),
      perm_to_unperm.data_ptr<int>(), unperm_to_perm.data_ptr<int>(), num_tokens);
  int64_t expanded = num_tokens * top_k;
  int64_t expand_blocks = std::min<int64_t>(expanded, 1024);
  fi_expandInputRowsKernel_128<<<expand_blocks, 256, 0, stream>>>(
      reinterpret_cast<uint4 const*>(input.data_ptr()),
      reinterpret_cast<uint4*>(perm_out.data_ptr()),
      topk_scales.data_ptr<float>(), perm_scales.data_ptr<float>(),
      perm_to_unperm.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(),
      num_tokens, (hidden * 2) / 16, num_experts);
  fi_computeStridesTmaKernel<<<ceil_div(num_experts, 256), 256, 0, stream>>>(
      expert_offsets.data_ptr<int64_t>(), problem_shapes.data_ptr<int32_t>(),
      tma_strides.data_ptr<int64_t>(), ptr_offsets.data_ptr<int64_t>(),
      num_experts, gemm1_n, hidden);
}

void run_fused_3k(
    torch::Tensor input, torch::Tensor topk_ids, torch::Tensor topk_scales,
    torch::Tensor blocked_counts, torch::Tensor blocked_cumsum, torch::Tensor blocked_rows,
    torch::Tensor perm_to_unperm, torch::Tensor unperm_to_perm, torch::Tensor expert_offsets,
    torch::Tensor perm_out, torch::Tensor perm_scales,
    torch::Tensor problem_shapes, torch::Tensor tma_strides, torch::Tensor ptr_offsets,
    int64_t num_experts, int64_t gemm1_n) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int64_t num_tokens = input.size(0);
  int64_t hidden = input.size(1);
  int64_t top_k = topk_ids.size(1);
  int64_t ntb = computeNumTokensPerBlock(num_tokens, num_experts);
  int64_t nbs = ceil_div(num_tokens, ntb);
  int64_t total_blks = num_experts * nbs;

  // Kernel 1: blockExpertPrefixSum
  launch_block_prefix(topk_ids.data_ptr<int>(), blocked_counts.data_ptr<int>(),
                      blocked_rows.data_ptr<int>(), num_tokens, num_experts, top_k, ntb, nbs, stream);
  // Kernel 2: fused globalExpertPrefixSum + computeStridesTma
  int64_t ept = ceil_div(total_blks, 1024);
  fusedGlobalPrefixAndTmaKernel<1024><<<1, 1024, 0, stream>>>(
      blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(),
      problem_shapes.data_ptr<int32_t>(), tma_strides.data_ptr<int64_t>(), ptr_offsets.data_ptr<int64_t>(),
      num_experts, nbs, ept, gemm1_n, hidden);
  // Kernel 3: fused mergeExpertPrefixSum + 256-bit expandInputRows
  fusedMergeAndExpand256Kernel<<<dim3(num_experts, nbs), 256, 0, stream>>>(
      blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), blocked_rows.data_ptr<int>(),
      perm_to_unperm.data_ptr<int>(), unperm_to_perm.data_ptr<int>(),
      reinterpret_cast<uint8_t const*>(input.data_ptr()),
      reinterpret_cast<uint8_t*>(perm_out.data_ptr()),
      topk_scales.data_ptr<float>(), perm_scales.data_ptr<float>(),
      num_tokens, hidden * 2, top_k, ntb);
}

void run_fused_4k_256(
    torch::Tensor input, torch::Tensor topk_ids, torch::Tensor topk_scales,
    torch::Tensor blocked_counts, torch::Tensor blocked_cumsum, torch::Tensor blocked_rows,
    torch::Tensor perm_to_unperm, torch::Tensor unperm_to_perm, torch::Tensor expert_offsets,
    torch::Tensor perm_out, torch::Tensor perm_scales,
    torch::Tensor problem_shapes, torch::Tensor tma_strides, torch::Tensor ptr_offsets,
    int64_t num_experts, int64_t gemm1_n) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int64_t num_tokens = input.size(0);
  int64_t hidden = input.size(1);
  int64_t top_k = topk_ids.size(1);
  int64_t ntb = computeNumTokensPerBlock(num_tokens, num_experts);
  int64_t nbs = ceil_div(num_tokens, ntb);
  int64_t total_blks = num_experts * nbs;

  launch_block_prefix(topk_ids.data_ptr<int>(), blocked_counts.data_ptr<int>(),
                      blocked_rows.data_ptr<int>(), num_tokens, num_experts, top_k, ntb, nbs, stream);
  int64_t ept = ceil_div(total_blks, 1024);
  fusedGlobalPrefixAndTmaKernel<1024><<<1, 1024, 0, stream>>>(
      blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(),
      problem_shapes.data_ptr<int32_t>(), tma_strides.data_ptr<int64_t>(), ptr_offsets.data_ptr<int64_t>(),
      num_experts, nbs, ept, gemm1_n, hidden);
  fi_mergeExpertPrefixSumKernel<<<dim3(num_experts, nbs), ntb, 0, stream>>>(
      blocked_counts.data_ptr<int>(), blocked_cumsum.data_ptr<int>(), blocked_rows.data_ptr<int>(),
      perm_to_unperm.data_ptr<int>(), unperm_to_perm.data_ptr<int>(), num_tokens);
  int64_t expanded = num_tokens * top_k;
  int64_t expand_blocks = std::min<int64_t>(expanded, 2048);
  expandInputRows256Kernel<<<expand_blocks, 256, 0, stream>>>(
      reinterpret_cast<uint8_t const*>(input.data_ptr()),
      reinterpret_cast<uint8_t*>(perm_out.data_ptr()),
      topk_scales.data_ptr<float>(), perm_scales.data_ptr<float>(),
      perm_to_unperm.data_ptr<int>(), expert_offsets.data_ptr<int64_t>(),
      num_tokens, hidden * 2, top_k, num_experts);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_baseline_5k", &run_baseline_5k);
  m.def("run_fused_3k", &run_fused_3k);
  m.def("run_fused_4k_256", &run_fused_4k_256);
}
