// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <stdexcept>
#include <string>

static inline void ck(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
  }
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ============================================================================
// Operator (A): Fused BF16 RMSNorm
// Applies SM120 KB recipes:
//   - gmem_256bit_ldg_stg: 32-byte (16 bf16) ld.global.nc.v8.b32 / st.global.v8.b32
//   - mufu_f2fp_ffma2_issue_overlap: cvt.rn.bf16x2.f32 (F2FP) packing
//   - warp_shuffle_full_mask: 0xffffffff full-mask __shfl_down_sync
//   - rmem_array_runtime_index_local_frame: static unrolled register arrays (STACK=0)
//   - rmem_bf16_widen_transient: compact bf16x2 -> f32 widening
// ============================================================================

__device__ __forceinline__ void ld_global_v8_b32(
    const void* ptr, uint32_t (&r)[8]) {
  asm volatile(
      "ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ void st_global_v8_b32(
    void* ptr, const uint32_t (&r)[8]) {
  asm volatile(
      "st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :: "l"(ptr),
         "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
         "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7])
      : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t p) {
  float2 out;
  uint32_t lo = (p & 0xFFFFu) << 16;
  uint32_t hi = (p & 0xFFFF0000u);
  out.x = __uint_as_float(lo);
  out.y = __uint_as_float(hi);
  return out;
}

__device__ __forceinline__ float warp_sum_full(float v) {
  #pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, delta, 32);
  }
  return v;
}

// Fast path: N divisible by 16, 32B-aligned rows, register-cached x (for N <= 8192).
// Block = 256 threads (8 warps); each thread holds VECS_PER_THREAD * 16 bf16.
// For N = 4096: VECS = 1 (16 bf16/thread, 1 LDG.256 + 1 STG.256 per row)
// For N = 8192: VECS = 2 (32 bf16/thread, 2 LDG.256 + 2 STG.256 per row)
template <int kVecsPerThread>
__global__ void __launch_bounds__(256, 2) rmsnorm_bf16_fast_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * N;
  __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * N;

  uint32_t x_reg[kVecsPerThread][8];
  float sum_sq = 0.0f;

  #pragma unroll
  for (int v = 0; v < kVecsPerThread; ++v) {
    const int col = (v * 256 + tid) * 16;
    ld_global_v8_b32(x_row + col, x_reg[v]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fx = unpack_bf16x2(x_reg[v][i]);
      sum_sq = fmaf(fx.x, fx.x, sum_sq);
      sum_sq = fmaf(fx.y, fx.y, sum_sq);
    }
  }

  sum_sq = warp_sum_full(sum_sq);
  __shared__ float warp_sums[8];
  if (lane == 0) warp_sums[warp] = sum_sq;
  __syncthreads();

  float total = (tid < 8) ? warp_sums[tid] : 0.0f;
  if (warp == 0) {
    total = warp_sum_full(total);
    if (lane == 0) warp_sums[0] = rsqrtf(total / static_cast<float>(N) + eps);
  }
  __syncthreads();
  const float inv_rms = warp_sums[0];

  #pragma unroll
  for (int v = 0; v < kVecsPerThread; ++v) {
    const int col = (v * 256 + tid) * 16;
    uint32_t w_reg[8];
    uint32_t out_reg[8];
    ld_global_v8_b32(w + col, w_reg);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fx = unpack_bf16x2(x_reg[v][i]);
      float2 fw = unpack_bf16x2(w_reg[i]);
      float o0 = fx.x * inv_rms * fw.x;
      float o1 = fx.y * inv_rms * fw.y;
      out_reg[i] = pack_bf16x2(o0, o1);
    }
    st_global_v8_b32(y_row + col, out_reg);
  }
}

// Generic path: arbitrary N (including non-16-aligned tails and unaligned row pointers).
// Uses 256-bit loads/stores for aligned 16-element chunks when row is 32B aligned,
// otherwise falls back cleanly to scalar bf16.
__global__ void __launch_bounds__(256, 2) rmsnorm_bf16_generic_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M,
    int N,
    float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * N;
  __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * N;

  const bool aligned32 =
      (((reinterpret_cast<uintptr_t>(x_row) |
         reinterpret_cast<uintptr_t>(w) |
         reinterpret_cast<uintptr_t>(y_row)) & 31u) == 0u);

  const int n_vec = aligned32 ? (N / 16) : 0;
  float sum_sq = 0.0f;

  for (int idx = tid; idx < n_vec; idx += 256) {
    uint32_t xr[8];
    ld_global_v8_b32(x_row + idx * 16, xr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fx = unpack_bf16x2(xr[i]);
      sum_sq = fmaf(fx.x, fx.x, sum_sq);
      sum_sq = fmaf(fx.y, fx.y, sum_sq);
    }
  }
  for (int col = n_vec * 16 + tid; col < N; col += 256) {
    float fx = __bfloat162float(x_row[col]);
    sum_sq = fmaf(fx, fx, sum_sq);
  }

  sum_sq = warp_sum_full(sum_sq);
  __shared__ float warp_sums[8];
  if (lane == 0) warp_sums[warp] = sum_sq;
  __syncthreads();

  float total = (tid < 8) ? warp_sums[tid] : 0.0f;
  if (warp == 0) {
    total = warp_sum_full(total);
    if (lane == 0) warp_sums[0] = rsqrtf(total / static_cast<float>(N) + eps);
  }
  __syncthreads();
  const float inv_rms = warp_sums[0];

  for (int idx = tid; idx < n_vec; idx += 256) {
    uint32_t xr[8], wr[8], yr[8];
    ld_global_v8_b32(x_row + idx * 16, xr);
    ld_global_v8_b32(w + idx * 16, wr);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float2 fx = unpack_bf16x2(xr[i]);
      float2 fw = unpack_bf16x2(wr[i]);
      yr[i] = pack_bf16x2(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
    }
    st_global_v8_b32(y_row + idx * 16, yr);
  }
  for (int col = n_vec * 16 + tid; col < N; col += 256) {
    float fx = __bfloat162float(x_row[col]);
    float fw = __bfloat162float(w[col]);
    y_row[col] = __float2bfloat16_rn(fx * inv_rms * fw);
  }
}

static void launch_rmsnorm_bf16(
    torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && y.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous(), "contiguous required");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
              w.scalar_type() == torch::kBFloat16 &&
              y.scalar_type() == torch::kBFloat16, "bf16 required");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 1 && y.sizes() == x.sizes(), "shape mismatch");
  const int M = static_cast<int>(x.size(0));
  const int N = static_cast<int>(x.size(1));
  TORCH_CHECK(w.size(0) == N, "weight size mismatch");

  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const bool aligned32 =
      (((reinterpret_cast<uintptr_t>(xp) |
         reinterpret_cast<uintptr_t>(wp) |
         reinterpret_cast<uintptr_t>(yp)) & 31u) == 0u);

  if (aligned32 && N == 4096) {
    rmsnorm_bf16_fast_k<1><<<M, 256, 0, stream>>>(xp, wp, yp, M, N, static_cast<float>(eps));
  } else if (aligned32 && N == 8192) {
    rmsnorm_bf16_fast_k<2><<<M, 256, 0, stream>>>(xp, wp, yp, M, N, static_cast<float>(eps));
  } else {
    rmsnorm_bf16_generic_k<<<M, 256, 0, stream>>>(xp, wp, yp, M, N, static_cast<float>(eps));
  }
  ck(cudaGetLastError(), "rmsnorm launch");
}

// ============================================================================
// Operator (B): Tensor Core BF16 GEMM  C[M, N] = A[M, K] @ B[N, K]^T
// Applies SM120 KB recipes:
//   - Hard SM120 boundary: NO tcgen05 / TMEM; uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   - cp_async_full_tile: 16B cp.async.cg.shared.global multi-stage (3-stage) pipeline
//   - smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128: SW128 XOR swizzle (off ^ (((off>>7)&7)<<4))
//   - mma_sync_hmma_run_register_feed: ldmatrix.x4 (LDSM.16.M88.4) zero-MOV feed + D>=2 interleaving
//   - mufu_f2fp_ffma2_issue_overlap: cvt.rn.bf16x2.f32 (F2FP) epilogue packing
//
// Tile geometry:
//   BM = 128, BN = 128, BK = 64 (128B row pitch -> exact SW128 width!)
//   STAGES = 3 (sA: 3 * 128 * 64 * 2B = 48 KiB; sB: 3 * 128 * 64 * 2B = 48 KiB -> 96 KiB dynamic smem)
//   Block = 256 threads = 8 warps arranged as 2x4 (warp_m in [0,1], warp_n in [0,3])
//   Each warp computes 64x32 C tile = (4 m16 tiles) x (4 n8 tiles) = 16 m16n8k16 accumulators (64 f32 regs)
//   Each k16 step issues 4x4=16 interleaved HMMA (distance D >= 4 across accumulators).
// ============================================================================

__device__ __forceinline__ uint32_t sw128_off(uint32_t row, uint32_t col_bytes) {
  // row pitch = 128 bytes; XOR 16-byte chunk index with (row & 7)
  uint32_t off = (row << 7) | col_bytes;
  return off ^ (((off >> 7) & 7u) << 4);
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(256, 1) gemm_bf16_sm120_k(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M,
    int N,
    int K) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 3;
  constexpr int STAGE_BYTES = BM * BK * 2;  // 16384 B for A, 16384 B for B

  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t smem_base = smem_u32(smem_raw);
  const uint32_t sA_base = smem_base;
  const uint32_t sB_base = smem_base + STAGES * STAGE_BYTES;

  // Swizzled block order along M/N for L2 reuse (group of 8 M-tiles)
  const int grid_m = M / BM;
  const int grid_n = N / BN;
  constexpr int GROUP_M = 8;
  const int tiles_per_group = GROUP_M * grid_n;
  const int group_id = blockIdx.x / tiles_per_group;
  const int first_m = group_id * GROUP_M;
  const int group_size_m = min(grid_m - first_m, GROUP_M);
  const int in_group = blockIdx.x - group_id * tiles_per_group;
  const int bm = first_m + (in_group % group_size_m);
  const int bn = in_group / group_size_m;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;  // 0..1 -> 64 rows each
  const int warp_n = warp & 3;   // 0..3 -> 32 cols each

  const __nv_bfloat16* A_tile = A + static_cast<int64_t>(bm * BM) * K;
  const __nv_bfloat16* B_tile = B + static_cast<int64_t>(bn * BN) * K;

  // 256 threads load 128x64 bf16 = 1024 chunks of 16B -> 4 chunks/thread
  // Layout: 8 chunks per row (64 bf16 = 128B = 8 * 16B), so 256 threads cover 32 rows per step.
  const int load_row0 = tid >> 3;         // 0..31
  const int load_col_chunk = tid & 7;     // 0..7 (each 16B = 8 bf16)
  const uint32_t load_col_bytes = static_cast<uint32_t>(load_col_chunk << 4);

  auto issue_stage = [&](int stage_idx, int k_offset) {
    const uint32_t sa_stg = sA_base + static_cast<uint32_t>(stage_idx * STAGE_BYTES);
    const uint32_t sb_stg = sB_base + static_cast<uint32_t>(stage_idx * STAGE_BYTES);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = load_row0 + r * 32;
      const uint32_t dst_off = sw128_off(static_cast<uint32_t>(row), load_col_bytes);
      cp_async_cg_16(sa_stg + dst_off, A_tile + static_cast<int64_t>(row) * K + k_offset + load_col_chunk * 8);
      cp_async_cg_16(sb_stg + dst_off, B_tile + static_cast<int64_t>(row) * K + k_offset + load_col_chunk * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  // Precompute ldmatrix.x4 per-lane row/col offsets (verified in 014 & 016):
  //   A 16x16 tile: row = (lane & 7) + ((lane >> 3) & 1) * 8, col_chunk_16B = (lane >> 4)
  //   B 16x16 tile (2 consecutive n8 tiles stacked along N): same 16x16 b16 ldmatrix.x4!
  //     r[0], r[2] -> first n8 tile (rows 0..7 of the 16 N-rows, k=0..7 and k=8..15)
  //     r[1], r[3] -> second n8 tile (rows 8..15 of the 16 N-rows, k=0..7 and k=8..15)
  const uint32_t ldm_row_in_16 = static_cast<uint32_t>((lane & 7) + (((lane >> 3) & 1) << 3));
  const uint32_t ldm_col_in_16 = static_cast<uint32_t>((lane >> 4) << 4);  // 0 or 16 bytes

  const int num_k_tiles = K / BK;
  // Prologue: fill STAGES - 1 = 2 stages
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < num_k_tiles) {
      issue_stage(s, s * BK);
    }
  }

  float acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[mi][ni][c] = 0.0f;

  // Mainloop
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int next_kt = kt + (STAGES - 1);
    if (next_kt < num_k_tiles) {
      issue_stage(next_kt % STAGES, next_kt * BK);
      asm volatile("cp.async.wait_group 2;" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    __syncthreads();

    const int cur_stage = kt % STAGES;
    const uint32_t sa_stg = sA_base + static_cast<uint32_t>(cur_stage * STAGE_BYTES);
    const uint32_t sb_stg = sB_base + static_cast<uint32_t>(cur_stage * STAGE_BYTES);

    // 4 k16 steps inside BK=64
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t k_col_bytes = static_cast<uint32_t>(ks * 32) + ldm_col_in_16;
      uint32_t a_frag[4][4];
      uint32_t b_frag[2][4];  // 2 x ldmatrix.x4 covers 32 N-rows = 4 n8 tiles!

      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const uint32_t row_a = static_cast<uint32_t>(warp_m * 64 + mi * 16) + ldm_row_in_16;
        ldmatrix_x4(a_frag[mi], sa_stg + sw128_off(row_a, k_col_bytes));
      }
      #pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const uint32_t row_b = static_cast<uint32_t>(warp_n * 32 + nb * 16) + ldm_row_in_16;
        ldmatrix_x4(b_frag[nb], sb_stg + sw128_off(row_b, k_col_bytes));
      }

      // Issue 4x4 = 16 HMMA interleaved across accumulators (D >= 4)
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
          uint32_t b0[2] = {b_frag[nb][0], b_frag[nb][2]};
          uint32_t b1[2] = {b_frag[nb][1], b_frag[nb][3]};
          mma_m16n8k16_bf16(acc[mi][nb * 2 + 0], a_frag[mi], b0);
          mma_m16n8k16_bf16(acc[mi][nb * 2 + 1], a_frag[mi], b1);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: store C[M, N] in bf16 using F2FP (cvt.rn.bf16x2.f32)
  // Verified m16n8k16 accumulator layout (014):
  //   g = lane >> 2 (0..7), t = lane & 3 (0..3)
  //   c0, c1 -> (g, 2t), (g, 2t+1)
  //   c2, c3 -> (g+8, 2t), (g+8, 2t+1)
  const int g = lane >> 2;
  const int t = lane & 3;
  __nv_bfloat16* C_tile = C + static_cast<int64_t>(bm * BM) * N + bn * BN;

  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int row0 = warp_m * 64 + mi * 16 + g;
    const int row1 = row0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int col = warp_n * 32 + ni * 8 + t * 2;
      uint32_t p0 = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      uint32_t p1 = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
      *reinterpret_cast<uint32_t*>(C_tile + static_cast<int64_t>(row0) * N + col) = p0;
      *reinterpret_cast<uint32_t*>(C_tile + static_cast<int64_t>(row1) * N + col) = p1;
    }
  }
}

static bool g_gemm_smem_configured = false;

static void launch_gemm_bf16(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && C.is_contiguous(), "contiguous required");
  TORCH_CHECK(A.scalar_type() == torch::kBFloat16 &&
              B.scalar_type() == torch::kBFloat16 &&
              C.scalar_type() == torch::kBFloat16, "bf16 required");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && C.dim() == 2, "2D tensors required");
  const int M = static_cast<int>(A.size(0));
  const int K = static_cast<int>(A.size(1));
  const int N = static_cast<int>(B.size(0));
  TORCH_CHECK(B.size(1) == K && C.size(0) == M && C.size(1) == N, "GEMM shape mismatch");
  TORCH_CHECK((M % 128) == 0 && (N % 128) == 0 && (K % 64) == 0,
              "M,N must be multiples of 128 and K multiple of 64");

  constexpr int SMEM_BYTES = 3 * 2 * 128 * 64 * 2;  // 98304 B (96 KiB)
  if (!g_gemm_smem_configured) {
    ck(cudaFuncSetAttribute(
           gemm_bf16_sm120_k,
           cudaFuncAttributeMaxDynamicSharedMemorySize,
           SMEM_BYTES),
       "cudaFuncSetAttribute smem");
    g_gemm_smem_configured = true;
  }

  auto* ap = reinterpret_cast<const __nv_bfloat16*>(A.data_ptr());
  auto* bp = reinterpret_cast<const __nv_bfloat16*>(B.data_ptr());
  auto* cp = reinterpret_cast<__nv_bfloat16*>(C.data_ptr());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int grid = (M / 128) * (N / 128);
  gemm_bf16_sm120_k<<<grid, 256, SMEM_BYTES, stream>>>(ap, bp, cp, M, N, K);
  ck(cudaGetLastError(), "gemm launch");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm_bf16", &launch_rmsnorm_bf16, "Fused BF16 RMSNorm on SM120");
  m.def("gemm_bf16", &launch_gemm_bf16, "Tensor Core BF16 GEMM (A @ B^T) on SM120");
}
