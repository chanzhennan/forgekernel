// fk-cuda-cflags: -gencode=arch=compute_120a,code=sm_120a -lineinfo
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

static inline void ck_rt(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
  }
}

static inline void ck_drv(CUresult e, const char* msg) {
  if (e != CUDA_SUCCESS) {
    const char* s = nullptr;
    cuGetErrorString(e, &s);
    throw std::runtime_error(std::string(msg) + ": " + (s ? s : "CUresult error"));
  }
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_LOOP_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_LOOP_%=;\n\t}"
      :: "r"(bar), "r"(parity) : "memory");
}

__device__ __forceinline__ void cp_async_bulk_cta(
    uint32_t smem_dst, const void* gmem_src, uint32_t bytes, uint32_t mbar_addr) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :: "r"(smem_dst), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void tma_gather4_cta(
    uint32_t dst_smem, uint64_t tmap_ptr, int c0, int r0, int r1, int r2, int r3, uint32_t mbar_addr) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
      :: "r"(dst_smem), "l"(tmap_ptr), "r"(c0), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(mbar_addr)
      : "memory");
}

// ============================================================================
// Part A: FP8 (m16n8k32 e4m3/e5m2) and optional SM120a Block-Scaled
//         MXFP8 (m16n8k32) & NVFP4 (m16n8k64) mma.sync
// ============================================================================
__device__ __forceinline__ void mma_fp8_e4m3_e4m3(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_e5m2_e4m3(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#ifdef ENABLE_SM120A_BLOCKSCALED
__device__ __forceinline__ void mma_mxfp8_bs_e4m3(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ void mma_nvfp4_bs_e2m1(
    float (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

// FP8 m16n8k32 tile verify: A is [16, 32] row-major uint8, B is [8, 32] col-major (i.e. B^T [8,32] row-major) uint8,
// C and D are [16, 8] row-major float32.
// Fragment mapping (PTX ISA m16n8k32 8-bit):
//   g = lane >> 2 (0..7), t = lane & 3 (0..3)
//   a0 = A[g,     4t .. 4t+3], a1 = A[g+8, 4t .. 4t+3],
//   a2 = A[g, 16+4t .. 19+4t], a3 = A[g+8, 16+4t .. 19+4t]
//   b0 = B[g,     4t .. 4t+3], b1 = B[g, 16+4t .. 19+4t]
//   c0 = C[g, 2t], c1 = C[g, 2t+1], c2 = C[g+8, 2t], c3 = C[g+8, 2t+1]
// mode: 0 = fp8 e4m3 x e4m3, 1 = fp8 e5m2 x e4m3, 2 = mxfp8 block-scale (if enabled)
__global__ void fp8_tile_verify_k(
    const uint8_t* __restrict__ A_rm,
    const uint8_t* __restrict__ B_cm,
    const float* __restrict__ C_rm,
    float* __restrict__ D_rm,
    uint32_t sfa,
    uint32_t sfb,
    int mode) {
  int lane = threadIdx.x;
  int g = lane >> 2;
  int t = lane & 3;
  const uint32_t* A_u32 = reinterpret_cast<const uint32_t*>(A_rm);
  const uint32_t* B_u32 = reinterpret_cast<const uint32_t*>(B_cm);

  uint32_t a0 = A_u32[g * 8 + t];
  uint32_t a1 = A_u32[(g + 8) * 8 + t];
  uint32_t a2 = A_u32[g * 8 + 4 + t];
  uint32_t a3 = A_u32[(g + 8) * 8 + 4 + t];

  uint32_t b0 = B_u32[g * 8 + t];
  uint32_t b1 = B_u32[g * 8 + 4 + t];

  float c[4];
  c[0] = C_rm[g * 8 + 2 * t + 0];
  c[1] = C_rm[g * 8 + 2 * t + 1];
  c[2] = C_rm[(g + 8) * 8 + 2 * t + 0];
  c[3] = C_rm[(g + 8) * 8 + 2 * t + 1];

  if (mode == 0) {
    mma_fp8_e4m3_e4m3(c, a0, a1, a2, a3, b0, b1);
  } else if (mode == 1) {
    mma_fp8_e5m2_e4m3(c, a0, a1, a2, a3, b0, b1);
  }
#ifdef ENABLE_SM120A_BLOCKSCALED
  else if (mode == 2) {
    mma_mxfp8_bs_e4m3(c, a0, a1, a2, a3, b0, b1, sfa, sfb);
  }
#endif

  D_rm[g * 8 + 2 * t + 0] = c[0];
  D_rm[g * 8 + 2 * t + 1] = c[1];
  D_rm[(g + 8) * 8 + 2 * t + 0] = c[2];
  D_rm[(g + 8) * 8 + 2 * t + 1] = c[3];
}

#ifdef ENABLE_SM120A_BLOCKSCALED
// NVFP4 m16n8k64 tile verify: A is [16, 32] packed uint8 (64 e2m1 = 32 bytes/row),
// B is [8, 32] packed uint8 (64 e2m1 = 32 bytes/col), C and D are [16, 8] float32.
// Each 32-bit register holds 8 e2m1 nibbles (low nibble first), so the u32 indexing
// over 32 bytes/row matches m16n8k32's 32 bytes/row layout.
__global__ void nvfp4_tile_verify_k(
    const uint8_t* __restrict__ A_packed,
    const uint8_t* __restrict__ B_packed,
    const float* __restrict__ C_rm,
    float* __restrict__ D_rm,
    uint32_t sfa,
    uint32_t sfb) {
  int lane = threadIdx.x;
  int g = lane >> 2;
  int t = lane & 3;
  const uint32_t* A_u32 = reinterpret_cast<const uint32_t*>(A_packed);
  const uint32_t* B_u32 = reinterpret_cast<const uint32_t*>(B_packed);

  uint32_t a0 = A_u32[g * 8 + t];
  uint32_t a1 = A_u32[(g + 8) * 8 + t];
  uint32_t a2 = A_u32[g * 8 + 4 + t];
  uint32_t a3 = A_u32[(g + 8) * 8 + 4 + t];

  uint32_t b0 = B_u32[g * 8 + t];
  uint32_t b1 = B_u32[g * 8 + 4 + t];

  float c[4];
  c[0] = C_rm[g * 8 + 2 * t + 0];
  c[1] = C_rm[g * 8 + 2 * t + 1];
  c[2] = C_rm[(g + 8) * 8 + 2 * t + 0];
  c[3] = C_rm[(g + 8) * 8 + 2 * t + 1];

  mma_nvfp4_bs_e2m1(c, a0, a1, a2, a3, b0, b1, sfa, sfb);

  D_rm[g * 8 + 2 * t + 0] = c[0];
  D_rm[g * 8 + 2 * t + 1] = c[1];
  D_rm[(g + 8) * 8 + 2 * t + 0] = c[2];
  D_rm[(g + 8) * 8 + 2 * t + 1] = c[3];
}
#endif

// Same-accumulator distance D = 1, 2, 4 clock64 cycle probe for FP8 / optional block-scaled MMA.
// kKind: 0 = fp8 e4m3 x e4m3, 1 = fp8 e5m2 x e4m3, 2 = mxfp8 bs, 3 = nvfp4 bs
template <int D, int kKind>
__global__ void __launch_bounds__(256, 1) mma_dist_k(
    const uint32_t* __restrict__ in,
    float* __restrict__ out,
    uint64_t* __restrict__ cyc,
    int nrep) {
  float acc[D][4];
#pragma unroll
  for (int d = 0; d < D; ++d) {
    acc[d][0] = 0.0f;
    acc[d][1] = 0.0f;
    acc[d][2] = 0.0f;
    acc[d][3] = 0.0f;
  }
  uint32_t a0 = in[0], a1 = in[1], a2 = in[2], a3 = in[3];
  uint32_t b0 = in[4], b1 = in[5];
  uint32_t sfa = in[6], sfb = in[7];

  __syncthreads();
  uint64_t t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < nrep; ++r) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if constexpr (kKind == 0) {
        mma_fp8_e4m3_e4m3(acc[d], a0, a1, a2, a3, b0, b1);
      } else if constexpr (kKind == 1) {
        mma_fp8_e5m2_e4m3(acc[d], a0, a1, a2, a3, b0, b1);
      }
#ifdef ENABLE_SM120A_BLOCKSCALED
      else if constexpr (kKind == 2) {
        mma_mxfp8_bs_e4m3(acc[d], a0, a1, a2, a3, b0, b1, sfa, sfb);
      } else if constexpr (kKind == 3) {
        mma_nvfp4_bs_e2m1(acc[d], a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
#endif
    }
  }
  uint64_t t1 = clock64();

  float sum = 0.0f;
#pragma unroll
  for (int d = 0; d < D; ++d) {
    sum += acc[d][0] + acc[d][1] + acc[d][2] + acc[d][3];
  }
  int tid = threadIdx.x;
  out[tid] = sum;
  if ((tid & 31) == 0) {
    cyc[tid >> 5] = t1 - t0;
  }
}

// ============================================================================
// Part B: Warp Specialization (setmaxnreg.dec / setmaxnreg.inc + mbarrier 2-slot ring)
// ============================================================================
// 256 threads = 2 warpgroups:
//   WG0 (threads 0..127, 4 warps; warp 0 issues cp.async.bulk.shared::cta): setmaxnreg.dec 40
//   WG1 (threads 128..255, 4 consumer warps): setmaxnreg.inc 168
// Pool budget: 256 * 104? Wait: entry cap for __launch_bounds__(256, 1) is floor(65536/256) = 256,
// or for 256 threads (2 WGs): 40*128 + 168*128 = 26,624 <= 65,536 (safe, well below pool cap).
// To also test real register pressure vs uniform cap, we provide a 384-thread (3 WG) variant or
// 256-thread producer/consumer variant. Here we use 256 threads (WG0=producer dec 40, WG1=consumer inc 168)
// directly matching 4 consumer warps + producer warpgroup (with warp 0 issuing bulk copy) so .sync.aligned
// holds cleanly across all 4 warps in each warpgroup.
#define SETMAXNREG_DEC(R) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R))
#define SETMAXNREG_INC(R) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R))

template <bool kUseSetMaxNReg>
__global__ void __launch_bounds__(256, 1) ws_mbarrier_bulk_ring_k(
    const float* __restrict__ g_in,
    float* __restrict__ g_out,
    int n_tiles) {
  // 2-slot ring, each slot = 128 floats = 512 bytes (16B aligned)
  __shared__ __align__(128) float smem_ring[2][128];
  __shared__ __align__(8) uint64_t full_bar[2];
  __shared__ __align__(8) uint64_t empty_bar[2];

  const int tid = threadIdx.x;
  const int wg = tid >> 7;      // 0 = producer warpgroup, 1 = consumer warpgroup (4 warps)
  const int lane_in_wg = tid & 127;

  if (tid == 0) {
    mbar_init(smem_u32(&full_bar[0]), 1);
    mbar_init(smem_u32(&full_bar[1]), 1);
    mbar_init(smem_u32(&empty_bar[0]), 128);
    mbar_init(smem_u32(&empty_bar[1]), 128);
  }
  __syncthreads();

  if (wg == 0) {
    if constexpr (kUseSetMaxNReg) {
      SETMAXNREG_DEC(40);
    }
    if (tid == 0) {
      uint32_t empty_parity[2] = {0u, 0u};
      for (int tile = 0; tile < n_tiles; ++tile) {
        int slot = tile & 1;
        if (tile >= 2) {
          mbar_wait(smem_u32(&empty_bar[slot]), empty_parity[slot]);
          empty_parity[slot] ^= 1u;
        }
        uint32_t fbar = smem_u32(&full_bar[slot]);
        mbar_arrive_expect_tx(fbar, 128 * sizeof(float));
        cp_async_bulk_cta(
            smem_u32(smem_ring[slot]),
            g_in + static_cast<size_t>(tile) * 128,
            128 * sizeof(float),
            fbar);
      }
    }
  } else {
    if constexpr (kUseSetMaxNReg) {
      SETMAXNREG_INC(168);
    }
    uint32_t full_parity[2] = {0u, 0u};
    for (int tile = 0; tile < n_tiles; ++tile) {
      int slot = tile & 1;
      mbar_wait(smem_u32(&full_bar[slot]), full_parity[slot]);
      full_parity[slot] ^= 1u;

      float v = smem_ring[slot][lane_in_wg];
      // Exact small-integer affine transform: y = 2*x + 3
      g_out[static_cast<size_t>(tile) * 128 + lane_in_wg] = v * 2.0f + 3.0f;

      mbar_arrive(smem_u32(&empty_bar[slot]));
    }
  }
}

// ============================================================================
// Part C: TMA gather4 Indexed Rows (box {64, 1}, SW128, .shared::cta)
// ============================================================================
// SW128 byte-offset helper: for row r (0..NSLOT-1) and 16B chunk c (0..7) in a 128B row,
// SW128 XORs the 16B chunk index with (r & 7).
__device__ __forceinline__ int sw128_elem_offset(int r, int col) {
  int chunk = col >> 3;          // 8 uint16 = 16 bytes
  int in_chunk = col & 7;
  int sw_chunk = chunk ^ (r & 7);
  return r * 64 + (sw_chunk << 3) + in_chunk;
}

__global__ void __launch_bounds__(128, 1) tma_gather4_sw128_k(
    const __grid_constant__ CUtensorMap tm_in,
    const int32_t* __restrict__ row_idx,
    uint16_t* __restrict__ out_rm,
    uint64_t* __restrict__ clk_out,
    int n_groups) {
  // Up to 8 groups * 4 rows = 32 rows * 64 uint16 = 4096 bytes, 1024B aligned for SW128
  __shared__ __align__(1024) uint16_t smem_face[32 * 64];
  __shared__ __align__(8) uint64_t bar;

  const int tid = threadIdx.x;
  const uint32_t bar_a = smem_u32(&bar);
  const uint32_t face_a = smem_u32(smem_face);
  const uint64_t tmap_a = reinterpret_cast<uint64_t>(&tm_in);

  if (tid == 0) {
    mbar_init(bar_a, 1);
    asm volatile("prefetch.tensormap [%0];" :: "l"(tmap_a) : "memory");
  }
  __syncthreads();

  uint64_t t0 = 0, t1 = 0;
  if (tid == 0) {
    t0 = clock64();
    mbar_arrive_expect_tx(bar_a, static_cast<uint32_t>(n_groups * 4 * 128));
    for (int g = 0; g < n_groups; ++g) {
      int r0 = row_idx[4 * g + 0];
      int r1 = row_idx[4 * g + 1];
      int r2 = row_idx[4 * g + 2];
      int r3 = row_idx[4 * g + 3];
      tma_gather4_cta(face_a + static_cast<uint32_t>(g * 4 * 128), tmap_a, 0, r0, r1, r2, r3, bar_a);
    }
  }
  mbar_wait(bar_a, 0u);
  __syncthreads();
  if (tid == 0) {
    t1 = clock64();
    clk_out[0] = t1 - t0;
  }

  int total_rows = n_groups * 4;
  for (int idx = tid; idx < total_rows * 64; idx += blockDim.x) {
    int r = idx >> 6;
    int col = idx & 63;
    out_rm[idx] = smem_face[sw128_elem_offset(r, col)];
  }
}

// ============================================================================
// Host PyBind11 Wrappers (strict single SM120 GPU & budget enforcement)
// ============================================================================
static void check_sm120_single_gpu() {
  int count = 0;
  ck_rt(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  if (count != 1) throw std::runtime_error("exactly one visible GPU required");
  ck_rt(cudaSetDevice(0), "cudaSetDevice");
  ck_rt(cudaFree(0), "cudaFree(0) context init");
  cudaDeviceProp p{};
  ck_rt(cudaGetDeviceProperties(&p, 0), "cudaGetDeviceProperties");
  if (p.major != 12 || p.minor != 0) throw std::runtime_error("SM120 required");
}

static bool has_sm120a_blockscaled() {
#ifdef ENABLE_SM120A_BLOCKSCALED
  return true;
#else
  return false;
#endif
}

static torch::Tensor run_fp8_tile_verify(
    torch::Tensor A, torch::Tensor B, torch::Tensor C, int64_t sfa, int64_t sfb, int mode) {
  check_sm120_single_gpu();
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(A.dtype() == torch::kUInt8 && B.dtype() == torch::kUInt8 && C.dtype() == torch::kFloat32);
  TORCH_CHECK(A.numel() == 16 * 32 && B.numel() == 8 * 32 && C.numel() == 16 * 8);
  auto D = torch::full({16, 8}, -32768.0f, C.options());
  fp8_tile_verify_k<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      A.data_ptr<uint8_t>(), B.data_ptr<uint8_t>(), C.data_ptr<float>(), D.data_ptr<float>(),
      static_cast<uint32_t>(sfa), static_cast<uint32_t>(sfb), mode);
  ck_rt(cudaGetLastError(), "fp8_tile_verify_k");
  ck_rt(cudaDeviceSynchronize(), "sync fp8_tile_verify_k");
  return D;
}

static torch::Tensor run_nvfp4_tile_verify(
    torch::Tensor A, torch::Tensor B, torch::Tensor C, int64_t sfa, int64_t sfb) {
  check_sm120_single_gpu();
#ifdef ENABLE_SM120A_BLOCKSCALED
  TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(A.dtype() == torch::kUInt8 && B.dtype() == torch::kUInt8 && C.dtype() == torch::kFloat32);
  TORCH_CHECK(A.numel() == 16 * 32 && B.numel() == 8 * 32 && C.numel() == 16 * 8);
  auto D = torch::full({16, 8}, -32768.0f, C.options());
  nvfp4_tile_verify_k<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      A.data_ptr<uint8_t>(), B.data_ptr<uint8_t>(), C.data_ptr<float>(), D.data_ptr<float>(),
      static_cast<uint32_t>(sfa), static_cast<uint32_t>(sfb));
  ck_rt(cudaGetLastError(), "nvfp4_tile_verify_k");
  ck_rt(cudaDeviceSynchronize(), "sync nvfp4_tile_verify_k");
  return D;
#else
  throw std::runtime_error("compiled without ENABLE_SM120A_BLOCKSCALED");
#endif
}

static py::dict run_mma_dist(torch::Tensor in_u32, int kind, int dist, int threads, int nrep) {
  check_sm120_single_gpu();
  TORCH_CHECK(in_u32.is_cuda() && in_u32.dtype() == torch::kUInt32 && in_u32.numel() >= 8);
  TORCH_CHECK(threads == 128 || threads == 256);
  auto out = torch::zeros({threads}, torch::TensorOptions().dtype(torch::kFloat32).device(in_u32.device()));
  auto cyc = torch::zeros({threads / 32}, torch::TensorOptions().dtype(torch::kInt64).device(in_u32.device()));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* inp = in_u32.data_ptr<uint32_t>();
  auto* outp = out.data_ptr<float>();
  auto* cycp = reinterpret_cast<uint64_t*>(cyc.data_ptr<int64_t>());

  if (kind == 0) {
    if (dist == 1) mma_dist_k<1, 0><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 2) mma_dist_k<2, 0><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 4) mma_dist_k<4, 0><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else throw std::runtime_error("unsupported dist");
  } else if (kind == 1) {
    if (dist == 1) mma_dist_k<1, 1><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 2) mma_dist_k<2, 1><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 4) mma_dist_k<4, 1><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else throw std::runtime_error("unsupported dist");
  }
#ifdef ENABLE_SM120A_BLOCKSCALED
  else if (kind == 2) {
    if (dist == 1) mma_dist_k<1, 2><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 2) mma_dist_k<2, 2><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 4) mma_dist_k<4, 2><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else throw std::runtime_error("unsupported dist");
  } else if (kind == 3) {
    if (dist == 1) mma_dist_k<1, 3><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 2) mma_dist_k<2, 3><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else if (dist == 4) mma_dist_k<4, 3><<<1, threads, 0, stream>>>(inp, outp, cycp, nrep);
    else throw std::runtime_error("unsupported dist");
  }
#endif
  else {
    throw std::runtime_error("unsupported kind");
  }
  ck_rt(cudaGetLastError(), "mma_dist_k");
  ck_rt(cudaDeviceSynchronize(), "sync mma_dist_k");
  py::dict res;
  res["out"] = out.cpu();
  res["cycles"] = cyc.cpu();
  return res;
}

static torch::Tensor run_ws_ring(torch::Tensor g_in, int n_tiles, bool use_setmaxnreg) {
  check_sm120_single_gpu();
  TORCH_CHECK(g_in.is_cuda() && g_in.dtype() == torch::kFloat32 && g_in.is_contiguous());
  TORCH_CHECK(n_tiles >= 1 && n_tiles <= 256 && g_in.numel() == n_tiles * 128);
  auto g_out = torch::full_like(g_in, -8192.0f);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (use_setmaxnreg) {
    ws_mbarrier_bulk_ring_k<true><<<1, 256, 0, stream>>>(g_in.data_ptr<float>(), g_out.data_ptr<float>(), n_tiles);
  } else {
    ws_mbarrier_bulk_ring_k<false><<<1, 256, 0, stream>>>(g_in.data_ptr<float>(), g_out.data_ptr<float>(), n_tiles);
  }
  ck_rt(cudaGetLastError(), "ws_mbarrier_bulk_ring_k");
  ck_rt(cudaDeviceSynchronize(), "sync ws_mbarrier_bulk_ring_k");
  return g_out;
}

static py::dict run_tma_gather4(torch::Tensor g_table, torch::Tensor row_idx) {
  check_sm120_single_gpu();
  TORCH_CHECK(g_table.is_cuda() && g_table.dtype() == torch::kUInt16 && g_table.is_contiguous() && g_table.dim() == 2);
  TORCH_CHECK(row_idx.is_cuda() && row_idx.dtype() == torch::kInt32 && row_idx.is_contiguous() && row_idx.dim() == 1);
  int nrows = static_cast<int>(g_table.size(0));
  int ncols = static_cast<int>(g_table.size(1));
  TORCH_CHECK(ncols == 64, "64 uint16 (128B) row width required");
  int n_idx = static_cast<int>(row_idx.numel());
  TORCH_CHECK(n_idx >= 4 && n_idx <= 32 && (n_idx % 4) == 0);
  int n_groups = n_idx / 4;

  CUtensorMap tm{};
  cuuint64_t dims[2] = {static_cast<cuuint64_t>(ncols), static_cast<cuuint64_t>(nrows)};
  cuuint64_t strides[1] = {static_cast<cuuint64_t>(ncols * sizeof(uint16_t))};
  cuuint32_t box[2] = {64u, 1u};
  cuuint32_t estr[2] = {1u, 1u};
  ck_drv(
      cuTensorMapEncodeTiled(
          &tm, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, g_table.data_ptr(), dims, strides, box, estr,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled(gather4 SW128)");

  auto out_rm = torch::full({n_idx, 64}, 0xBEEF, g_table.options());
  auto clk = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(g_table.device()));
  tma_gather4_sw128_k<<<1, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      tm, row_idx.data_ptr<int32_t>(), out_rm.data_ptr<uint16_t>(),
      reinterpret_cast<uint64_t*>(clk.data_ptr<int64_t>()), n_groups);
  ck_rt(cudaGetLastError(), "tma_gather4_sw128_k");
  ck_rt(cudaDeviceSynchronize(), "sync tma_gather4_sw128_k");

  py::dict res;
  res["out"] = out_rm.cpu();
  res["cycles"] = clk.cpu();
  return res;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("has_sm120a_blockscaled", &has_sm120a_blockscaled);
  m.def("run_fp8_tile_verify", &run_fp8_tile_verify);
  m.def("run_nvfp4_tile_verify", &run_nvfp4_tile_verify);
  m.def("run_mma_dist", &run_mma_dist);
  m.def("run_ws_ring", &run_ws_ring);
  m.def("run_tma_gather4", &run_tma_gather4);
}
