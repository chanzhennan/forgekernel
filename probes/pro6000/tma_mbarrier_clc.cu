// fk-cuda-cflags: -arch=sm_120 -lineinfo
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

// ============================================================================
// Part 1A: TMA 2D Tiled Load/Store (__grid_constant__ vs gmem descriptor,
//          .shared::cta vs .shared::cluster, SW128 swizzle round-trip)
// ============================================================================
// Box: 64 x 16 uint16_t = 128 B row x 16 rows = 2048 B per tile (SW128 compatible)
// kScope:
//   0 = __grid_constant__ CUtensorMap + .shared::cta load + .shared::cta store
//   1 = __grid_constant__ CUtensorMap + .shared::cluster load + .shared::cta store
//   2 = gmem CUtensorMap* + fence.proxy.tensormap::generic.acquire.gpu + .shared::cta load
template <int kScope>
__global__ void __launch_bounds__(128, 1) tma_2d_roundtrip_k(
    const __grid_constant__ CUtensorMap tm_in,
    const __grid_constant__ CUtensorMap tm_out,
    const CUtensorMap* __restrict__ tm_gmem_in,
    uint16_t* __restrict__ linear_dump,
    uint64_t* __restrict__ clk_out,
    int tiles_x,
    int tiles_y) {
  __shared__ __align__(128) uint16_t smem_box[16 * 64];
  __shared__ __align__(8) uint64_t bar;

  const int tid = threadIdx.x;
  const uint32_t bar_a = smem_u32(&bar);
  const uint32_t box_a = smem_u32(smem_box);

  const uint64_t tmap_in = (kScope == 2)
      ? reinterpret_cast<uint64_t>(tm_gmem_in)
      : reinterpret_cast<uint64_t>(&tm_in);
  const uint64_t tmap_out = reinterpret_cast<uint64_t>(&tm_out);

  if (tid == 0) {
    mbar_init(bar_a, 1);
    if constexpr (kScope == 2) {
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" :: "l"(tmap_in) : "memory");
    } else {
      asm volatile("prefetch.tensormap [%0];" :: "l"(tmap_in) : "memory");
    }
    asm volatile("prefetch.tensormap [%0];" :: "l"(tmap_out) : "memory");
  }
  __syncthreads();

  uint32_t phase = 0;
  uint64_t t0 = clock64();

  for (int ty = 0; ty < tiles_y; ++ty) {
    for (int tx = 0; tx < tiles_x; ++tx) {
      const int c0 = tx * 64;
      const int c1 = ty * 16;
      if (tid == 0) {
        mbar_arrive_expect_tx(bar_a, 2048);
        if constexpr (kScope == 1) {
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
              "[%0], [%1, {%2, %3}], [%4];"
              :: "r"(box_a), "l"(tmap_in), "r"(c0), "r"(c1), "r"(bar_a) : "memory");
        } else {
          asm volatile(
              "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
              "[%0], [%1, {%2, %3}], [%4];"
              :: "r"(box_a), "l"(tmap_in), "r"(c0), "r"(c1), "r"(bar_a) : "memory");
        }
      }
      mbar_wait(bar_a, phase);
      phase ^= 1u;
      __syncthreads();

      // Record raw swizzled smem layout for the first tile (tx=0, ty=0) and add +1 to every element in-place
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        uint16_t v = smem_box[idx];
        if (tx == 0 && ty == 0 && linear_dump != nullptr) {
          linear_dump[idx] = v;
        }
        smem_box[idx] = static_cast<uint16_t>(v + 1u);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();

      if (tid == 0) {
        asm volatile(
            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
            "[%0, {%1, %2}], [%3];"
            :: "l"(tmap_out), "r"(c0), "r"(c1), "r"(box_a) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      __syncthreads();
    }
  }

  uint64_t t1 = clock64();
  if (tid == 0 && clk_out != nullptr) {
    clk_out[0] = t1 - t0;
  }
}

// ============================================================================
// Part 1B: TMA 3D Flat Restage Box Rank (2048 uint16 run split as (256, 8, 1))
// ============================================================================
__global__ void __launch_bounds__(128, 1) tma_3d_flat_restage_k(
    const __grid_constant__ CUtensorMap tm_3d,
    uint16_t* __restrict__ out,
    int c0_seg,
    int c1_blk) {
  __shared__ __align__(128) uint16_t smem_run[2048];
  __shared__ __align__(8) uint64_t bar;

  const int tid = threadIdx.x;
  const uint32_t bar_a = smem_u32(&bar);
  const uint32_t run_a = smem_u32(smem_run);
  const uint64_t tmap = reinterpret_cast<uint64_t>(&tm_3d);

  if (tid == 0) {
    mbar_init(bar_a, 1);
    mbar_arrive_expect_tx(bar_a, 4096);
    int coord1 = c0_seg * 8;
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {0, %2, %3}], [%4];"
        :: "r"(run_a), "l"(tmap), "r"(coord1), "r"(c1_blk), "r"(bar_a) : "memory");
  }
  __syncthreads();
  mbar_wait(bar_a, 0);

  for (int i = tid; i < 2048; i += 128) {
    out[i] = smem_run[i];
  }
}

// ============================================================================
// Part 2: mbarrier S-slot Ring Loop (S=3 non-pow2 vs S=4 pow2;
//         modulo k%S vs running counter vs round-unrolled const addr vs full unroll)
// ============================================================================
__device__ __forceinline__ void bulk_1d_cta(uint32_t dst_smem, const void* src_gmem, uint32_t bytes, uint32_t bar_smem) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :: "r"(dst_smem), "l"(src_gmem), "r"(bytes), "r"(bar_smem) : "memory");
}

__device__ __forceinline__ void ring_prod_beat(
    uint32_t slot0, uint32_t full0, uint32_t empty0,
    const int* __restrict__ src, int k, int s, uint32_t ph) {
  mbar_wait(empty0 + 8 * s, ph ^ 1u);
  const uint32_t fb = full0 + 8 * s;
  mbar_arrive_expect_tx(fb, 1024);
  bulk_1d_cta(slot0 + s * 1024, src + k * 256, 1024, fb);
}

// kShape:
//   0 = rolled (#pragma unroll 1) + modulo (s = k % S; ph = (k / S) & 1) -> IMAD.HI when S=3
//   1 = rolled (#pragma unroll 1) + running counter (if (++s == S) { s = 0; ph ^= 1u; }) -> 0 IMAD.HI
//   2 = round-unrolled by S (outer rolled by R=K/S, inner #pragma unroll by S + guarded tail -> base+imm addresses)
//   3 = fully unrolled (#pragma unroll for constant KT=24 -> 24 copy sites, constant stage & phase)
template <int S, int kShape>
__global__ void __launch_bounds__(64, 1) mbarrier_ring_shape_k(
    const int* __restrict__ src,
    long long* __restrict__ out,
    uint64_t* __restrict__ clk_out,
    int K) {
  __shared__ __align__(128) int slot[S][256];
  __shared__ __align__(8) uint64_t full[S], empty[S];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint32_t slot0 = smem_u32(&slot[0][0]);
  const uint32_t full0 = smem_u32(&full[0]);
  const uint32_t empty0 = smem_u32(&empty[0]);

  if (threadIdx.x == 0) {
    #pragma unroll
    for (int i = 0; i < S; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (warp == 0) {
    if (lane == 0) {
      uint64_t t0 = clock64();
      if constexpr (kShape == 0) {
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
          int s = k % S;
          uint32_t ph = static_cast<uint32_t>((k / S) & 1);
          ring_prod_beat(slot0, full0, empty0, src, k, s, ph);
        }
      } else if constexpr (kShape == 1) {
        int s = 0;
        uint32_t ph = 0;
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
          ring_prod_beat(slot0, full0, empty0, src, k, s, ph);
          if (++s == S) {
            s = 0;
            ph ^= 1u;
          }
        }
      } else if constexpr (kShape == 2) {
        const int R = K / S;
        const int rem = K - R * S;
        uint32_t ph = 0;
        #pragma unroll 1
        for (int r = 0; r < R; ++r) {
          #pragma unroll
          for (int s = 0; s < S; ++s) {
            ring_prod_beat(slot0, full0, empty0, src, r * S + s, s, ph);
          }
          ph ^= 1u;
        }
        #pragma unroll
        for (int s = 0; s < S - 1; ++s) {
          if (s < rem) {
            ring_prod_beat(slot0, full0, empty0, src, R * S + s, s, ph);
          }
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 24; ++k) {
          ring_prod_beat(slot0, full0, empty0, src, k, k % S, static_cast<uint32_t>((k / S) & 1));
        }
      }
      uint64_t t1 = clock64();
      if (clk_out != nullptr) {
        clk_out[0] = t1 - t0;
      }
    }
  } else {
    long long acc = 0;
    int s = 0;
    uint32_t ph = 0;
    uint64_t t0 = clock64();
    const int trip = (kShape == 3) ? 24 : K;
    #pragma unroll 1
    for (int k = 0; k < trip; ++k) {
      mbar_wait(full0 + 8 * s, ph);
      const int4* p = reinterpret_cast<const int4*>(&slot[s][0]);
      int4 a = p[lane * 2];
      int4 b = p[lane * 2 + 1];
      acc += static_cast<long long>(a.x) + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
      mbar_arrive(empty0 + 8 * s);
      if (++s == S) {
        s = 0;
        ph ^= 1u;
      }
    }
    uint64_t t1 = clock64();
    out[lane] = acc;
    if (lane == 0 && clk_out != nullptr) {
      clk_out[1] = t1 - t0;
    }
  }
}

// ============================================================================
// Part 3: Cluster Launch Control (CLC) Work Queue on SM120
// ============================================================================
__device__ __forceinline__ void clc_try_cancel(uint32_t resp_smem, uint32_t bar_smem) {
  asm volatile(
      "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];"
      :: "r"(resp_smem), "r"(bar_smem) : "memory");
}

__device__ __forceinline__ uint32_t clc_query(uint32_t resp_smem, uint32_t& canceled_cta_x) {
  uint32_t ok, cx;
  asm volatile(
      "{\n\t.reg .b128 h;\n\t.reg .pred p;\n\t"
      "ld.shared.b128 h, [%2];\n\t"
      "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, h;\n\t"
      "selp.u32 %0, 1, 0, p;\n\tmov.u32 %1, 0xffffffff;\n\t"
      "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, h;\n\t}"
      : "=r"(ok), "=r"(cx)
      : "r"(resp_smem)
      : "memory");
  canceled_cta_x = cx;
  return ok;
}

__global__ void __launch_bounds__(128) clc_work_queue_k(
    const int* __restrict__ in,
    int* __restrict__ out,
    int* __restrict__ claim_count_per_item,
    int* __restrict__ items_claimed_by_cta,
    int* __restrict__ first_wave_flag,
    uint64_t* __restrict__ clk_out,
    int spin_per_item) {
  __shared__ __align__(16) uint4 resp;
  __shared__ __align__(8) uint64_t bar;

  const int tid = threadIdx.x;
  const uint32_t resp_a = smem_u32(&resp);
  const uint32_t bar_a = smem_u32(&bar);

  if (tid == 0) {
    mbar_init(bar_a, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    first_wave_flag[blockIdx.x] = 1;
  }
  __syncthreads();

  uint32_t item = blockIdx.x;
  uint32_t phase = 0;
  int claimed = 0;
  uint64_t t0 = clock64();

  while (true) {
    if (tid == 0) {
      mbar_arrive_expect_tx(bar_a, 16);
      clc_try_cancel(resp_a, bar_a);
    }

    // Process current work item (128 ints per item)
    int idx = static_cast<int>(item) * 128 + tid;
    out[idx] = in[idx] * 3 + 7;
    if (tid == 0) {
      atomicAdd(&claim_count_per_item[item], 1);
      ++claimed;
    }

    if (spin_per_item > 0) {
      uint64_t s0 = clock64();
      while ((clock64() - s0) < static_cast<uint64_t>(spin_per_item)) {
        asm volatile("" ::: "memory");
      }
    }

    mbar_wait(bar_a, phase);
    phase ^= 1u;

    uint32_t next_x = 0xffffffffu;
    const uint32_t ok = clc_query(resp_a, next_x);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (!ok) {
      break;
    }
    item = next_x;
  }

  uint64_t t1 = clock64();
  if (tid == 0) {
    items_claimed_by_cta[blockIdx.x] = claimed;
    if (clk_out != nullptr) {
      clk_out[blockIdx.x] = t1 - t0;
    }
  }
}

// ============================================================================
// Host Drivers exposed to Python
// ============================================================================
std::vector<int> test_tma_box_limits() {
  ck_rt(cudaFree(0), "cudaFree(0) init primary context");
  void* dummy = nullptr;
  ck_rt(cudaMalloc(&dummy, 65536), "cudaMalloc dummy");
  CUtensorMap tm{};
  // Case 0: valid 2D {256, 8} uint16
  cuuint64_t dims0[2] = {256, 8};
  cuuint64_t strides0[1] = {256 * 2};
  cuuint32_t box0[2] = {256, 8};
  cuuint32_t estr0[2] = {1, 1};
  CUresult r0 = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, dummy, dims0, strides0, box0, estr0,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  // Case 1: invalid 2D {512, 1} uint16 (boxDim[0] = 512 > 256)
  cuuint64_t dims1[2] = {512, 4};
  cuuint64_t strides1[1] = {512 * 2};
  cuuint32_t box1[2] = {512, 1};
  CUresult r1 = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, dummy, dims1, strides1, box1, estr0,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  // Case 2: invalid 2D {512, 1} uint8 (512 elements = 512 B, still > 256 elements)
  CUresult r2 = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, dummy, dims1, strides1, box1, estr0,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  // Case 3: invalid SW128 inner box 128 uint16 = 256 B (> 128 B atom width)
  cuuint64_t dims3[2] = {128, 16};
  cuuint64_t strides3[1] = {128 * 2};
  cuuint32_t box3[2] = {128, 16};
  CUresult r3 = cuTensorMapEncodeTiled(
      &tm, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, dummy, dims3, strides3, box3, estr0,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  ck_rt(cudaFree(dummy), "cudaFree dummy");
  return {static_cast<int>(r0), static_cast<int>(r1), static_cast<int>(r2), static_cast<int>(r3)};
}

void run_tma_2d(
    torch::Tensor in_u16,
    torch::Tensor out_u16,
    torch::Tensor linear_dump,
    torch::Tensor clk_out,
    int scope_mode,
    int swizzle_mode) {
  ck_drv(cuInit(0), "cuInit");
  const int H = in_u16.size(0);
  const int W = in_u16.size(1);
  TORCH_CHECK(W % 64 == 0 && H % 16 == 0, "W must be multiple of 64, H multiple of 16");

  CUtensorMapSwizzle swz = (swizzle_mode == 1)
      ? CU_TENSOR_MAP_SWIZZLE_128B
      : CU_TENSOR_MAP_SWIZZLE_NONE;
  cuuint64_t dims[2] = {static_cast<cuuint64_t>(W), static_cast<cuuint64_t>(H)};
  cuuint64_t strides[1] = {static_cast<cuuint64_t>(W * sizeof(uint16_t))};
  cuuint32_t box[2] = {64, 16};
  cuuint32_t estr[2] = {1, 1};

  CUtensorMap tm_in{}, tm_out{};
  ck_drv(
      cuTensorMapEncodeTiled(
          &tm_in, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, in_u16.data_ptr(),
          dims, strides, box, estr,
          CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled in");
  ck_drv(
      cuTensorMapEncodeTiled(
          &tm_out, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, out_u16.data_ptr(),
          dims, strides, box, estr,
          CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled out");

  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  CUtensorMap* d_tm_in = nullptr;
  if (scope_mode == 2) {
    ck_rt(cudaMalloc(&d_tm_in, sizeof(CUtensorMap)), "cudaMalloc d_tm_in");
    ck_rt(cudaMemcpyAsync(d_tm_in, &tm_in, sizeof(CUtensorMap), cudaMemcpyHostToDevice, st), "memcpy d_tm_in");
  }

  uint16_t* d_dump = linear_dump.numel() > 0 ? reinterpret_cast<uint16_t*>(linear_dump.data_ptr<int16_t>()) : nullptr;
  uint64_t* d_clk = clk_out.numel() > 0 ? reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>()) : nullptr;
  int tx = W / 64;
  int ty = H / 16;

  if (scope_mode == 0) {
    tma_2d_roundtrip_k<0><<<1, 128, 0, st>>>(tm_in, tm_out, nullptr, d_dump, d_clk, tx, ty);
  } else if (scope_mode == 1) {
    tma_2d_roundtrip_k<1><<<1, 128, 0, st>>>(tm_in, tm_out, nullptr, d_dump, d_clk, tx, ty);
  } else {
    tma_2d_roundtrip_k<2><<<1, 128, 0, st>>>(tm_in, tm_out, d_tm_in, d_dump, d_clk, tx, ty);
  }
  ck_rt(cudaGetLastError(), "tma_2d_roundtrip_k");
  if (d_tm_in != nullptr) {
    ck_rt(cudaStreamSynchronize(st), "sync before free d_tm_in");
    ck_rt(cudaFree(d_tm_in), "cudaFree d_tm_in");
  }
}

void run_tma_3d_flat(
    torch::Tensor scratch_u16,
    torch::Tensor out_u16,
    int c0_seg,
    int c1_blk) {
  ck_drv(cuInit(0), "cuInit");
  constexpr int RUN = 2048, C0 = 4, C1 = 3;
  cuuint64_t dims[3] = {256, static_cast<cuuint64_t>(C0 * (RUN / 256)), static_cast<cuuint64_t>(C1)};
  cuuint64_t strides[2] = {256 * 2, static_cast<cuuint64_t>(RUN * C0 * 2)};
  cuuint32_t box[3] = {256, RUN / 256, 1};
  cuuint32_t estr[3] = {1, 1, 1};

  CUtensorMap tm_3d{};
  ck_drv(
      cuTensorMapEncodeTiled(
          &tm_3d, CU_TENSOR_MAP_DATA_TYPE_UINT16, 3, scratch_u16.data_ptr(),
          dims, strides, box, estr,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
      "cuTensorMapEncodeTiled 3d");

  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  uint16_t* d_out = reinterpret_cast<uint16_t*>(out_u16.data_ptr<int16_t>());
  tma_3d_flat_restage_k<<<1, 128, 0, st>>>(tm_3d, d_out, c0_seg, c1_blk);
  ck_rt(cudaGetLastError(), "tma_3d_flat_restage_k");
}

void run_mbarrier_ring(
    torch::Tensor src_i32,
    torch::Tensor out_i64,
    torch::Tensor clk_out,
    int S,
    int shape,
    int K) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int* d_src = src_i32.data_ptr<int>();
  long long* d_out = reinterpret_cast<long long*>(out_i64.data_ptr<int64_t>());
  uint64_t* d_clk = reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>());
  if (S == 3) {
    if (shape == 0) mbarrier_ring_shape_k<3, 0><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
    else if (shape == 1) mbarrier_ring_shape_k<3, 1><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
    else if (shape == 2) mbarrier_ring_shape_k<3, 2><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
    else mbarrier_ring_shape_k<3, 3><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
  } else if (S == 4) {
    if (shape == 0) mbarrier_ring_shape_k<4, 0><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
    else if (shape == 1) mbarrier_ring_shape_k<4, 1><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
    else if (shape == 2) mbarrier_ring_shape_k<4, 2><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
    else mbarrier_ring_shape_k<4, 3><<<1, 64, 0, st>>>(d_src, d_out, d_clk, K);
  } else {
    throw std::runtime_error("unsupported S");
  }
  ck_rt(cudaGetLastError(), "mbarrier_ring_shape_k");
}

void run_clc_queue(
    torch::Tensor in_i32,
    torch::Tensor out_i32,
    torch::Tensor claim_count,
    torch::Tensor claimed_by_cta,
    torch::Tensor first_wave_flag,
    torch::Tensor clk_out,
    int total_items,
    int dynamic_smem_bytes,
    int spin_per_item) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (dynamic_smem_bytes > 48 * 1024) {
    ck_rt(
        cudaFuncSetAttribute(
            clc_work_queue_k,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            dynamic_smem_bytes),
        "cudaFuncSetAttribute MaxDynamicSharedMemorySize");
  }
  uint64_t* d_clk = reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>());
  clc_work_queue_k<<<total_items, 128, dynamic_smem_bytes, st>>>(
      in_i32.data_ptr<int>(),
      out_i32.data_ptr<int>(),
      claim_count.data_ptr<int>(),
      claimed_by_cta.data_ptr<int>(),
      first_wave_flag.data_ptr<int>(),
      d_clk,
      spin_per_item);
  ck_rt(cudaGetLastError(), "clc_work_queue_k");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_tma_box_limits", &test_tma_box_limits);
  m.def("run_tma_2d", &run_tma_2d);
  m.def("run_tma_3d_flat", &run_tma_3d_flat);
  m.def("run_mbarrier_ring", &run_mbarrier_ring);
  m.def("run_clc_queue", &run_clc_queue);
}
