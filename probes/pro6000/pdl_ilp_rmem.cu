// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

static inline void ck(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(e));
  }
}

__device__ __forceinline__ uint64_t read_globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// ============================================================================
// Part 1: PDL (griddepcontrol.launch_dependents / griddepcontrol.wait)
// ============================================================================
// kTriggerMode:
//   0 = plain (no griddepcontrol in A)
//   1 = trigger at end of A (after all global writes)
//   2 = trigger early in A (before A's tail writes / optional spin)
template <int kTriggerMode>
__global__ void __launch_bounds__(128) pdl_producer_k(
    const float* __restrict__ in,
    float* __restrict__ mid,
    uint64_t* __restrict__ ts_a_end,
    int elems_per_thread,
    int spin_cycles) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int base = (bid * 128 + tid) * elems_per_thread;

  // First half of writes
  int half = elems_per_thread / 2;
  for (int i = 0; i < half; ++i) {
    float v = in[base + i];
    v = v * 1.25f + 3.0f;
    mid[base + i] = v;
  }

  if constexpr (kTriggerMode == 2) {
    asm volatile("griddepcontrol.launch_dependents;");
  }

  if (spin_cycles > 0) {
    uint64_t t0 = clock64();
    while ((clock64() - t0) < static_cast<uint64_t>(spin_cycles)) {
      asm volatile("" ::: "memory");
    }
  }

  // Second half of writes (deliberately after early trigger when kTriggerMode == 2)
  for (int i = half; i < elems_per_thread; ++i) {
    float v = in[base + i];
    v = v * 1.25f + 3.0f;
    mid[base + i] = v;
  }

  if constexpr (kTriggerMode == 1) {
    asm volatile("griddepcontrol.launch_dependents;");
  }

  __syncthreads();
  if (tid == 0 && ts_a_end != nullptr) {
    // Ensure global writes of this CTA are issued before recording A end timestamp
    __threadfence();
    ts_a_end[bid] = read_globaltimer();
  }
}

// kWaitMode:
//   0 = no wait (used with plain launch or negative control)
//   1 = griddepcontrol.wait at entry (after prologue timestamp)
template <int kWaitMode>
__global__ void __launch_bounds__(128) pdl_consumer_k(
    const float* __restrict__ mid,
    float* __restrict__ out,
    uint64_t* __restrict__ ts_b_pro,
    int elems_per_thread) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  if (tid == 0 && ts_b_pro != nullptr) {
    ts_b_pro[bid] = read_globaltimer();
  }
  if constexpr (kWaitMode == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const int base = (bid * 128 + tid) * elems_per_thread;
  for (int i = 0; i < elems_per_thread; ++i) {
    float v = __ldcg(mid + base + i);
    out[base + i] = v * 2.0f - 1.0f;
  }
}

void run_pdl_pair(
    torch::Tensor in,
    torch::Tensor mid,
    torch::Tensor out,
    torch::Tensor ts_a,
    torch::Tensor ts_b,
    int mode,
    int elems_per_thread,
    int spin_cycles) {
  // mode:
  //   0 = plain <<<>>> (kA<0>, kB<0>, no attr)
  //   1 = PDL end trigger + wait + attr (kA<1>, kB<1>, attr=1)
  //   2 = PDL early trigger + wait + attr (kA<2>, kB<1>, attr=1)
  //   3 = instructions present (kA<1>, kB<1>) but launched with numAttrs=0 (plain stream order)
  const int total = in.numel();
  const int threads = 128;
  const int per_cta = threads * elems_per_thread;
  TORCH_CHECK(total % per_cta == 0, "total must be divisible by per_cta");
  const int blocks = total / per_cta;

  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const float* d_in = in.data_ptr<float>();
  float* d_mid = mid.data_ptr<float>();
  float* d_out = out.data_ptr<float>();
  uint64_t* d_tsa = ts_a.numel() > 0 ? reinterpret_cast<uint64_t*>(ts_a.data_ptr<int64_t>()) : nullptr;
  uint64_t* d_tsb = ts_b.numel() > 0 ? reinterpret_cast<uint64_t*>(ts_b.data_ptr<int64_t>()) : nullptr;

  if (mode == 0) {
    pdl_producer_k<0><<<blocks, threads, 0, st>>>(d_in, d_mid, d_tsa, elems_per_thread, spin_cycles);
    pdl_consumer_k<0><<<blocks, threads, 0, st>>>(d_mid, d_out, d_tsb, elems_per_thread);
    ck(cudaGetLastError(), "pdl plain launch");
    return;
  }

  if (mode == 1 || mode == 3) {
    pdl_producer_k<1><<<blocks, threads, 0, st>>>(d_in, d_mid, d_tsa, elems_per_thread, spin_cycles);
  } else if (mode == 2) {
    pdl_producer_k<2><<<blocks, threads, 0, st>>>(d_in, d_mid, d_tsa, elems_per_thread, spin_cycles);
  } else {
    throw std::runtime_error("invalid pdl mode");
  }

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(blocks);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (mode == 3) ? 0 : 1;

  auto kernel_fn = pdl_consumer_k<1>;
  ck(
      cudaLaunchKernelEx(&cfg, kernel_fn, (const float*)d_mid, d_out, d_tsb, elems_per_thread),
      "cudaLaunchKernelEx pdl_consumer_k");
}

// ============================================================================
// Part 2: Softmax Segment ILP & Named-Barrier Handoff (softmax_segment_ilp)
// ============================================================================
// 2a: Named barrier 1 handoff between two warpgroups (256 threads):
//     kOrder = 0 -> 64 scaling FMULs written AFTER bar.arrive 1, 256
//     kOrder = 1 -> 64 scaling FMULs written BEFORE bar.arrive 1, 256
template <int kOrder>
__global__ void __launch_bounds__(256, 1) softmax_handoff_k(
    const float* __restrict__ acc_in,
    const float* __restrict__ mold,
    const float* __restrict__ mnew,
    float* __restrict__ acc_out,
    float* __restrict__ m_out,
    uint64_t* __restrict__ clk_out) {
  __shared__ float mface[128];
  const int tid = threadIdx.x;
  uint64_t t0 = clock64();
  if (tid < 128) {
    const int g = blockIdx.x * 128 + tid;
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = acc_in[g * 32 + i];
    const float mn = mnew[g];
    const float scale = ex2_approx_ftz(mold[g] - mn);
    mface[tid] = mn;
    if constexpr (kOrder == 0) {
      asm volatile("bar.arrive 1, 256;" ::: "memory");
      #pragma unroll
      for (int i = 0; i < 32; ++i) acc[i] *= scale;
    } else {
      #pragma unroll
      for (int i = 0; i < 32; ++i) acc[i] *= scale;
      asm volatile("bar.arrive 1, 256;" ::: "memory");
    }
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc_out[g * 32 + i] = acc[i];
  } else {
    asm volatile("bar.sync 1, 256;" ::: "memory");
    m_out[blockIdx.x * 128 + (tid - 128)] = mface[tid - 128];
  }
  uint64_t t1 = clock64();
  if ((tid & 31) == 0 && clk_out != nullptr) {
    clk_out[tid >> 5] = t1 - t0;
  }
}

// 2b: Running max (fmaxf -> FMNMX vs ternary -> FSETP+FSEL) & online softmax segment ILP
//     kVariant:
//       0 = ternary max (v > m ? v : m) + serial 1-chain online softmax update
//       1 = fmaxf (-> FMNMX) + serial 1-chain online softmax update
//       2 = fmaxf (-> FMNMX) + 4-way unrolled independent accumulator / MUFU.EX2 segment ILP
template <int kVariant>
__global__ void __launch_bounds__(128, 1) softmax_ilp_k(
    const float* __restrict__ in,
    float* __restrict__ out,
    uint64_t* __restrict__ clk_out,
    int iters,
    uint32_t z_zero) {
  const int tid = threadIdx.x;
  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = in[tid * 16 + i];
  }

  float m_run = -10.0f;
  float s0 = 1.0f, s1 = 1.0f, s2 = 1.0f, s3 = 1.0f;

  __syncthreads();
  uint64_t t0 = clock64();

  #pragma nounroll
  for (int it = 0; it < iters; ++it) {
    // 16-element running max
    float m = v[0];
    if constexpr (kVariant == 0) {
      #pragma unroll
      for (int i = 1; i < 16; ++i) {
        asm volatile("" : "+f"(v[i]));
        m = (v[i] > m) ? v[i] : m;
      }
    } else {
      #pragma unroll
      for (int i = 1; i < 16; ++i) {
        asm volatile("" : "+f"(v[i]));
        m = fmaxf(m, v[i]);
      }
    }

    float m_next = fmaxf(m_run, m);
    float rescale = ex2_approx_ftz(m_run - m_next);
    m_run = m_next;

    if constexpr (kVariant < 2) {
      // Serial 1-chain accumulation across 16 elements
      float s = (s0 + s1 + s2 + s3) * rescale;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        s = s + ex2_approx_ftz(v[i] - m_next);
      }
      s0 = s * 0.25f;
      s1 = s * 0.25f;
      s2 = s * 0.25f;
      s3 = s * 0.25f;
      uint32_t bits = __float_as_uint(s) & z_zero;
      v[0] = __uint_as_float(__float_as_uint(v[0]) ^ bits);
    } else {
      // 4-way independent accumulator chains overlapping MUFU.EX2 issue
      s0 *= rescale;
      s1 *= rescale;
      s2 *= rescale;
      s3 *= rescale;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float e0 = ex2_approx_ftz(v[4 * i + 0] - m_next);
        float e1 = ex2_approx_ftz(v[4 * i + 1] - m_next);
        float e2 = ex2_approx_ftz(v[4 * i + 2] - m_next);
        float e3 = ex2_approx_ftz(v[4 * i + 3] - m_next);
        s0 += e0;
        s1 += e1;
        s2 += e2;
        s3 += e3;
      }
      float s = s0 + s1 + s2 + s3;
      uint32_t bits = __float_as_uint(s) & z_zero;
      v[0] = __uint_as_float(__float_as_uint(v[0]) ^ bits);
    }
  }

  uint64_t t1 = clock64();
  out[tid * 2 + 0] = m_run;
  out[tid * 2 + 1] = s0 + s1 + s2 + s3;
  if ((tid & 31) == 0 && clk_out != nullptr) {
    clk_out[tid >> 5] = t1 - t0;
  }
}

// 2c: 16 byte flags per thread in shared memory:
//     kFlagMode = 0 -> runtime offset fs[tid*16 + rt_off + c] (16 LDS.U8)
//     kFlagMode = 1 -> provably aligned fs[tid*16 + c] (merged LDS.128)
//     kFlagMode = 2 -> explicit uint4 load + register unpack (1 LDS.128)
template <int kFlagMode>
__global__ void __launch_bounds__(128, 1) softmax_byte_flags_k(
    const uint8_t* __restrict__ flags_in,
    uint32_t* __restrict__ sum_out,
    uint64_t* __restrict__ clk_out,
    int rt_off,
    int iters) {
  __shared__ __align__(16) uint8_t fs[128 * 16 + 16];
  const int tid = threadIdx.x;
  reinterpret_cast<uint4*>(fs)[tid] = reinterpret_cast<const uint4*>(flags_in)[tid];
  if (tid == 0) {
    reinterpret_cast<uint4*>(fs)[128] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  uint32_t acc = 0;
  uint64_t t0 = clock64();
  #pragma nounroll
  for (int it = 0; it < iters; ++it) {
    int dyn = (it & rt_off);
    if constexpr (kFlagMode == 0) {
      const int base = tid * 16 + dyn;
      #pragma unroll
      for (int c = 0; c < 16; ++c) {
        acc += fs[base + c] * (c + 1);
      }
    } else if constexpr (kFlagMode == 1) {
      #pragma unroll
      for (int c = 0; c < 16; ++c) {
        acc += fs[tid * 16 + c] * (c + 1);
      }
      acc ^= static_cast<uint32_t>(dyn);
    } else {
      const uint4 q = reinterpret_cast<const uint4*>(fs)[tid];
      const uint32_t w[4] = {q.x, q.y, q.z, q.w};
      #pragma unroll
      for (int c = 0; c < 16; ++c) {
        uint32_t b = (w[c >> 2] >> (8 * (c & 3))) & 0xffu;
        acc += b * (c + 1);
      }
      acc ^= static_cast<uint32_t>(dyn);
    }
  }
  uint64_t t1 = clock64();
  sum_out[tid] = acc;
  if ((tid & 31) == 0 && clk_out != nullptr) {
    clk_out[tid >> 5] = t1 - t0;
  }
}

// ============================================================================
// Part 3: Register Array Runtime Index -> Local Frame Spill (rmem_array_runtime_index_local_frame)
// ============================================================================
struct Rec {
  int a, b, c;
};

// kMode:
//   0 = Lesion T: write at runtime slot n, read at runtime slot it -> local frame stack (STL/LDL)
//   1 = Fix K: scalar cursor, consume immediately (STACK 0, 0 STL/LDL)
//   2 = Fix U: fully unroll both write and read sides with constant indices + guard (STACK 0, 0 STL/LDL)
//   3 = Fact P: 16-element array written at constant indices, read at single runtime index (tid + u) & 15
template <int kMode>
__global__ void __launch_bounds__(128, 1) rmem_local_frame_k(
    const int* __restrict__ in,
    int* __restrict__ out,
    uint64_t* __restrict__ clk_out,
    int thr,
    int iters) {
  const int tid = threadIdx.x;
  int total_acc = 0;

  __syncthreads();
  uint64_t t0 = clock64();

  #pragma nounroll
  for (int rep = 0; rep < iters; ++rep) {
    int cur_thr = thr + (rep & 1);
    if constexpr (kMode == 0) {
      Rec tab[4];
      int n = 0;
      for (int i = 0; i < 16 && n < 4; ++i) {
        int v = in[tid * 16 + i] + (rep & 3);
        if (v > cur_thr) {
          tab[n].a = i;
          tab[n].b = v;
          tab[n].c = v ^ i;
          ++n;
        }
      }
      int acc = 0;
      for (int it = 0; it < n; ++it) {
        acc += tab[it].a * 3 + tab[it].b * 5 + tab[it].c;
      }
      total_acc += acc;
    } else if constexpr (kMode == 1) {
      int n = 0, acc = 0;
      for (int i = 0; i < 16 && n < 4; ++i) {
        int v = in[tid * 16 + i] + (rep & 3);
        if (v > cur_thr) {
          acc += i * 3 + v * 5 + (v ^ i);
          ++n;
        }
      }
      total_acc += acc;
    } else if constexpr (kMode == 2) {
      Rec tab[4] = {};
      int n = 0;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        int v = in[tid * 16 + i] + (rep & 3);
        bool take = (v > cur_thr) && (n < 4);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
          if (take && s == n) {
            tab[s].a = i;
            tab[s].b = v;
            tab[s].c = v ^ i;
          }
        }
        n += take ? 1 : 0;
      }
      int acc = 0;
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        if (s < n) {
          acc += tab[s].a * 3 + tab[s].b * 5 + tab[s].c;
        }
      }
      total_acc += acc;
    } else {
      int arr[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        arr[i] = in[tid * 16 + i] + i * 7 + (rep & 3);
      }
      int idx = (tid + rep + cur_thr) & 15;
      total_acc += arr[idx];
    }
  }

  uint64_t t1 = clock64();
  out[tid] = total_acc;
  if ((tid & 31) == 0 && clk_out != nullptr) {
    clk_out[tid >> 5] = t1 - t0;
  }
}

// ============================================================================
// Part 4: Register BF16 Widen Transient & Packed BF16x2 (rmem_bf16_widen_transient)
// ============================================================================
__device__ __forceinline__ float widen_lo_cpp(uint32_t u) {
  return __uint_as_float(u << 16);
}
__device__ __forceinline__ float widen_hi_cpp(uint32_t u) {
  return __uint_as_float(u & 0xffff0000u);
}
__device__ __forceinline__ float widen_lo_shl(uint32_t u) {
  uint32_t r;
  asm volatile("shl.b32 %0, %1, 16;" : "=r"(r) : "r"(u));
  return __uint_as_float(r);
}
__device__ __forceinline__ float widen_hi_and(uint32_t u) {
  uint32_t r;
  asm volatile("and.b32 %0, %1, 0xffff0000;" : "=r"(r) : "r"(u));
  return __uint_as_float(r);
}
__device__ __forceinline__ float widen_lo_prmt(uint32_t u) {
  uint32_t r;
  asm volatile("prmt.b32 %0, %1, %2, 0x1044;" : "=r"(r) : "r"(u), "r"(0u));
  return __uint_as_float(r);
}
__device__ __forceinline__ float widen_hi_prmt(uint32_t u) {
  uint32_t r;
  asm volatile("prmt.b32 %0, %1, %2, 0x3244;" : "=r"(r) : "r"(u), "r"(0u));
  return __uint_as_float(r);
}
__device__ __forceinline__ uint32_t pack_bf16x2_f32(float a_lo, float b_hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(b_hi), "f"(a_lo));
  return d;
}

// kWidenMode:
//   0 = naive: C++ widening at both sites, invariant w C++ widened before loop (merged + hoisted -> high REG)
//   1 = opaque: identical asm volatile (shl/and) at both sites, w widened via asm volatile at site 2 (ptxas still merges x!)
//   2 = split: site 1 uses prmt, site 2 uses shl/and, w loaded late via asm volatile ld.global (breaks ptxas merge -> lower REG)
//   3 = capped naive: naive with __launch_bounds__(128, 12) register cap -> spills to STACK (LDL/STL) instead of recomputing
template <int kWidenMode>
__global__
__launch_bounds__(128, (kWidenMode == 3) ? 12 : 4)
void rmem_bf16_widen_k(
    const uint32_t* __restrict__ x_packed,
    const uint32_t* __restrict__ w_packed,
    uint32_t* __restrict__ out_packed,
    uint64_t* __restrict__ clk_out,
    int rows) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = (blockDim.x * gridDim.x) >> 5;
  const int global_warp = (blockIdx.x * 4) + warp;

  uint32_t wr[16];
  float wf_lo[16], wf_hi[16];
  if constexpr (kWidenMode == 0 || kWidenMode == 3) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      uint32_t w = w_packed[lane * 16 + i];
      wf_lo[i] = widen_lo_cpp(w);
      wf_hi[i] = widen_hi_cpp(w);
    }
  } else if constexpr (kWidenMode == 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      wr[i] = w_packed[lane * 16 + i];
    }
  }

  uint64_t t0 = clock64();

  for (int row = global_warp; row < rows; row += nwarps) {
    const int base = row * 512 + lane * 16;
    uint32_t xr[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      xr[i] = x_packed[base + i];
    }

    // Use site 1: sum of squares -> warp butterfly reduction
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      float a, b;
      if constexpr (kWidenMode == 0 || kWidenMode == 3) {
        a = widen_lo_cpp(xr[i]);
        b = widen_hi_cpp(xr[i]);
      } else if constexpr (kWidenMode == 1) {
        a = widen_lo_shl(xr[i]);
        b = widen_hi_and(xr[i]);
      } else {
        a = widen_lo_prmt(xr[i]);
        b = widen_hi_prmt(xr[i]);
      }
      s = fmaf(a, a, s);
      s = fmaf(b, b, s);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    const float rstd = rsqrtf(s * (1.0f / 1024.0f) + 1e-5f);

    // Use site 2: re-widen x, multiply by w and rstd, pack back to bf16x2 with F2FP
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      float xa, xb, wa, wb;
      if constexpr (kWidenMode == 0 || kWidenMode == 3) {
        xa = widen_lo_cpp(xr[i]);
        xb = widen_hi_cpp(xr[i]);
        wa = wf_lo[i];
        wb = wf_hi[i];
      } else if constexpr (kWidenMode == 1) {
        xa = widen_lo_shl(xr[i]);
        xb = widen_hi_and(xr[i]);
        wa = widen_lo_shl(wr[i]);
        wb = widen_hi_and(wr[i]);
      } else {
        xa = widen_lo_shl(xr[i]);
        xb = widen_hi_and(xr[i]);
        uint32_t w_late;
        asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(w_late) : "l"(w_packed + lane * 16 + i));
        wa = widen_lo_shl(w_late);
        wb = widen_hi_and(w_late);
      }
      float ya = (xa * wa) * rstd;
      float yb = (xb * wb) * rstd;
      out_packed[base + i] = pack_bf16x2_f32(ya, yb);
    }
  }

  uint64_t t1 = clock64();
  if (blockIdx.x == 0 && (tid & 31) == 0 && clk_out != nullptr) {
    clk_out[warp] = t1 - t0;
  }
}

void run_softmax_handoff(
    torch::Tensor acc_in,
    torch::Tensor mold,
    torch::Tensor mnew,
    torch::Tensor acc_out,
    torch::Tensor m_out,
    torch::Tensor clk_out,
    int order) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int blocks = mold.numel() / 128;
  uint64_t* d_clk = reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>());
  if (order == 0) {
    softmax_handoff_k<0><<<blocks, 256, 0, st>>>(
        acc_in.data_ptr<float>(), mold.data_ptr<float>(), mnew.data_ptr<float>(),
        acc_out.data_ptr<float>(), m_out.data_ptr<float>(), d_clk);
  } else {
    softmax_handoff_k<1><<<blocks, 256, 0, st>>>(
        acc_in.data_ptr<float>(), mold.data_ptr<float>(), mnew.data_ptr<float>(),
        acc_out.data_ptr<float>(), m_out.data_ptr<float>(), d_clk);
  }
  ck(cudaGetLastError(), "softmax_handoff_k");
}

void run_softmax_ilp(
    torch::Tensor in,
    torch::Tensor out,
    torch::Tensor clk_out,
    int variant,
    int iters) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  uint64_t* d_clk = reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>());
  if (variant == 0) {
    softmax_ilp_k<0><<<1, 128, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>(), d_clk, iters, 0u);
  } else if (variant == 1) {
    softmax_ilp_k<1><<<1, 128, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>(), d_clk, iters, 0u);
  } else {
    softmax_ilp_k<2><<<1, 128, 0, st>>>(in.data_ptr<float>(), out.data_ptr<float>(), d_clk, iters, 0u);
  }
  ck(cudaGetLastError(), "softmax_ilp_k");
}

void run_softmax_flags(
    torch::Tensor flags_in,
    torch::Tensor sum_out,
    torch::Tensor clk_out,
    int mode,
    int rt_off,
    int iters) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  uint64_t* d_clk = reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>());
  const uint8_t* d_in = flags_in.data_ptr<uint8_t>();
  uint32_t* d_out = reinterpret_cast<uint32_t*>(sum_out.data_ptr<int32_t>());
  if (mode == 0) {
    softmax_byte_flags_k<0><<<1, 128, 0, st>>>(d_in, d_out, d_clk, rt_off, iters);
  } else if (mode == 1) {
    softmax_byte_flags_k<1><<<1, 128, 0, st>>>(d_in, d_out, d_clk, rt_off, iters);
  } else {
    softmax_byte_flags_k<2><<<1, 128, 0, st>>>(d_in, d_out, d_clk, rt_off, iters);
  }
  ck(cudaGetLastError(), "softmax_byte_flags_k");
}

void run_rmem_local_frame(
    torch::Tensor in,
    torch::Tensor out,
    torch::Tensor clk_out,
    int mode,
    int thr,
    int iters) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  uint64_t* d_clk = reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>());
  if (mode == 0) {
    rmem_local_frame_k<0><<<1, 128, 0, st>>>(in.data_ptr<int>(), out.data_ptr<int>(), d_clk, thr, iters);
  } else if (mode == 1) {
    rmem_local_frame_k<1><<<1, 128, 0, st>>>(in.data_ptr<int>(), out.data_ptr<int>(), d_clk, thr, iters);
  } else if (mode == 2) {
    rmem_local_frame_k<2><<<1, 128, 0, st>>>(in.data_ptr<int>(), out.data_ptr<int>(), d_clk, thr, iters);
  } else {
    rmem_local_frame_k<3><<<1, 128, 0, st>>>(in.data_ptr<int>(), out.data_ptr<int>(), d_clk, thr, iters);
  }
  ck(cudaGetLastError(), "rmem_local_frame_k");
}

void run_rmem_bf16_widen(
    torch::Tensor x_packed,
    torch::Tensor w_packed,
    torch::Tensor out_packed,
    torch::Tensor clk_out,
    int mode,
    int blocks,
    int rows) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const uint32_t* d_x = reinterpret_cast<const uint32_t*>(x_packed.data_ptr<int32_t>());
  const uint32_t* d_w = reinterpret_cast<const uint32_t*>(w_packed.data_ptr<int32_t>());
  uint32_t* d_out = reinterpret_cast<uint32_t*>(out_packed.data_ptr<int32_t>());
  uint64_t* d_clk = reinterpret_cast<uint64_t*>(clk_out.data_ptr<int64_t>());
  if (mode == 0) {
    rmem_bf16_widen_k<0><<<blocks, 128, 0, st>>>(d_x, d_w, d_out, d_clk, rows);
  } else if (mode == 1) {
    rmem_bf16_widen_k<1><<<blocks, 128, 0, st>>>(d_x, d_w, d_out, d_clk, rows);
  } else if (mode == 2) {
    rmem_bf16_widen_k<2><<<blocks, 128, 0, st>>>(d_x, d_w, d_out, d_clk, rows);
  } else {
    rmem_bf16_widen_k<3><<<blocks, 128, 0, st>>>(d_x, d_w, d_out, d_clk, rows);
  }
  ck(cudaGetLastError(), "rmem_bf16_widen_k");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_pdl_pair", &run_pdl_pair);
  m.def("run_softmax_handoff", &run_softmax_handoff);
  m.def("run_softmax_ilp", &run_softmax_ilp);
  m.def("run_softmax_flags", &run_softmax_flags);
  m.def("run_rmem_local_frame", &run_rmem_local_frame);
  m.def("run_rmem_bf16_widen", &run_rmem_bf16_widen);
}
