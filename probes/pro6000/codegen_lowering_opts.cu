// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

static void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ============================================================================
// Part 1: Dynamic shared memory addressing (smem_shared_window_lds_addressing)
// kMode=0: anti-pattern (uintptr_t rounding breaks __shared__ provenance -> LD.E / ST.E)
// kMode=1: Spelling A (32-bit smem_u32 remainder added as pointer offset -> LDS / STS)
// kMode=2: Spelling B (extern __shared__ __align__(1024) -> LDS / STS)
// kMode=3: Spelling C (inline PTX ld.shared / st.shared via 32-bit smem_u32 -> LDS / STS)
// ============================================================================
template <int kMode>
__global__ void smem_addr_gather_k(const int* g_idx, float* g_out, uint32_t* out_align_rem) {
  constexpr uint32_t ALIGN = 1024;
  constexpr uint32_t F_OFF = 1024; // 256 ints = 1024 B
  __shared__ int static_pad[37];   // 148 B static shared array to make dynamic base non-1024B-aligned unless declared

  int tid = threadIdx.x;
  if (tid < 37) static_pad[tid] = tid + 1;

  uint8_t* base = nullptr;
  uint32_t rem1024 = 0;
  if constexpr (kMode == 2) {
    extern __shared__ __align__(1024) uint8_t dyn_aligned[];
    rem1024 = smem_u32(dyn_aligned) & (ALIGN - 1);
    base = dyn_aligned;
  } else {
    extern __shared__ uint8_t dyn_raw[];
    rem1024 = smem_u32(dyn_raw) & (ALIGN - 1);
    if constexpr (kMode == 0 || kMode == 3) {
      base = reinterpret_cast<uint8_t*>(
          (reinterpret_cast<uintptr_t>(dyn_raw) + (ALIGN - 1)) & ~uintptr_t(ALIGN - 1));
    } else {
      base = dyn_raw + ((ALIGN - (smem_u32(dyn_raw) & (ALIGN - 1))) & (ALIGN - 1));
    }
  }

  int* T = reinterpret_cast<int*>(base);
  float4* F = reinterpret_cast<float4*>(base + F_OFF);
  uint32_t base_s32 = smem_u32(base);

  if constexpr (kMode < 3) {
    T[tid] = tid * 3 + 7;
    if (tid < 64) {
      F[tid] = make_float4(
          static_cast<float>(tid),
          static_cast<float>(tid + 1),
          static_cast<float>(tid + 2),
          static_cast<float>(tid + 3));
    }
  } else {
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(base_s32 + tid * 4u), "r"(tid * 3 + 7) : "memory");
    if (tid < 64) {
      float f0 = static_cast<float>(tid);
      float f1 = static_cast<float>(tid + 1);
      float f2 = static_cast<float>(tid + 2);
      float f3 = static_cast<float>(tid + 3);
      asm volatile(
          "st.shared.v4.f32 [%0], {%1, %2, %3, %4};"
          :: "r"(base_s32 + F_OFF + tid * 16u), "f"(f0), "f"(f1), "f"(f2), "f"(f3)
          : "memory");
    }
  }
  __syncthreads();

  int idx0 = g_idx[tid];
  int sum_i = static_pad[tid % 37];
  float4 fv;
  if constexpr (kMode < 3) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int pos = (idx0 + k * 19) & 255;
      sum_i += T[pos];
    }
    fv = F[tid & 63];
  } else {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int pos = (idx0 + k * 19) & 255;
      int v;
      asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(base_s32 + pos * 4u) : "memory");
      sum_i += v;
    }
    asm volatile(
        "ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(fv.x), "=f"(fv.y), "=f"(fv.z), "=f"(fv.w)
        : "r"(base_s32 + F_OFF + (tid & 63) * 16u)
        : "memory");
  }

  g_out[tid] = static_cast<float>(sum_i) + fv.x + fv.y + fv.z + fv.w;
  if (tid == 0) *out_align_rem = rem1024;
}

template <int kMode>
__global__ void smem_ptr_chase_k(int iters, int* out_val, uint64_t* out_cycles) {
  constexpr uint32_t ALIGN = 1024;
  __shared__ int static_pad[37];
  extern __shared__ uint8_t dyn_raw[];

  int tid = threadIdx.x;
  if (tid < 37) static_pad[tid] = tid;

  uint8_t* base = nullptr;
  if constexpr (kMode == 0) {
    base = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(dyn_raw) + (ALIGN - 1)) & ~uintptr_t(ALIGN - 1));
  } else {
    base = dyn_raw + ((ALIGN - (smem_u32(dyn_raw) & (ALIGN - 1))) & (ALIGN - 1));
  }
  int* ring = reinterpret_cast<int*>(base);
  for (int i = tid; i < 256; i += blockDim.x) {
    ring[i] = (i * 5 + 1) & 255;
  }
  __syncthreads();

  if (tid == 0) {
    int cur = static_pad[0];
    uint64_t t0 = clock64();
    #pragma nounroll
    for (int it = 0; it < iters; ++it) {
      #pragma unroll
      for (int h = 0; h < 8; ++h) {
        cur = ring[cur];
      }
    }
    uint64_t t1 = clock64();
    *out_val = cur;
    *out_cycles = t1 - t0;
  }
}

// ============================================================================
// Part 2: Prologue predicated zero-fill LDG vs address-clamped LDG before HMMA
// (ldg_prologue_mov_cctl)
// 8 256-bit loads (ld.global.nc.v8.b32) feeding 16 mma.sync.m16n8k16 instructions
// ============================================================================
template <int kClamp>
__global__ __launch_bounds__(256, 1) void ldg_prologue_mma_k(
    const uint32_t* __restrict__ g_buf,
    int M,
    float bias,
    float* __restrict__ g_out,
    uint64_t* __restrict__ out_cycles) {
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;
  int r0 = warp * 16 + (lane / 4);
  int r1 = r0 + 8;

  uint64_t t0 = clock64();

  uint32_t w[8][8];
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    // Load A fragments for rows r0 and r1 (w[b][0..3] holds r0/r1); B fragments are in-bounds weight rows 0..7
    int row = (b & 1) ? r1 : r0;
    if constexpr (kClamp == 0) {
      const uint32_t* ptr = g_buf + static_cast<size_t>(row) * 32 + (b >> 1) * 8;
      asm("{\n\t"
          ".reg .pred p;\n\t"
          "setp.lt.s32 p, %8, %9;\n\t"
          "mov.b32 %0, 0;\n\tmov.b32 %1, 0;\n\tmov.b32 %2, 0;\n\tmov.b32 %3, 0;\n\t"
          "mov.b32 %4, 0;\n\tmov.b32 %5, 0;\n\tmov.b32 %6, 0;\n\tmov.b32 %7, 0;\n\t"
          "@p ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%10];\n\t"
          "}"
          : "=r"(w[b][0]), "=r"(w[b][1]), "=r"(w[b][2]), "=r"(w[b][3]),
            "=r"(w[b][4]), "=r"(w[b][5]), "=r"(w[b][6]), "=r"(w[b][7])
          : "r"(row), "r"(M), "l"(ptr));
    } else {
      int rc = row - (row >= M) * (row - (M - 1));
      const uint32_t* ptr = g_buf + static_cast<size_t>(rc) * 32 + (b >> 1) * 8;
      asm("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
          : "=r"(w[b][0]), "=r"(w[b][1]), "=r"(w[b][2]), "=r"(w[b][3]),
            "=r"(w[b][4]), "=r"(w[b][5]), "=r"(w[b][6]), "=r"(w[b][7])
          : "l"(ptr));
    }
  }

  // B operand comes from always-in-bounds weight rows, so out-of-bounds A rows only affect their own output rows
  uint32_t b0 = 0x38003800u, b1 = 0x38003800u;
  float acc0 = bias, acc1 = bias, acc2 = bias, acc3 = bias;
  #pragma unroll
  for (int b = 0; b < 4; ++b) {
    // w[2*b] has row r0 (for a0, a2), w[2*b+1] has row r1 (for a1, a3)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%10, %11, %12, %13}, {%8, %9}, {%0, %1, %2, %3};\n\t"
        : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
        : "r"(w[2*b][0]), "r"(w[2*b+1][0]), "r"(w[2*b][1]), "r"(w[2*b+1][1]),
          "r"(b0), "r"(b1),
          "r"(w[2*b][2]), "r"(w[2*b+1][2]), "r"(w[2*b][3]), "r"(w[2*b+1][3]));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%10, %11, %12, %13}, {%8, %9}, {%0, %1, %2, %3};\n\t"
        : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
        : "r"(w[2*b][4]), "r"(w[2*b+1][4]), "r"(w[2*b][5]), "r"(w[2*b+1][5]),
          "r"(b0), "r"(b1),
          "r"(w[2*b][6]), "r"(w[2*b+1][6]), "r"(w[2*b][7]), "r"(w[2*b+1][7]));
  }

  uint64_t t1 = clock64();

  // Store guard: only in-bounds output rows write out
  if (r0 < M) {
    g_out[tid * 4 + 0] = acc0;
    g_out[tid * 4 + 1] = acc1;
  }
  if (r1 < M) {
    g_out[tid * 4 + 2] = acc2;
    g_out[tid * 4 + 3] = acc3;
  }
  if (lane == 0) out_cycles[warp] = t1 - t0;
}

// ============================================================================
// Part 3: Branch-free select mask (branch_free_select_mask)
// kForm=0: C++ ternary (b ? x : park) -> ISETP + FSEL
// kForm=1: Inline PTX setp.ne.u32 + selp.f32 -> ISETP + FSEL
// kForm=2: Bitmask LOP3 / integer mask (b ? x : park via integer bit select)
// kForm=3: Float multiply-add anti-pattern ((float)b * x + (1 - (float)b) * park) -> I2FP + FADD + FMUL + FFMA
// Downstream: kDown=0 (FFMA bound), kDown=1 (FMNMX ALU bound)
// ============================================================================
template <int kForm, int kDown>
__global__ void select_mask_k(
    int iters,
    uint32_t packed_mask,
    float park,
    float* __restrict__ out_val,
    uint64_t* __restrict__ out_cycles) {
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;

  float x[16];
  #pragma unroll
  for (int c = 0; c < 16; ++c) {
    x[c] = static_cast<float>((lane + c) % 7 - 3) * 0.25f;
  }

  uint64_t t0 = clock64();
  #pragma nounroll
  for (int it = 0; it < iters; ++it) {
    uint32_t mword = packed_mask ^ static_cast<uint32_t>(it & 1);
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
      uint32_t b = __byte_perm(mword, 0u, static_cast<uint32_t>(c & 3)) & 1u;
      float y;
      if constexpr (kForm == 0) {
        y = b ? x[c] : park;
      } else if constexpr (kForm == 1) {
        asm("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\tselp.f32 %0, %2, %3, p;\n\t}"
            : "=f"(y) : "r"(b), "f"(x[c]), "f"(park));
      } else if constexpr (kForm == 2) {
        uint32_t xb = __float_as_uint(x[c]);
        uint32_t pb = __float_as_uint(park);
        uint32_t mask = 0u - b;
        uint32_t yb = (xb & mask) | (pb & ~mask);
        y = __uint_as_float(yb);
      } else {
        float f = static_cast<float>(b);
        y = fmaf(x[c], f, (1.0f - f) * park);
      }

      if constexpr (kDown == 0) {
        // FMA-pipe downstream
        x[c] = fmaf(y, 0.5f, 0.125f);
        x[c] = fmaf(x[c], 0.5f, 0.25f);
      } else {
        // ALU-pipe FMNMX downstream
        x[c] = fmaxf(fminf(y, 4.0f), -4.0f);
      }
    }
  }
  uint64_t t1 = clock64();

  float sum = 0.f;
  #pragma unroll
  for (int c = 0; c < 16; ++c) sum += x[c];
  out_val[tid] = sum;
  if (lane == 0) out_cycles[warp] = t1 - t0;
}

static pybind11::dict run_smem_addr(int mode, const std::vector<int>& idx) {
  if (idx.size() != 256) throw std::runtime_error("idx must be 256 ints");
  int* d_idx = nullptr;
  float* d_out = nullptr;
  uint32_t* d_rem = nullptr;
  std::vector<float> h_out(256, 0.f);
  uint32_t h_rem = 9999;
  size_t dyn_bytes = 4096;
  try {
    ck(cudaMalloc(&d_idx, 256 * sizeof(int)));
    ck(cudaMalloc(&d_out, 256 * sizeof(float)));
    ck(cudaMalloc(&d_rem, sizeof(uint32_t)));
    ck(cudaMemcpy(d_idx, idx.data(), 256 * sizeof(int), cudaMemcpyHostToDevice));
    if (mode == 0) smem_addr_gather_k<0><<<1, 256, dyn_bytes>>>(d_idx, d_out, d_rem);
    else if (mode == 1) smem_addr_gather_k<1><<<1, 256, dyn_bytes>>>(d_idx, d_out, d_rem);
    else if (mode == 2) smem_addr_gather_k<2><<<1, 256, dyn_bytes>>>(d_idx, d_out, d_rem);
    else smem_addr_gather_k<3><<<1, 256, dyn_bytes>>>(d_idx, d_out, d_rem);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_out.data(), d_out, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&h_rem, d_rem, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_rem));
    ck(cudaFree(d_out));
    ck(cudaFree(d_idx));
  } catch (...) {
    if (d_rem) cudaFree(d_rem);
    if (d_out) cudaFree(d_out);
    if (d_idx) cudaFree(d_idx);
    throw;
  }
  pybind11::dict res;
  res["out"] = h_out;
  res["rem1024"] = h_rem;
  return res;
}

static pybind11::dict run_ptr_chase(int mode, int iters) {
  int* d_val = nullptr;
  uint64_t* d_cyc = nullptr;
  int h_val = 0;
  uint64_t h_cyc = 0;
  size_t dyn_bytes = 4096;
  try {
    ck(cudaMalloc(&d_val, sizeof(int)));
    ck(cudaMalloc(&d_cyc, sizeof(uint64_t)));
    if (mode == 0) smem_ptr_chase_k<0><<<1, 256, dyn_bytes>>>(iters, d_val, d_cyc);
    else smem_ptr_chase_k<1><<<1, 256, dyn_bytes>>>(iters, d_val, d_cyc);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(&h_val, d_val, sizeof(int), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(&h_cyc, d_cyc, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_cyc));
    ck(cudaFree(d_val));
  } catch (...) {
    if (d_cyc) cudaFree(d_cyc);
    if (d_val) cudaFree(d_val);
    throw;
  }
  pybind11::dict res;
  res["val"] = h_val;
  res["cycles"] = h_cyc;
  return res;
}

static pybind11::dict run_ldg_prologue(int clamp_mode, const std::vector<uint32_t>& buf, int M, float bias) {
  uint32_t* d_buf = nullptr;
  float* d_out = nullptr;
  uint64_t* d_cyc = nullptr;
  std::vector<float> h_out(256 * 4, -999.0f);
  std::vector<uint64_t> h_cyc(8, 0);
  try {
    ck(cudaMalloc(&d_buf, buf.size() * sizeof(uint32_t)));
    ck(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
    ck(cudaMalloc(&d_cyc, 8 * sizeof(uint64_t)));
    ck(cudaMemcpy(d_buf, buf.data(), buf.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_out, h_out.data(), h_out.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (clamp_mode == 0) ldg_prologue_mma_k<0><<<1, 256>>>(d_buf, M, bias, d_out, d_cyc);
    else ldg_prologue_mma_k<1><<<1, 256>>>(d_buf, M, bias, d_out, d_cyc);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_cyc.data(), d_cyc, 8 * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_cyc));
    ck(cudaFree(d_out));
    ck(cudaFree(d_buf));
  } catch (...) {
    if (d_cyc) cudaFree(d_cyc);
    if (d_out) cudaFree(d_out);
    if (d_buf) cudaFree(d_buf);
    throw;
  }
  pybind11::dict res;
  res["out"] = h_out;
  res["cycles"] = h_cyc;
  return res;
}

static pybind11::dict run_select_mask(int form, int down, int threads, int iters, uint32_t packed_mask, float park) {
  int warps = threads / 32;
  float* d_val = nullptr;
  uint64_t* d_cyc = nullptr;
  std::vector<float> h_val(threads, 0.f);
  std::vector<uint64_t> h_cyc(warps, 0);
  try {
    ck(cudaMalloc(&d_val, threads * sizeof(float)));
    ck(cudaMalloc(&d_cyc, warps * sizeof(uint64_t)));
    if (down == 0) {
      if (form == 0) select_mask_k<0, 0><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
      else if (form == 1) select_mask_k<1, 0><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
      else if (form == 2) select_mask_k<2, 0><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
      else select_mask_k<3, 0><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
    } else {
      if (form == 0) select_mask_k<0, 1><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
      else if (form == 1) select_mask_k<1, 1><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
      else if (form == 2) select_mask_k<2, 1><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
      else select_mask_k<3, 1><<<1, threads>>>(iters, packed_mask, park, d_val, d_cyc);
    }
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_val.data(), d_val, threads * sizeof(float), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_cyc.data(), d_cyc, warps * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_cyc));
    ck(cudaFree(d_val));
  } catch (...) {
    if (d_cyc) cudaFree(d_cyc);
    if (d_val) cudaFree(d_val);
    throw;
  }
  pybind11::dict res;
  res["val"] = h_val;
  res["cycles"] = h_cyc;
  return res;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_smem_addr", &run_smem_addr);
  m.def("run_ptr_chase", &run_ptr_chase);
  m.def("run_ldg_prologue", &run_ldg_prologue);
  m.def("run_select_mask", &run_select_mask);
}
