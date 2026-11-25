// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <cuda_fp16.h>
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

__device__ __forceinline__ uint32_t sw128(uint32_t off) {
  return off ^ (((off >> 7) & 7u) << 4);
}

__device__ __forceinline__ uint32_t sw64(uint32_t off) {
  return off ^ (((off >> 7) & 3u) << 4);
}

__device__ __forceinline__ uint32_t pack_u16x2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// 1) Bijection kernel for stmatrix.x4[.trans] and ldmatrix.x4[.trans] on SW128 vs unswizzled 16x16 uint16 tile
// Single warp (32 threads):
// - Each thread packs 4 uint32 registers in m16n8/m16n16 fragment order:
//   matrix q in 0..3: rb = q & 1 (row block +8), cb = q >> 1 (col block +8)
//   thread lane in 0..31: row_in_8 = lane / 4, col_pair_in_8 = 2 * (lane % 4)
// - Writes to shared memory (64 rows x 64 uint16, 128 B row pitch) via stmatrix.x4 or stmatrix.x4.trans
// - Reads back both raw shared memory layout and ldmatrix.x4 / ldmatrix.x4.trans registers
__global__ void stsm_ldsm_bijection_k(
    const uint16_t* in_tile, // 16 x 16 uint16
    int use_sw128,
    int st_trans,
    int ld_trans,
    uint32_t* out_ld_regs,   // 32 threads x 4 regs
    uint16_t* out_smem_tile  // 16 x 16 uint16 logical view from smem
) {
  __shared__ __align__(1024) uint8_t smem_raw[16 * 128];
  int lane = threadIdx.x & 31;
  uint32_t base = smem_u32(smem_raw);

  for (int idx = lane; idx < 16 * 64; idx += 32) {
    reinterpret_cast<uint16_t*>(smem_raw)[idx] = 0xFFFFu;
  }
  __syncwarp();

  uint32_t r_in[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    int rb = q & 1;
    int cb = q >> 1;
    int r = 8 * rb + (lane / 4);
    int c = 8 * cb + 2 * (lane % 4);
    uint16_t v0 = in_tile[r * 16 + c];
    uint16_t v1 = in_tile[r * 16 + c + 1];
    r_in[q] = pack_u16x2(v0, v1);
  }

  // Thread 8*q + j supplies address of row j of 8x8 matrix q
  int q_addr = lane / 8;
  int j_addr = lane % 8;
  int rb_a = q_addr & 1;
  int cb_a = q_addr >> 1;
  uint32_t logical_off = static_cast<uint32_t>((8 * rb_a + j_addr) * 128 + (8 * cb_a) * 2);
  uint32_t off = use_sw128 ? sw128(logical_off) : logical_off;

  if (st_trans == 0) {
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
        :: "r"(base + off), "r"(r_in[0]), "r"(r_in[1]), "r"(r_in[2]), "r"(r_in[3])
        : "memory");
  } else {
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
        :: "r"(base + off), "r"(r_in[0]), "r"(r_in[1]), "r"(r_in[2]), "r"(r_in[3])
        : "memory");
  }
  __syncwarp();

  uint32_t r_out[4] = {0, 0, 0, 0};
  if (ld_trans == 0) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r_out[0]), "=r"(r_out[1]), "=r"(r_out[2]), "=r"(r_out[3])
        : "r"(base + off));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r_out[0]), "=r"(r_out[1]), "=r"(r_out[2]), "=r"(r_out[3])
        : "r"(base + off));
  }

  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    out_ld_regs[lane * 4 + q] = r_out[q];
  }

  for (int idx = lane; idx < 256; idx += 32) {
    int r = idx / 16;
    int c_pair = (idx % 16) / 2;
    int hh = idx & 1;
    uint32_t l_off = static_cast<uint32_t>(r * 128 + c_pair * 4 + hh * 2);
    uint32_t s_off = use_sw128 ? sw128(l_off & ~15u) | (l_off & 15u) : l_off;
    out_smem_tile[idx] = *reinterpret_cast<const uint16_t*>(smem_raw + s_off);
  }
}

// 2) End-to-end C-fragment -> stmatrix.x4 -> SW128 B-face -> ldmatrix.x4.trans -> mma.sync.m16n8k16
__global__ void cfrag_stsm_to_mma_b_k(
    const half* a_rm, // 16 x 16 row-major
    const half* b_rm, // 16 x 16 row-major (passed via C-fragment shaped registers -> stmatrix.x4 -> ldmatrix.x4.trans -> mma B)
    float* d_out      // 16 x 16 row-major
) {
  __shared__ __align__(1024) uint8_t smem_a[16 * 128];
  __shared__ __align__(1024) uint8_t smem_b[16 * 128];
  int lane = threadIdx.x & 31;
  uint32_t base_a = smem_u32(smem_a);
  uint32_t base_b = smem_u32(smem_b);

  // Stage A into SW128 row-major (16x16 in left 32B of 128B pitch)
  for (int idx = lane; idx < 256; idx += 32) {
    int r = idx / 16;
    int c = idx % 16;
    uint32_t l_off = static_cast<uint32_t>(r * 128 + c * 2);
    uint32_t s_off = sw128(l_off & ~15u) | (l_off & 15u);
    *reinterpret_cast<half*>(smem_a + s_off) = a_rm[idx];
  }

  // Pack B(k, n) in m16n16 C-fragment register shape: row=k, col=n
  uint32_t b_cfrag[4];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    int kb = q & 1;
    int nb = q >> 1;
    int k = 8 * kb + (lane / 4);
    int n = 8 * nb + 2 * (lane % 4);
    uint16_t v0 = __half_as_ushort(b_rm[k * 16 + n]);
    uint16_t v1 = __half_as_ushort(b_rm[k * 16 + n + 1]);
    b_cfrag[q] = pack_u16x2(v0, v1);
  }

  int q_addr = lane / 8;
  int j_addr = lane % 8;
  int rb_a = q_addr & 1;
  int cb_a = q_addr >> 1;
  uint32_t off_sw = sw128(static_cast<uint32_t>((8 * rb_a + j_addr) * 128 + (8 * cb_a) * 2));

  // Write B C-fragment into SW128 face using stmatrix.x4
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
      :: "r"(base_b + off_sw), "r"(b_cfrag[0]), "r"(b_cfrag[1]), "r"(b_cfrag[2]), "r"(b_cfrag[3])
      : "memory");
  __syncwarp();

  // Read A with ldmatrix.x4 (non-transposed) -> m16n8k16 A fragment
  uint32_t ra[4];
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(ra[0]), "=r"(ra[1]), "=r"(ra[2]), "=r"(ra[3])
      : "r"(base_a + off_sw));

  // Read B with ldmatrix.x4.trans -> transposed into col-major m16n8k16 B fragments (rb[0..1] for N=0..7, rb[2..3] for N=8..15)
  uint32_t rb[4];
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(rb[0]), "=r"(rb[1]), "=r"(rb[2]), "=r"(rb[3])
      : "r"(base_b + off_sw));

  float d0[4] = {0.f, 0.f, 0.f, 0.f};
  float d1[4] = {0.f, 0.f, 0.f, 0.f};
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3])
      : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]), "r"(rb[0]), "r"(rb[1]));
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
      : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]), "r"(rb[2]), "r"(rb[3]));

  int r0 = lane / 4;
  int r1 = r0 + 8;
  int c0 = 2 * (lane % 4);
  d_out[r0 * 16 + c0]     = d0[0];
  d_out[r0 * 16 + c0 + 1] = d0[1];
  d_out[r1 * 16 + c0]     = d0[2];
  d_out[r1 * 16 + c0 + 1] = d0[3];
  d_out[r0 * 16 + 8 + c0]     = d1[0];
  d_out[r0 * 16 + 8 + c0 + 1] = d1[1];
  d_out[r1 * 16 + 8 + c0]     = d1[2];
  d_out[r1 * 16 + 8 + c0 + 1] = d1[3];
}

// 3) Timing & SASS kernel for stmatrix.x4 + ldmatrix.x4.trans: kSwizzle=0 (unswizzled 128B pitch -> bank conflict) vs kSwizzle=1 (SW128)
template <int kSwizzle>
__global__ void stsm_ldsm_timing_k(int iters, uint32_t* out_val, uint64_t* out_cycles) {
  __shared__ __align__(1024) uint8_t smem[8 * 16 * 128]; // 16 KiB for up to 8 warps
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;
  uint32_t wbase = smem_u32(smem + warp * 16 * 128);

  int q_addr = lane / 8;
  int j_addr = lane % 8;
  int rb_a = q_addr & 1;
  int cb_a = q_addr >> 1;
  uint32_t row_off = static_cast<uint32_t>((8 * rb_a + j_addr) * 128);
  uint32_t addrs[4];
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint32_t logical_off = row_off + static_cast<uint32_t>(s * 32 + cb_a * 16);
    addrs[s] = wbase + (kSwizzle ? sw128(logical_off) : logical_off);
  }

  uint32_t r0 = lane + 1u, r1 = lane + 2u, r2 = lane + 3u, r3 = lane + 4u;
  __syncthreads();

  uint64_t t0 = clock64();
  #pragma nounroll
  for (int it = 0; it < iters; ++it) {
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile(
          "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%4], {%0, %1, %2, %3};\n\t"
          "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n\t"
          : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3)
          : "r"(addrs[s])
          : "memory");
      r0 ^= r3;
    }
  }
  uint64_t t1 = clock64();
  if (lane == 0) {
    out_val[warp] = r0 ^ r1 ^ r2 ^ r3;
    out_cycles[warp] = t1 - t0;
  }
}

// 4) Merge face LDS.128 read map (merge_face_lds128_read_map.md):
// kMode=0: row map P=64 (256B pitch, 8-way read bank conflict)
// kMode=1: row map P=68 (272B pitch, +16B pad, conflict-free)
// kMode=2: chunk map P=64 (phase spreads across contiguous 128B row, conflict-free)
template <int kMode>
__global__ void merge_face_lds128_k(int iters, float* out_data, uint64_t* out_cycles) {
  constexpr int P = (kMode == 1) ? 68 : 64;
  __shared__ __align__(16) float face[4 * 16 * P];

  int t = threadIdx.x;
  int warp = t / 32;
  int lane = t & 31;
  float* fw = face + (warp & 3) * 16 * P;

  for (int r = 0; r < 16; ++r) {
    float a = static_cast<float>((warp & 3) * 1000 + r * 64 + 2 * lane);
    float b = a + 1.0f;
    uint32_t w_addr = smem_u32(fw + r * P + 2 * lane);
    asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(w_addr), "f"(a), "f"(b) : "memory");
  }
  __syncthreads();

  int row = (kMode == 2) ? ((t & 127) / 8) : ((t & 127) % 16);
  int ch  = (kMode == 2) ? ((t & 127) % 8) : ((t & 127) / 16);

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  uint32_t r_addrs[8];
  #pragma unroll
  for (int ww = 0; ww < 4; ++ww) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      r_addrs[ww * 2 + h] = smem_u32(face + ww * 16 * P + row * P + (ch + 8 * h) * 4);
    }
  }

  uint64_t t0 = clock64();
  #pragma nounroll
  for (int it = 0; it < iters; ++it) {
    uint32_t dyn = (acc0 > 1e30f) ? 16u : 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x0, x1, x2, x3;
      asm volatile(
          "ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
          : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3)
          : "r"(r_addrs[k] + dyn));
      acc0 += x0;
      acc1 += x1;
      acc2 += x2;
      acc3 += x3;
    }
  }
  uint64_t t1 = clock64();

  // Write back logical face contents on first 128 threads for exact byte verification
  if (t < 128) {
    for (int idx = t; idx < 4 * 16 * 64; idx += 128) {
      int w_id = idx / (16 * 64);
      int rem = idx % (16 * 64);
      int r_id = rem / 64;
      int c_id = rem % 64;
      out_data[idx] = face[w_id * 16 * P + r_id * P + c_id];
    }
  }
  if (lane == 0) {
    out_cycles[warp] = t1 - t0;
    if (acc0 == -123456.0f) out_data[0] = acc0 + acc1 + acc2 + acc3;
  }
}

// 5) SW64 row-face store width (smem_sw64_row_face_store_width.md):
// lane = row (0..31), 64B row pitch, SW64 swizzle
// kWide=0: 16 narrow st.shared.u32 writes per lane (4-way conflict)
// kWide=1: 4 wide st.shared.v4.b32 writes per lane (conflict-free, identical bytes)
template <int kWide>
__global__ void sw64_store_width_k(int iters, uint32_t* out_face, uint64_t* out_cycles) {
  __shared__ __align__(1024) uint32_t smem[8 * 512]; // 2048 B (512 words) per warp, up to 8 warps (16 KiB)
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;
  uint32_t face = smem_u32(smem + warp * 512);

  uint32_t w[16];
  #pragma unroll
  for (uint32_t j = 0; j < 16; ++j) {
    w[j] = (warp << 16) | (lane << 8) | j;
  }
  __syncthreads();

  uint64_t t0 = clock64();
  #pragma nounroll
  for (int it = 0; it < iters; ++it) {
    uint32_t tag = static_cast<uint32_t>(it);
    if constexpr (kWide == 0) {
      #pragma unroll
      for (uint32_t j = 0; j < 16; ++j) {
        uint32_t val = w[j] + tag;
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(face + sw64(lane * 64 + j * 4)), "r"(val) : "memory");
      }
    } else {
      #pragma unroll
      for (uint32_t c = 0; c < 4; ++c) {
        uint32_t v0 = w[4 * c] + tag;
        uint32_t v1 = w[4 * c + 1] + tag;
        uint32_t v2 = w[4 * c + 2] + tag;
        uint32_t v3 = w[4 * c + 3] + tag;
        asm volatile(
            "st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
            :: "r"(face + sw64(lane * 64 + c * 16)), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
            : "memory");
      }
    }
    __syncwarp();
  }
  uint64_t t1 = clock64();
  __syncthreads();

  if (tid < 128) {
    for (int idx = tid; idx < 4 * 512; idx += 128) {
      out_face[idx] = smem[idx];
    }
  }
  if (lane == 0) {
    out_cycles[warp] = t1 - t0;
  }
}

static pybind11::dict run_bijection(const std::vector<uint16_t>& in_tile, int use_sw128, int st_trans, int ld_trans) {
  if (in_tile.size() != 256) throw std::runtime_error("in_tile must be 256 uint16");
  uint16_t *d_in = nullptr, *d_smem = nullptr;
  uint32_t* d_regs = nullptr;
  std::vector<uint32_t> h_regs(128, 0);
  std::vector<uint16_t> h_smem(256, 0);
  try {
    ck(cudaMalloc(&d_in, 256 * sizeof(uint16_t)));
    ck(cudaMalloc(&d_regs, 128 * sizeof(uint32_t)));
    ck(cudaMalloc(&d_smem, 256 * sizeof(uint16_t)));
    ck(cudaMemcpy(d_in, in_tile.data(), 256 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    stsm_ldsm_bijection_k<<<1, 32>>>(d_in, use_sw128, st_trans, ld_trans, d_regs, d_smem);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_regs.data(), d_regs, 128 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_smem.data(), d_smem, 256 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_smem));
    ck(cudaFree(d_regs));
    ck(cudaFree(d_in));
  } catch (...) {
    if (d_smem) cudaFree(d_smem);
    if (d_regs) cudaFree(d_regs);
    if (d_in) cudaFree(d_in);
    throw;
  }
  pybind11::dict res;
  res["regs"] = h_regs;
  res["smem"] = h_smem;
  return res;
}

static std::vector<float> run_cfrag_stsm_mma(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != 256 || b.size() != 256) throw std::runtime_error("256 floats required");
  std::vector<half> ha(256), hb(256);
  for (int i = 0; i < 256; ++i) {
    ha[i] = __float2half(a[i]);
    hb[i] = __float2half(b[i]);
  }
  std::vector<float> h_out(256, 0.f);
  half *d_a = nullptr, *d_b = nullptr;
  float* d_out = nullptr;
  try {
    ck(cudaMalloc(&d_a, 256 * sizeof(half)));
    ck(cudaMalloc(&d_b, 256 * sizeof(half)));
    ck(cudaMalloc(&d_out, 256 * sizeof(float)));
    ck(cudaMemcpy(d_a, ha.data(), 256 * sizeof(half), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_b, hb.data(), 256 * sizeof(half), cudaMemcpyHostToDevice));
    cfrag_stsm_to_mma_b_k<<<1, 32>>>(d_a, d_b, d_out);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_out.data(), d_out, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_out));
    ck(cudaFree(d_b));
    ck(cudaFree(d_a));
  } catch (...) {
    if (d_out) cudaFree(d_out);
    if (d_b) cudaFree(d_b);
    if (d_a) cudaFree(d_a);
    throw;
  }
  return h_out;
}

static pybind11::dict run_smem_bench(int bench_kind, int mode, int threads, int iters) {
  if (threads != 128 && threads != 256) throw std::runtime_error("threads must be 128 or 256");
  int warps = threads / 32;
  uint64_t* d_cyc = nullptr;
  std::vector<uint64_t> h_cyc(warps, 0);
  pybind11::dict res;
  try {
    ck(cudaMalloc(&d_cyc, warps * sizeof(uint64_t)));
    if (bench_kind == 0) {
      uint32_t* d_val = nullptr;
      std::vector<uint32_t> h_val(warps, 0);
      ck(cudaMalloc(&d_val, warps * sizeof(uint32_t)));
      if (mode == 0) stsm_ldsm_timing_k<0><<<1, threads>>>(iters, d_val, d_cyc);
      else stsm_ldsm_timing_k<1><<<1, threads>>>(iters, d_val, d_cyc);
      ck(cudaGetLastError());
      ck(cudaDeviceSynchronize());
      ck(cudaMemcpy(h_val.data(), d_val, warps * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      ck(cudaFree(d_val));
      res["val"] = h_val;
    } else if (bench_kind == 1) {
      float* d_data = nullptr;
      std::vector<float> h_data(4096, 0.f);
      ck(cudaMalloc(&d_data, 4096 * sizeof(float)));
      if (mode == 0) merge_face_lds128_k<0><<<1, threads>>>(iters, d_data, d_cyc);
      else if (mode == 1) merge_face_lds128_k<1><<<1, threads>>>(iters, d_data, d_cyc);
      else merge_face_lds128_k<2><<<1, threads>>>(iters, d_data, d_cyc);
      ck(cudaGetLastError());
      ck(cudaDeviceSynchronize());
      ck(cudaMemcpy(h_data.data(), d_data, 4096 * sizeof(float), cudaMemcpyDeviceToHost));
      ck(cudaFree(d_data));
      res["data"] = h_data;
    } else if (bench_kind == 2) {
      uint32_t* d_face = nullptr;
      std::vector<uint32_t> h_face(2048, 0);
      ck(cudaMalloc(&d_face, 2048 * sizeof(uint32_t)));
      if (mode == 0) sw64_store_width_k<0><<<1, threads>>>(iters, d_face, d_cyc);
      else sw64_store_width_k<1><<<1, threads>>>(iters, d_face, d_cyc);
      ck(cudaGetLastError());
      ck(cudaDeviceSynchronize());
      ck(cudaMemcpy(h_face.data(), d_face, 2048 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
      ck(cudaFree(d_face));
      res["face"] = h_face;
    }
    ck(cudaMemcpy(h_cyc.data(), d_cyc, warps * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_cyc));
  } catch (...) {
    if (d_cyc) cudaFree(d_cyc);
    throw;
  }
  res["cycles"] = h_cyc;
  return res;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_bijection", &run_bijection);
  m.def("run_cfrag_stsm_mma", &run_cfrag_stsm_mma);
  m.def("run_smem_bench", &run_smem_bench);
}
