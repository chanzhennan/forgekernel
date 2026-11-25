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

__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t cvt_pk(float hi, float lo) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ uint64_t ffma2(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t d;
  asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
}

__device__ __forceinline__ uint64_t f2pk(float a, float b) {
  uint64_t r;
  asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "f"(a), "f"(b));
  return r;
}

template <bool kMu, bool kCv, bool kBf, bool kF2, bool kLat>
__global__ void __launch_bounds__(256, 1) pipe_k(
    const float* init, float* out, unsigned long long* cyc, int iters) {
  constexpr int NCH = 16;
  float x[NCH], p[NCH];
  uint32_t b[NCH];
  uint64_t v[NCH];
  int base = threadIdx.x * NCH;
#pragma unroll
  for (int i = 0; i < NCH; ++i) {
    float val = init[base + i];
    x[i] = val;
    p[i] = val;
    b[i] = cvt_pk(val, val);
    v[i] = f2pk(val, val + 0.125f);
  }
  const uint32_t kb = cvt_pk(0.5f, 0.5f), cb = cvt_pk(0.25f, 0.25f);
  const uint64_t k2 = f2pk(0.5f, 0.5f), c2 = f2pk(0.25f, 0.25f);
  __syncthreads();
  const unsigned long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
      const int j = kLat ? 0 : i;
      if (kMu) x[j] = ex2a(-x[j]);
      if (kCv) p[j] = __uint_as_float(cvt_pk(p[j], 1.0f));
      if (kBf) b[j] = hfma2(b[j], kb, cb);
      if (kF2) v[j] = ffma2(v[j], k2, c2);
    }
  }
  const unsigned long long t1 = clock64();
  if ((threadIdx.x & 31) == 0) cyc[threadIdx.x / 32] = t1 - t0;
#pragma unroll
  for (int i = 0; i < NCH; ++i) {
    float res = 0.0f;
    if (kMu) res += x[i];
    if (kCv) res += p[i];
    if (kBf) res += __uint_as_float(b[i]);
    if (kF2) {
      float lo, hi;
      asm("mov.b64 {%0, %1}, %2;" : "=f"(lo), "=f"(hi) : "l"(v[i]));
      res += lo + hi;
    }
    out[base + i] = res;
  }
}

template <bool kUseBf16>
__global__ void __launch_bounds__(256, 1) seg_k(
    const float* init, float* out, unsigned long long* cyc, int iters) {
  constexpr int NCH = 16;
  float x[NCH], p[8];
  uint32_t b[8];
  uint64_t v[8];
  int base = threadIdx.x * NCH;
#pragma unroll
  for (int i = 0; i < NCH; ++i) x[i] = init[base + i];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float val = init[base + i];
    p[i] = val;
    b[i] = cvt_pk(val, val);
    v[i] = f2pk(val, val + 0.125f);
  }
  const uint32_t kb = cvt_pk(0.5f, 0.5f), cb = cvt_pk(0.25f, 0.25f);
  const uint64_t k2 = f2pk(0.5f, 0.5f), c2 = f2pk(0.25f, 0.25f);
  __syncthreads();
  const unsigned long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      x[2 * i] = ex2a(-x[2 * i]);
      x[2 * i + 1] = ex2a(-x[2 * i + 1]);
      p[i] = __uint_as_float(cvt_pk(p[i], 1.0f));
      if (kUseBf16)
        b[i] = hfma2(b[i], kb, cb);
      else
        v[i] = ffma2(v[i], k2, c2);
    }
  }
  const unsigned long long t1 = clock64();
  if ((threadIdx.x & 31) == 0) cyc[threadIdx.x / 32] = t1 - t0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float res1 = x[2 * i] + p[i], res2 = x[2 * i + 1];
    if (kUseBf16)
      res2 += __uint_as_float(b[i]);
    else {
      float lo, hi;
      asm("mov.b64 {%0, %1}, %2;" : "=f"(lo), "=f"(hi) : "l"(v[i]));
      res2 += lo + hi;
    }
    out[base + 2 * i] = res1;
    out[base + 2 * i + 1] = res2;
  }
}

__global__ void pack_probe_k(const uint32_t* hi_bits, const uint32_t* lo_bits, uint32_t* out_bits, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float hi = __uint_as_float(hi_bits[i]);
    float lo = __uint_as_float(lo_bits[i]);
    out_bits[i] = cvt_pk(hi, lo);
  }
}

static pybind11::tuple probe_timing(int mode, int threads, int iters) {
  if (mode < 0 || mode > 14 || (threads != 128 && threads != 256) || iters < 1 || iters > 4096)
    throw std::runtime_error("budget");
  int ndev = 0;
  ck(cudaGetDeviceCount(&ndev));
  if (ndev != 1) throw std::runtime_error("one GPU required");
  cudaDeviceProp p{};
  ck(cudaGetDeviceProperties(&p, 0));
  if (p.major != 12 || p.minor != 0) throw std::runtime_error("SM120 required");

  const int n = threads * 16;
  std::vector<float> in(n), out(n, -999.0f);
  for (int i = 0; i < n; ++i) {
    in[i] = 0.0625f * static_cast<float>((i % 16) + 1);
  }
  std::vector<unsigned long long> ticks(threads / 32, 0);
  float *di = nullptr, *doo = nullptr;
  unsigned long long* dt = nullptr;
  try {
    ck(cudaMalloc(&di, n * sizeof(float)));
    ck(cudaMalloc(&doo, n * sizeof(float)));
    ck(cudaMalloc(&dt, ticks.size() * sizeof(unsigned long long)));
    ck(cudaMemcpy(di, in.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    switch (mode) {
      case 0: pipe_k<true, false, false, false, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 1: pipe_k<true, false, false, false, true><<<1, threads>>>(di, doo, dt, iters); break;
      case 2: pipe_k<false, true, false, false, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 3: pipe_k<false, true, false, false, true><<<1, threads>>>(di, doo, dt, iters); break;
      case 4: pipe_k<false, false, true, false, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 5: pipe_k<false, false, true, false, true><<<1, threads>>>(di, doo, dt, iters); break;
      case 6: pipe_k<false, false, false, true, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 7: pipe_k<false, false, false, true, true><<<1, threads>>>(di, doo, dt, iters); break;
      case 8: pipe_k<true, true, false, false, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 9: pipe_k<true, false, true, false, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 10: pipe_k<false, true, true, false, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 11: pipe_k<true, false, false, true, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 12: pipe_k<false, true, false, true, false><<<1, threads>>>(di, doo, dt, iters); break;
      case 13: seg_k<true><<<1, threads>>>(di, doo, dt, iters); break;
      case 14: seg_k<false><<<1, threads>>>(di, doo, dt, iters); break;
    }
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(out.data(), doo, n * sizeof(float), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ticks.data(), dt, ticks.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    ck(cudaFree(dt)); dt = nullptr;
    ck(cudaFree(doo)); doo = nullptr;
    ck(cudaFree(di)); di = nullptr;
  } catch (...) {
    if (di) cudaFree(di);
    if (doo) cudaFree(doo);
    if (dt) cudaFree(dt);
    throw;
  }
  return pybind11::make_tuple(out, ticks);
}

static std::vector<uint32_t> probe_pack(const std::vector<uint32_t>& hi_bits, const std::vector<uint32_t>& lo_bits) {
  if (hi_bits.empty() || hi_bits.size() != lo_bits.size() || hi_bits.size() > 1024)
    throw std::runtime_error("pack budget");
  int n = static_cast<int>(hi_bits.size());
  std::vector<uint32_t> out(n, 0);
  uint32_t *dhi = nullptr, *dlo = nullptr, *dout = nullptr;
  try {
    ck(cudaMalloc(&dhi, n * sizeof(uint32_t)));
    ck(cudaMalloc(&dlo, n * sizeof(uint32_t)));
    ck(cudaMalloc(&dout, n * sizeof(uint32_t)));
    ck(cudaMemcpy(dhi, hi_bits.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dlo, lo_bits.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    pack_probe_k<<<(n + 127) / 128, 128>>>(dhi, dlo, dout, n);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(out.data(), dout, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ck(cudaFree(dout)); dout = nullptr;
    ck(cudaFree(dlo)); dlo = nullptr;
    ck(cudaFree(dhi)); dhi = nullptr;
  } catch (...) {
    if (dhi) cudaFree(dhi);
    if (dlo) cudaFree(dlo);
    if (dout) cudaFree(dout);
    throw;
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("probe_timing", &probe_timing);
  m.def("probe_pack", &probe_pack);
}
