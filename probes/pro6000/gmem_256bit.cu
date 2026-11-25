// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>

struct alignas(32) V32 {
  uint4 a, b;
};

__device__ __forceinline__ void ld256_nc(const void* p, uint32_t (&w)[8]) {
  asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                 "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
               : "l"(p));
}

__device__ __forceinline__ void st256(void* p, const uint32_t (&w)[8]) {
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               :: "l"(p),
                  "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]),
                  "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7])
               : "memory");
}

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

// Mode 0: two 128-bit accesses per thread (same 32B/thread ownership control) + scalar tail
__global__ void copy_2x128_k(const float* a, float* b, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int q8 = n / 8;
  if (t < q8) {
    size_t off = static_cast<size_t>(t) * 8;
    uint4 v0 = *reinterpret_cast<const uint4*>(a + off);
    uint4 v1 = *reinterpret_cast<const uint4*>(a + off + 4);
    *reinterpret_cast<uint4*>(b + off) = v0;
    *reinterpret_cast<uint4*>(b + off + 4) = v1;
  }
  int rem = n & 7;
  if (t < rem) b[q8 * 8 + t] = a[q8 * 8 + t];
}

// Mode 1: inline PTX ld.global.nc.v8.b32 / st.global.v8.b32 + scalar tail
__global__ void copy_ptx256_nc_k(const float* a, float* b, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int q8 = n / 8;
  if (t < q8) {
    size_t off = static_cast<size_t>(t) * 8;
    uint32_t w[8];
    ld256_nc(a + off, w);
    st256(b + off, w);
  }
  int rem = n & 7;
  if (t < rem) b[q8 * 8 + t] = a[q8 * 8 + t];
}

// Mode 2: inline PTX ld.global.nc.L1::no_allocate.v8.b32 / st.global.L1::evict_first.v8.b32 + scalar tail
__global__ void copy_ptx256_na_ef_k(const float* a, float* b, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int q8 = n / 8;
  if (t < q8) {
    size_t off = static_cast<size_t>(t) * 8;
    uint32_t w[8];
    ld256_na(a + off, w);
    st256_ef(b + off, w);
  }
  int rem = n & 7;
  if (t < rem) b[q8 * 8 + t] = a[q8 * 8 + t];
}

// Mode 3: C++ alignas(32) struct V32 + scalar tail
__global__ void copy_align32_struct_k(const float* a, float* b, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int q8 = n / 8;
  if (t < q8) {
    size_t off = static_cast<size_t>(t) * 8;
    V32 v = *reinterpret_cast<const V32*>(a + off);
    *reinterpret_cast<V32*>(b + off) = v;
  }
  int rem = n & 7;
  if (t < rem) b[q8 * 8 + t] = a[q8 * 8 + t];
}

// Mode 4: CUDA 13 ulonglong4_32a + scalar tail
__global__ void copy_ulonglong4_32a_k(const float* a, float* b, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  int q8 = n / 8;
  if (t < q8) {
    size_t off = static_cast<size_t>(t) * 8;
    ulonglong4_32a v = *reinterpret_cast<const ulonglong4_32a*>(a + off);
    *reinterpret_cast<ulonglong4_32a*>(b + off) = v;
  }
  int rem = n & 7;
  if (t < rem) b[q8 * 8 + t] = a[q8 * 8 + t];
}

// Mode 5: guarded 256-bit (32B aligned -> PTX 256-bit, 16B-only aligned -> 2x128-bit, else scalar)
__global__ void copy_guarded_256_k(const float* a, float* b, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  uintptr_t mask = reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b);
  if ((mask & 31) == 0) {
    int q8 = n / 8;
    if (t < q8) {
      size_t off = static_cast<size_t>(t) * 8;
      uint32_t w[8];
      ld256_nc(a + off, w);
      st256(b + off, w);
    }
    int rem = n & 7;
    if (t < rem) b[q8 * 8 + t] = a[q8 * 8 + t];
  } else if ((mask & 15) == 0) {
    int q4 = n / 4;
    if (t < q4) reinterpret_cast<uint4*>(b)[t] = reinterpret_cast<const uint4*>(a)[t];
    int rem = n & 3;
    if (t < rem) b[q4 * 4 + t] = a[q4 * 4 + t];
  } else {
    for (int i = t; i < n; i += blockDim.x * gridDim.x) b[i] = a[i];
  }
}

void copy_mode(torch::Tensor a, torch::Tensor b, int mode) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.device() == b.device(), "same CUDA device required");
  TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "float32");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && a.numel() == b.numel(), "contiguous same size");
  TORCH_CHECK(a.numel() > 0 && a.numel() <= 14680064, "size budget <= 56MiB per tensor");
  TORCH_CHECK(mode >= 0 && mode <= 5, "mode 0..5");
  auto x = a.data_ptr<float>();
  auto y = b.data_ptr<float>();
  if (mode <= 4) {
    TORCH_CHECK(((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 31) == 0,
                "32B alignment required for direct 256-bit / 2x128-bit modes");
  }
  int n = static_cast<int>(a.numel());
  int threads_needed = (n / 8) > (n & 7) ? (n / 8) : (n & 7);
  if (mode == 5 && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & 31) != 0) {
    threads_needed = (n + 3) / 4 > 8 ? (n + 3) / 4 : 8;
  }
  int blocks = (threads_needed + 255) / 256;
  if (blocks < 1) blocks = 1;
  auto stream = c10::cuda::getCurrentCUDAStream(a.get_device());
  switch (mode) {
    case 0: copy_2x128_k<<<blocks, 256, 0, stream>>>(x, y, n); break;
    case 1: copy_ptx256_nc_k<<<blocks, 256, 0, stream>>>(x, y, n); break;
    case 2: copy_ptx256_na_ef_k<<<blocks, 256, 0, stream>>>(x, y, n); break;
    case 3: copy_align32_struct_k<<<blocks, 256, 0, stream>>>(x, y, n); break;
    case 4: copy_ulonglong4_32a_k<<<blocks, 256, 0, stream>>>(x, y, n); break;
    case 5: copy_guarded_256_k<<<blocks, 256, 0, stream>>>(x, y, n); break;
  }
  auto e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("copy_mode", &copy_mode);
}
