// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__global__ void copy_kernel(const float* src, float* dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}
// Two guarded buffers: maximum allocation 2*(4097+2)*4 = 32792 bytes.
static std::vector<float> copy_probe(const std::vector<float>& x) {
  if (x.empty() || x.size() > 4097) throw std::runtime_error("size outside fixed budget");
  int count = 0; check(cudaGetDeviceCount(&count));
  if (count != 1) throw std::runtime_error("exactly one visible GPU required");
  check(cudaSetDevice(0));
  cudaDeviceProp p{}; check(cudaGetDeviceProperties(&p, 0));
  if (p.major != 12 || p.minor != 0) throw std::runtime_error("expected SM120");
  const int n = static_cast<int>(x.size());
  const size_t bytes = (n + 2) * sizeof(float);
  std::vector<float> input(n + 2, -8192.f), output(n + 2, -8192.f);
  for (int i = 0; i < n; ++i) input[i + 1] = x[i];
  float *a = nullptr, *b = nullptr;
  try {
    check(cudaMalloc(&a, bytes)); check(cudaMalloc(&b, bytes));
    check(cudaMemcpy(a, input.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(b, output.data(), bytes, cudaMemcpyHostToDevice));
    copy_kernel<<<(n + 255) / 256, 256>>>(a + 1, b + 1, n);
    check(cudaGetLastError()); check(cudaDeviceSynchronize());
    check(cudaMemcpy(output.data(), b, bytes, cudaMemcpyDeviceToHost));
    check(cudaFree(b)); b = nullptr; check(cudaFree(a)); a = nullptr;
  } catch (...) {
    if (b) cudaFree(b);
    if (a) cudaFree(a);
    throw;
  }
  return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("copy_probe", &copy_probe); }
