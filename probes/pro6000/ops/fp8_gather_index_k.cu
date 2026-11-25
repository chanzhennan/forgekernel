// fk-cuda-cflags: -arch=sm_120 -lineinfo
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kPageSize = 64;
constexpr int kHeadDim = 128;
constexpr int kScaleOffsetBytes = kPageSize * kHeadDim;  // 8192
constexpr int kVecsPerToken = kHeadDim / 32;             // 4 (each 256-bit = 32B)
constexpr int kScaleVecsPerPage = (kPageSize * 4) / 32;  // 8 (256B = 8 x 32B)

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

__device__ __forceinline__ void ld256_nc(const void* p, uint32_t (&w)[8]) {
  asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]),
                 "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
               : "l"(p));
}

__device__ __forceinline__ void st256_plain(void* p, const uint32_t (&w)[8]) {
  asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
               :: "l"(p),
                  "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]),
                  "r"(w[4]), "r"(w[5]), "r"(w[6]), "r"(w[7])
               : "memory");
}

template <bool kUseNaEf>
__device__ __forceinline__ void copy_32b(const void* src, void* dst) {
  uint32_t w[8];
  if constexpr (kUseNaEf) {
    ld256_na(src, w);
    st256_ef(dst, w);
  } else {
    ld256_nc(src, w);
    st256_plain(dst, w);
  }
}

// 1 CTA (256 threads) per page (64 tokens):
// - All 256 threads copy K: 64 tokens x 4 threads/token x 32B = 8192B/page via 256-bit LDG/STG.
// - Full page (tokens_in_page == 64): threads 0..7 copy 64 fp32 scales (256B) via 8 x 256-bit LDG/STG.
// - Tail page (tokens_in_page < 64): threads 0..tokens_in_page-1 copy fp32 scales safely.
template <typename IndexT, bool kUseNaEf>
__global__ void __launch_bounds__(256) gather_index_k_scale_256_k(
    const uint8_t* __restrict__ buf,
    const IndexT* __restrict__ page_indices,
    uint8_t* __restrict__ k_out,
    float* __restrict__ scale_out,
    int64_t seq_len,
    int64_t buf_stride_bytes) {
  const int64_t page_idx = static_cast<int64_t>(blockIdx.x);
  const int64_t page_token_base = page_idx * kPageSize;
  const int64_t rem = seq_len - page_token_base;
  if (rem <= 0) return;

  const int tokens_in_page = rem >= kPageSize ? kPageSize : static_cast<int>(rem);
  const int64_t page = static_cast<int64_t>(page_indices[page_idx]);
  const uint8_t* page_src = buf + page * buf_stride_bytes;

  const int tid = threadIdx.x;
  const int tok_in_page = tid >> 2;  // 0..63
  const int vec_idx = tid & 3;       // 0..3 (32B chunk within 128B head_dim)

  if (tok_in_page < tokens_in_page) {
    const uint8_t* src_k = page_src + static_cast<int64_t>(tok_in_page) * kHeadDim + vec_idx * 32;
    uint8_t* dst_k = k_out + (page_token_base + tok_in_page) * kHeadDim + vec_idx * 32;
    copy_32b<kUseNaEf>(src_k, dst_k);
  }

  const float* src_s = reinterpret_cast<const float*>(page_src + kScaleOffsetBytes);
  float* dst_s = scale_out + page_token_base;
  if (tokens_in_page == kPageSize) {
    if (tid < kScaleVecsPerPage) {
      copy_32b<kUseNaEf>(src_s + tid * 8, dst_s + tid * 8);
    }
  } else {
    if (tid < tokens_in_page) {
      dst_s[tid] = __ldg(src_s + tid);
    }
  }
}

void launch_gather(
    const torch::Tensor& buf,
    const torch::Tensor& page_indices,
    int64_t seq_len,
    torch::Tensor k_out,
    torch::Tensor scale_out,
    bool use_na_ef) {
  TORCH_CHECK(buf.is_cuda() && page_indices.is_cuda() && k_out.is_cuda() && scale_out.is_cuda(),
              "all tensors must be CUDA");
  TORCH_CHECK(buf.dtype() == torch::kUInt8, "buf must be uint8");
  TORCH_CHECK(page_indices.dtype() == torch::kInt32 || page_indices.dtype() == torch::kInt64,
              "page_indices must be int32 or int64");
  TORCH_CHECK(k_out.dtype() == torch::kUInt8, "k_out must be uint8");
  TORCH_CHECK(scale_out.dtype() == torch::kFloat32, "scale_out must be float32");
  TORCH_CHECK(buf.is_contiguous() && page_indices.is_contiguous() &&
              k_out.is_contiguous() && scale_out.is_contiguous(),
              "all tensors must be contiguous");
  TORCH_CHECK(buf.dim() == 2, "buf must be 2D [num_pages, page_bytes]");
  TORCH_CHECK(k_out.dim() == 2 && k_out.size(1) == kHeadDim, "k_out must be [>=seq_len, 128]");
  TORCH_CHECK(scale_out.dim() == 1, "scale_out must be 1D [>=seq_len]");
  TORCH_CHECK(seq_len >= 0, "seq_len must be >= 0");
  TORCH_CHECK(k_out.size(0) >= seq_len && scale_out.size(0) >= seq_len,
              "output buffers smaller than seq_len");
  const int64_t buf_stride = buf.size(1);
  TORCH_CHECK(buf_stride >= kScaleOffsetBytes + kPageSize * 4, "buf page stride too small");
  TORCH_CHECK((buf_stride & 31) == 0, "buf page stride must be 32B aligned");
  if (seq_len == 0) return;

  const int64_t num_pages_req = (seq_len + kPageSize - 1) / kPageSize;
  TORCH_CHECK(page_indices.numel() >= num_pages_req, "page_indices shorter than required pages");

  // 32B alignment check for 256-bit vector instructions
  const uintptr_t buf_addr = reinterpret_cast<uintptr_t>(buf.data_ptr<uint8_t>());
  const uintptr_t k_addr = reinterpret_cast<uintptr_t>(k_out.data_ptr<uint8_t>());
  const uintptr_t s_addr = reinterpret_cast<uintptr_t>(scale_out.data_ptr<float>());
  TORCH_CHECK(((buf_addr | k_addr | s_addr) & 31) == 0,
              "buf, k_out, scale_out base pointers must be 32B aligned");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(buf.get_device()).stream();
  const dim3 grid(static_cast<unsigned int>(num_pages_req));
  const dim3 block(256);

  if (page_indices.dtype() == torch::kInt32) {
    if (use_na_ef) {
      gather_index_k_scale_256_k<int32_t, true><<<grid, block, 0, stream>>>(
          buf.data_ptr<uint8_t>(), page_indices.data_ptr<int32_t>(),
          k_out.data_ptr<uint8_t>(), scale_out.data_ptr<float>(), seq_len, buf_stride);
    } else {
      gather_index_k_scale_256_k<int32_t, false><<<grid, block, 0, stream>>>(
          buf.data_ptr<uint8_t>(), page_indices.data_ptr<int32_t>(),
          k_out.data_ptr<uint8_t>(), scale_out.data_ptr<float>(), seq_len, buf_stride);
    }
  } else {
    if (use_na_ef) {
      gather_index_k_scale_256_k<int64_t, true><<<grid, block, 0, stream>>>(
          buf.data_ptr<uint8_t>(), page_indices.data_ptr<int64_t>(),
          k_out.data_ptr<uint8_t>(), scale_out.data_ptr<float>(), seq_len, buf_stride);
    } else {
      gather_index_k_scale_256_k<int64_t, false><<<grid, block, 0, stream>>>(
          buf.data_ptr<uint8_t>(), page_indices.data_ptr<int64_t>(),
          k_out.data_ptr<uint8_t>(), scale_out.data_ptr<float>(), seq_len, buf_stride);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

// Variant A (default): 256-bit LDG.NA + STG.EF
void gather_index_k_scale_prefix_into(
    const torch::Tensor& buf,
    const torch::Tensor& page_indices,
    int64_t seq_len,
    torch::Tensor k_out,
    torch::Tensor scale_out) {
  launch_gather(buf, page_indices, seq_len, k_out, scale_out, true);
}

// Variant B (control): 256-bit LDG.NC + plain STG (no NA/EF cache hints)
void gather_index_k_scale_prefix_into_nc(
    const torch::Tensor& buf,
    const torch::Tensor& page_indices,
    int64_t seq_len,
    torch::Tensor k_out,
    torch::Tensor scale_out) {
  launch_gather(buf, page_indices, seq_len, k_out, scale_out, false);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gather_index_k_scale_prefix_into", &gather_index_k_scale_prefix_into,
        "SM120 256-bit (NA/EF) FP8 gather_index_k_scale_prefix_into");
  m.def("gather_index_k_scale_prefix_into_nc", &gather_index_k_scale_prefix_into_nc,
        "SM120 256-bit (plain NC) FP8 gather_index_k_scale_prefix_into");
}
