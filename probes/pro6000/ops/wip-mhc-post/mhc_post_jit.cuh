// Zero-shared-memory vectorized CUDA JIT kernel for MHC post-layer residual mix
// (hc = 4, bfloat16 activations, float32 mixing weights):
//
//   out[n, j, h] = bf16(
//       post[n, j] * float(x[n, h])
//       + sum_{i=0..3} comb[n, i, j] * float(residual[n, i, h])
//   )
//
// Note the index order on `comb`: `comb[n, i, j]` mixes input stream `i` into
// output stream `j`, matching `mhc_post_tilelang` (mhc.py:1238).
//
// Replaces the TileLang `mhc_post_tilelang` kernel which stages every chunk
// through shared memory (`gmem -> smem -> reg -> smem -> gmem`). Here each
// thread owns 16 contiguous bf16 elements (32 bytes = 1 LDG/STG.256 on SM100+
// or 2 LDG/STG.128 on pre-Blackwell), loads `x` and all 4 `residual` streams
// directly into registers, computes the 4 output streams in fp32, packs via
// `cvt.rn.bf16x2.f32`, and writes directly to `out` with 0 shared memory and
// 0 local stack spills.
//
// 2D grid `(ceil_div(H / 16, kBlockSize), N)` ensures both small-N decode and
// large-N prefill saturate all SMs.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cuda_bf16.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

inline constexpr int64_t kMhcPostHc = 4;
inline constexpr int64_t kMhcPostElemsPerThread = 16;  // 32 bytes (16 x bf16)
inline constexpr uint32_t kMhcPostBlockSize = 128;

struct MhcPostParams {
  const void* __restrict__ x;         // (N, H) bf16
  const void* __restrict__ residual;  // (N, 4, H) bf16
  const float* __restrict__ post;     // (N, 4) fp32 (or (N, 4, 1) contiguous)
  const float* __restrict__ comb;     // (N, 4, 4) fp32
  void* __restrict__ out;             // (N, 4, H) bf16
  int64_t num_tokens;
  int64_t hidden_size;
};

SGL_DEVICE void mhc_post_ld_32b(const void* ptr, uint32_t (&w)[8]) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
  asm volatile(
      "ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]), "=r"(w[4]), "=r"(w[5]), "=r"(w[6]), "=r"(w[7])
      : "l"(ptr));
#else
  const auto* p = static_cast<const uint4*>(ptr);
  const uint4 lo = __ldg(p);
  const uint4 hi = __ldg(p + 1);
  w[0] = lo.x;
  w[1] = lo.y;
  w[2] = lo.z;
  w[3] = lo.w;
  w[4] = hi.x;
  w[5] = hi.y;
  w[6] = hi.z;
  w[7] = hi.w;
#endif
}

SGL_DEVICE void mhc_post_st_32b(void* ptr, const uint32_t (&w)[8]) {
#if SGL_ARCH_BLACKWELL_OR_GREATER
  asm volatile(
      "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(ptr),
      "r"(w[0]),
      "r"(w[1]),
      "r"(w[2]),
      "r"(w[3]),
      "r"(w[4]),
      "r"(w[5]),
      "r"(w[6]),
      "r"(w[7])
      : "memory");
#else
  auto* p = static_cast<uint4*>(ptr);
  p[0] = make_uint4(w[0], w[1], w[2], w[3]);
  p[1] = make_uint4(w[4], w[5], w[6], w[7]);
#endif
}

SGL_DEVICE uint32_t mhc_post_pack_bf16x2(float lo, float hi) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(lo), "f"(hi));
  return packed;
}

SGL_DEVICE void mhc_post_unpack_bf16x2(uint32_t packed, float& lo, float& hi) {
  lo = __uint_as_float(packed << 16);
  hi = __uint_as_float(packed & 0xffff0000u);
}

template <bool kUsePDL>
__global__ void __launch_bounds__(kMhcPostBlockSize)
    mhc_post_hc4_kernel(const __grid_constant__ MhcPostParams params) {
  using namespace device;

  const int64_t n = static_cast<int64_t>(blockIdx.y);
  const int64_t h_chunk = static_cast<int64_t>(blockIdx.x) * kMhcPostBlockSize + threadIdx.x;
  const int64_t h_base = h_chunk * kMhcPostElemsPerThread;
  if (n >= params.num_tokens || h_base >= params.hidden_size) return;

  PDLWaitPrimary<kUsePDL>();

  const int64_t H = params.hidden_size;
  const int64_t row_bytes = H * static_cast<int64_t>(sizeof(__nv_bfloat16));
  const int64_t h_byte_off = h_base * static_cast<int64_t>(sizeof(__nv_bfloat16));

  // Load mixing weights for token n:
  //   p[j]    = post[n, j]
  //   a[i][j] = comb[n, i, j]  (input stream i -> output stream j)
  const float* p_ptr = params.post + n * kMhcPostHc;
  const float* c_ptr = params.comb + n * (kMhcPostHc * kMhcPostHc);

  const float4 p4 = __ldg(reinterpret_cast<const float4*>(p_ptr));
  const float p0 = p4.x, p1 = p4.y, p2 = p4.z, p3 = p4.w;

  const float4 a0 = __ldg(reinterpret_cast<const float4*>(c_ptr + 0));
  const float4 a1 = __ldg(reinterpret_cast<const float4*>(c_ptr + 4));
  const float4 a2 = __ldg(reinterpret_cast<const float4*>(c_ptr + 8));
  const float4 a3 = __ldg(reinterpret_cast<const float4*>(c_ptr + 12));

  // Load 16 bf16 (32 B) from x[n, h_base:] and each of residual[n, 0..3, h_base:]
  const void* x_src = pointer::offset(params.x, n * row_bytes + h_byte_off);
  const void* r_base = pointer::offset(params.residual, n * kMhcPostHc * row_bytes + h_byte_off);

  uint32_t xv[8], r0v[8], r1v[8], r2v[8], r3v[8];
  mhc_post_ld_32b(x_src, xv);
  mhc_post_ld_32b(r_base, r0v);
  mhc_post_ld_32b(pointer::offset(r_base, row_bytes), r1v);
  mhc_post_ld_32b(pointer::offset(r_base, 2 * row_bytes), r2v);
  mhc_post_ld_32b(pointer::offset(r_base, 3 * row_bytes), r3v);

  uint32_t o0v[8], o1v[8], o2v[8], o3v[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float x_lo, x_hi;
    float r0_lo, r0_hi, r1_lo, r1_hi, r2_lo, r2_hi, r3_lo, r3_hi;
    mhc_post_unpack_bf16x2(xv[k], x_lo, x_hi);
    mhc_post_unpack_bf16x2(r0v[k], r0_lo, r0_hi);
    mhc_post_unpack_bf16x2(r1v[k], r1_lo, r1_hi);
    mhc_post_unpack_bf16x2(r2v[k], r2_lo, r2_hi);
    mhc_post_unpack_bf16x2(r3v[k], r3_lo, r3_hi);

    // Match TileLang mhc_post_tilelang / mhc_fused_post_pre_fma_tilelang
    // exact FMA contraction order (bit-identical under nvcc --use_fast_math):
    //   acc_j = fmaf(a3[j], r3, fmaf(a2[j], r2, fmaf(a1[j], r1, fmaf(p_j, x, __fmul_rn(a0[j], r0)))))
    float y0_lo = __fmaf_rn(a3.x, r3_lo, __fmaf_rn(a2.x, r2_lo, __fmaf_rn(a1.x, r1_lo, __fmaf_rn(p0, x_lo, __fmul_rn(a0.x, r0_lo)))));
    float y0_hi = __fmaf_rn(a3.x, r3_hi, __fmaf_rn(a2.x, r2_hi, __fmaf_rn(a1.x, r1_hi, __fmaf_rn(p0, x_hi, __fmul_rn(a0.x, r0_hi)))));

    float y1_lo = __fmaf_rn(a3.y, r3_lo, __fmaf_rn(a2.y, r2_lo, __fmaf_rn(a1.y, r1_lo, __fmaf_rn(p1, x_lo, __fmul_rn(a0.y, r0_lo)))));
    float y1_hi = __fmaf_rn(a3.y, r3_hi, __fmaf_rn(a2.y, r2_hi, __fmaf_rn(a1.y, r1_hi, __fmaf_rn(p1, x_hi, __fmul_rn(a0.y, r0_hi)))));

    float y2_lo = __fmaf_rn(a3.z, r3_lo, __fmaf_rn(a2.z, r2_lo, __fmaf_rn(a1.z, r1_lo, __fmaf_rn(p2, x_lo, __fmul_rn(a0.z, r0_lo)))));
    float y2_hi = __fmaf_rn(a3.z, r3_hi, __fmaf_rn(a2.z, r2_hi, __fmaf_rn(a1.z, r1_hi, __fmaf_rn(p2, x_hi, __fmul_rn(a0.z, r0_hi)))));

    float y3_lo = __fmaf_rn(a3.w, r3_lo, __fmaf_rn(a2.w, r2_lo, __fmaf_rn(a1.w, r1_lo, __fmaf_rn(p3, x_lo, __fmul_rn(a0.w, r0_lo)))));
    float y3_hi = __fmaf_rn(a3.w, r3_hi, __fmaf_rn(a2.w, r2_hi, __fmaf_rn(a1.w, r1_hi, __fmaf_rn(p3, x_hi, __fmul_rn(a0.w, r0_hi)))));

    o0v[k] = mhc_post_pack_bf16x2(y0_lo, y0_hi);
    o1v[k] = mhc_post_pack_bf16x2(y1_lo, y1_hi);
    o2v[k] = mhc_post_pack_bf16x2(y2_lo, y2_hi);
    o3v[k] = mhc_post_pack_bf16x2(y3_lo, y3_hi);
  }

  void* o_base = pointer::offset(params.out, n * kMhcPostHc * row_bytes + h_byte_off);
  mhc_post_st_32b(o_base, o0v);
  mhc_post_st_32b(pointer::offset(o_base, row_bytes), o1v);
  mhc_post_st_32b(pointer::offset(o_base, 2 * row_bytes), o2v);
  mhc_post_st_32b(pointer::offset(o_base, 3 * row_bytes), o3v);

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct MhcPostKernel {
  static constexpr auto kernel = mhc_post_hc4_kernel<kUsePDL>;

  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView out) {
    using namespace host;

    auto N = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({N, H})  // x
        .with_strides({H, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(x);
    const int64_t hidden_size = H.unwrap();
    TensorMatcher({N, kMhcPostHc, hidden_size})  // residual
        .with_strides({kMhcPostHc * hidden_size, hidden_size, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(residual);
    TensorMatcher({N, kMhcPostHc})  // post
        .with_strides({kMhcPostHc, 1})
        .with_dtype<float>()
        .with_device(device_)
        .verify(post);
    TensorMatcher({N, kMhcPostHc, kMhcPostHc})  // comb
        .with_strides({kMhcPostHc * kMhcPostHc, kMhcPostHc, 1})
        .with_dtype<float>()
        .with_device(device_)
        .verify(comb);
    TensorMatcher({N, kMhcPostHc, hidden_size})  // out
        .with_strides({kMhcPostHc * hidden_size, hidden_size, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .verify(out);

    const int64_t num_tokens = N.unwrap();
    if (num_tokens == 0 || hidden_size == 0) return;

    RuntimeCheck(
        hidden_size % kMhcPostElemsPerThread == 0,
        "hidden_size must be a multiple of 16 for mhc_post JIT, got ",
        hidden_size);

    constexpr auto kAlignBytes = static_cast<uintptr_t>(device::kMaxVecBytes);
    const auto aligned_vec = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % kAlignBytes == 0; };
    const auto aligned_16 = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
    RuntimeCheck(
        aligned_vec(x.data_ptr()) && aligned_vec(residual.data_ptr()) && aligned_vec(out.data_ptr()),
        "x, residual, and out must be aligned to ",
        kAlignBytes,
        " bytes");
    RuntimeCheck(
        aligned_16(post.data_ptr()) && aligned_16(comb.data_ptr()),
        "post and comb must be 16-byte aligned");

    const auto params = MhcPostParams{
        .x = x.data_ptr(),
        .residual = residual.data_ptr(),
        .post = static_cast<const float*>(post.data_ptr()),
        .comb = static_cast<const float*>(comb.data_ptr()),
        .out = out.data_ptr(),
        .num_tokens = num_tokens,
        .hidden_size = hidden_size,
    };

    const uint32_t grid_x = static_cast<uint32_t>(div_ceil(hidden_size / kMhcPostElemsPerThread, kMhcPostBlockSize));
    const uint32_t grid_y = static_cast<uint32_t>(num_tokens);
    LaunchKernel(dim3(grid_x, grid_y, 1), kMhcPostBlockSize, device_.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
