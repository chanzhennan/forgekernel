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

__device__ __forceinline__ void elect_one_full(uint32_t& pred, uint32_t& leader) {
  pred = 0;
  leader = 0;
  asm volatile(
      "{\n"
      ".reg .b32 rx;\n"
      ".reg .pred px;\n"
      "elect.sync rx|px, %2;\n"
      "@px mov.b32 %0, 1;\n"
      "mov.b32 %1, rx;\n"
      "}\n"
      : "+r"(pred), "+r"(leader)
      : "r"(0xffffffffu));
}

__device__ __forceinline__ void elect_one_mask(uint32_t mask, uint32_t& pred, uint32_t& leader) {
  pred = 0;
  leader = 0;
  asm volatile(
      "{\n"
      ".reg .b32 rx;\n"
      ".reg .pred px;\n"
      "elect.sync rx|px, %2;\n"
      "@px mov.b32 %0, 1;\n"
      "mov.b32 %1, rx;\n"
      "}\n"
      : "+r"(pred), "+r"(leader)
      : "r"(mask));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  uint32_t a = smem_u32(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  uint32_t a = smem_u32(bar);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
  uint32_t a = smem_u32(bar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx_bytes) : "memory");
}

// Wait encoding 0: try_wait without hint (label loop)
__device__ __forceinline__ void mbar_wait_try_nohint(uint64_t* bar, uint32_t parity) {
  uint32_t a = smem_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT_NH:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT_NH;\n"
      "}\n" :: "r"(a), "r"(parity) : "memory");
}

// Wait encoding 1: try_wait with suspend hint 1000 ns (label loop)
__device__ __forceinline__ void mbar_wait_try_hint1000(uint64_t* bar, uint32_t parity) {
  uint32_t a = smem_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT_H:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
      "@P1 bra DONE_H;\n"
      "bra LAB_WAIT_H;\n"
      "DONE_H:\n"
      "}\n" :: "r"(a), "r"(parity), "r"(1000u) : "memory");
}

// Wait encoding 2: test_wait spinning (label loop)
__device__ __forceinline__ void mbar_wait_test_spin(uint64_t* bar, uint32_t parity) {
  uint32_t a = smem_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT_TS:\n"
      "mbarrier.test_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT_TS;\n"
      "}\n" :: "r"(a), "r"(parity) : "memory");
}

// 1) Election & mbarrier publication contracts (R0..R4)
__global__ void elect_contracts_k(int* out_counts, int* out_leaders, int* out_pub, int value) {
  __shared__ int warp_counts[5][4];
  __shared__ int warp_leaders[4];
  __shared__ __align__(8) uint64_t bar;
  __shared__ int payload;

  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;

  if (tid < 20) (&warp_counts[0][0])[tid] = 0;
  if (tid < 4) warp_leaders[tid] = -1;
  if (tid == 0) payload = -1;
  __syncthreads();

  // R0: control without election -> [32, 32, 32, 32]
  atomicAdd(&warp_counts[0][warp], 1);

  // R1: elect.sync per warp -> [1, 1, 1, 1]
  {
    uint32_t p, l;
    elect_one_full(p, l);
    if (p) atomicAdd(&warp_counts[1][warp], 1);
  }

  // R2: warp == 0 && elect.sync -> [1, 0, 0, 0]
  {
    uint32_t p = 0, l = 0;
    if (warp == 0) elect_one_full(p, l);
    if (p) {
      atomicAdd(&warp_counts[2][warp], 1);
      mbar_init(&bar, blockDim.x);
    }
  }
  __syncthreads();

  // R3: elect -> init -> __syncthreads -> arrive -> try_wait -> publish
  if (tid == 0) payload = value;
  mbar_arrive(&bar);
  mbar_wait_try_nohint(&bar, 0);
  out_pub[tid] = payload;

  // R4: divergent active mask (13, 14, 15, 16 active lanes in warps 0..3)
  int n_active = 13 + warp;
  if (lane < n_active) {
    uint32_t m = __activemask();
    uint32_t p, l;
    elect_one_mask(m, p, l);
    if (p) {
      atomicAdd(&warp_counts[4][warp], 1);
      warp_leaders[warp] = static_cast<int>(l);
    }
  }

  // Also check fresh barrier parity convention (warp 0 lane 0)
  if (tid == 0) {
    __shared__ __align__(8) uint64_t fresh_bar;
    mbar_init(&fresh_bar, 1);
    uint32_t a = smem_u32(&fresh_bar);
    uint32_t pre_p1 = 0, pre_p0 = 0, post_p0 = 0, post_p1 = 0;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], 1;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(pre_p1) : "r"(a) : "memory");
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(pre_p0) : "r"(a) : "memory");
    mbar_arrive(&fresh_bar);
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(post_p0) : "r"(a) : "memory");
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], 1;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(post_p1) : "r"(a) : "memory");
    warp_counts[3][0] = static_cast<int>(pre_p1);
    warp_counts[3][1] = static_cast<int>(pre_p0);
    warp_counts[3][2] = static_cast<int>(post_p0);
    warp_counts[3][3] = static_cast<int>(post_p1);
  }
  __syncthreads();

  if (tid < 20) out_counts[tid] = (&warp_counts[0][0])[tid];
  if (tid < 4) out_leaders[tid] = warp_leaders[tid];
}

// 2) Election loop clock64 & SASS comparison: kMode=0 (elect.sync), kMode=1 (lane == 0)
template <int kMode>
__global__ void elect_timing_k(int iters, uint32_t* out_val, uint64_t* out_cycles) {
  __shared__ uint32_t smem_acc[4];
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;
  if (lane == 0) smem_acc[warp] = 1u;
  __syncthreads();

  uint32_t s_addr = smem_u32(&smem_acc[warp]);
  uint64_t t0 = clock64();
  #pragma nounroll
  for (int i = 0; i < iters; ++i) {
    if constexpr (kMode == 0) {
      uint32_t p, l;
      elect_one_full(p, l);
      if (p) {
        asm volatile(
            "{\n"
            ".reg .u32 v;\n"
            "ld.volatile.shared.u32 v, [%0];\n"
            "add.u32 v, v, 1;\n"
            "st.volatile.shared.u32 [%0], v;\n"
            "}\n" :: "r"(s_addr) : "memory");
      }
    } else {
      if (lane == 0) {
        asm volatile(
            "{\n"
            ".reg .u32 v;\n"
            "ld.volatile.shared.u32 v, [%0];\n"
            "add.u32 v, v, 1;\n"
            "st.volatile.shared.u32 [%0], v;\n"
            "}\n" :: "r"(s_addr) : "memory");
      }
    }
    __syncwarp();
  }
  uint64_t t1 = clock64();
  if (lane == 0) {
    out_val[warp] = smem_acc[warp];
    out_cycles[warp] = t1 - t0;
  }
}

// 3) mbarrier fast-path clock64 & SASS comparison (barrier phase 0 already completed)
template <int kEnc>
__global__ void mbar_fastpath_k(int iters, uint32_t* out_val, uint64_t* out_cycles) {
  __shared__ __align__(8) uint64_t bar[4];
  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;
  if (lane == 0) {
    mbar_init(&bar[warp], 1);
    mbar_arrive(&bar[warp]); // phase 0 immediately complete
  }
  __syncwarp();

  uint32_t a = smem_u32(&bar[warp]);
  uint32_t acc = 0;
  uint64_t t0 = clock64();
  #pragma nounroll
  for (int i = 0; i < iters; ++i) {
    uint32_t par = static_cast<uint32_t>(acc & 1u); // always 0 at runtime
    if constexpr (kEnc == 0) {
      mbar_wait_try_nohint(&bar[warp], par);
    } else if constexpr (kEnc == 1) {
      mbar_wait_try_hint1000(&bar[warp], par);
    } else {
      mbar_wait_test_spin(&bar[warp], par);
    }
    acc += 2u;
  }
  uint64_t t1 = clock64();
  if (lane == 0) {
    out_val[warp] = acc;
    out_cycles[warp] = t1 - t0;
  }
}

// 4) mbarrier producer-consumer ping-pong (warp 0 producer, warp 1 consumer)
template <int kEnc>
__global__ void mbar_pingpong_k(int iters, uint32_t* out_val, uint64_t* out_cycles) {
  __shared__ __align__(8) uint64_t full_bar[2];
  __shared__ __align__(8) uint64_t empty_bar[2];
  __shared__ uint32_t slot_val[2];

  int tid = threadIdx.x;
  int warp = tid / 32;
  int lane = tid & 31;

  if (tid == 0) {
    mbar_init(&full_bar[0], 1);
    mbar_init(&full_bar[1], 1);
    mbar_init(&empty_bar[0], 1);
    mbar_init(&empty_bar[1], 1);
    slot_val[0] = 0;
    slot_val[1] = 0;
  }
  __syncthreads();

  uint64_t t0 = clock64();
  uint32_t checksum = 0;

  if (warp == 0) {
    // Producer: waits on empty starting from parity 1 (first 2 slots pass immediately)
    #pragma nounroll
    for (int c = 0; c < iters; ++c) {
      int s = c & 1;
      uint32_t empty_par = static_cast<uint32_t>(((c >> 1) + 1) & 1);
      if constexpr (kEnc == 0) {
        mbar_wait_try_nohint(&empty_bar[s], empty_par);
      } else if constexpr (kEnc == 1) {
        mbar_wait_try_hint1000(&empty_bar[s], empty_par);
      } else {
        mbar_wait_test_spin(&empty_bar[s], empty_par);
      }
      if (lane == 0) {
        slot_val[s] = static_cast<uint32_t>(c + 1);
        mbar_arrive(&full_bar[s]);
      }
      __syncwarp();
    }
  } else if (warp == 1) {
    // Consumer: waits on full starting from parity 0
    #pragma nounroll
    for (int c = 0; c < iters; ++c) {
      int s = c & 1;
      uint32_t full_par = static_cast<uint32_t>((c >> 1) & 1);
      if constexpr (kEnc == 0) {
        mbar_wait_try_nohint(&full_bar[s], full_par);
      } else if constexpr (kEnc == 1) {
        mbar_wait_try_hint1000(&full_bar[s], full_par);
      } else {
        mbar_wait_test_spin(&full_bar[s], full_par);
      }
      uint32_t v = slot_val[s];
      checksum += v;
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(&empty_bar[s]);
      }
    }
  }

  uint64_t t1 = clock64();
  if (lane == 0 && warp < 2) {
    out_val[blockIdx.x * 2 + warp] = checksum;
    out_cycles[blockIdx.x * 2 + warp] = t1 - t0;
  }
}

// 5) cp.async.bulk 1D global->shared + mbarrier::complete_tx::bytes (2-slot ring gather)
template <int kScope>
__global__ void bulk_gather_ring_k(const float* A, const float* B, const int* idx, float* out, int ntile) {
  // Each stage loads R=4 rows: A segment (256 floats = 1024 B) + B segment (32 floats = 128 B), PITCH = 288 floats (1152 B)
  constexpr int R = 4;
  constexpr int A_FLOATS = 256;
  constexpr int B_FLOATS = 32;
  constexpr int ROW_FLOATS = A_FLOATS + B_FLOATS; // 288 floats = 1152 B (multiple of 16 B)
  constexpr uint32_t TX_BYTES = R * ROW_FLOATS * sizeof(float); // 4608 B

  __shared__ __align__(16) float face[2][R * ROW_FLOATS];
  __shared__ __align__(8) uint64_t bar[2];

  int tid = threadIdx.x;
  int warp = tid / 32;
  if (warp == 0) {
    uint32_t p, l;
    elect_one_full(p, l);
    if (p) {
      mbar_init(&bar[0], 1);
      mbar_init(&bar[1], 1);
    }
  }
  __syncthreads();

  auto issue_stage = [&](int slot, int tile) {
    mbar_arrive_expect_tx(&bar[slot], TX_BYTES);
    uint32_t b_addr = smem_u32(&bar[slot]);
    for (int r = 0; r < R; ++r) {
      int rid = idx[(blockIdx.x * ntile + tile) * R + r];
      rid = rid - (rid & (rid >> 31)); // branch-free clamp negative sentinel -> row 0
      uint32_t d_a = smem_u32(&face[slot][r * ROW_FLOATS]);
      uint32_t d_b = smem_u32(&face[slot][r * ROW_FLOATS + A_FLOATS]);
      const float* s_a = A + static_cast<size_t>(rid) * A_FLOATS;
      const float* s_b = B + static_cast<size_t>(rid) * B_FLOATS;
      if constexpr (kScope == 0) {
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(d_a), "l"(s_a), "r"(1024u), "r"(b_addr) : "memory");
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(d_b), "l"(s_b), "r"(128u), "r"(b_addr) : "memory");
      } else {
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(d_a), "l"(s_a), "r"(1024u), "r"(b_addr) : "memory");
        asm volatile(
            "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
            :: "r"(d_b), "l"(s_b), "r"(128u), "r"(b_addr) : "memory");
      }
    }
  };

  if (warp == 0) {
    uint32_t p, l;
    elect_one_full(p, l);
    if (p) issue_stage(0, 0);
  }

  for (int c = 0; c < ntile; ++c) {
    int cur = c & 1;
    uint32_t par = static_cast<uint32_t>((c >> 1) & 1);
    mbar_wait_try_nohint(&bar[cur], par);

    if (c + 1 < ntile && warp == 0) {
      uint32_t p, l;
      elect_one_full(p, l);
      if (p) issue_stage((c + 1) & 1, c + 1);
    }

    size_t out_base = static_cast<size_t>(blockIdx.x * ntile + c) * (R * ROW_FLOATS);
    for (int i = tid; i < R * ROW_FLOATS; i += blockDim.x) {
      out[out_base + i] = face[cur][i];
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
  }
}

static pybind11::dict run_elect_contracts(int value) {
  int count = 0;
  ck(cudaGetDeviceCount(&count));
  if (count != 1) throw std::runtime_error("one visible GPU required");
  ck(cudaSetDevice(0));
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 12 || prop.minor != 0) throw std::runtime_error("SM120 required");

  int *d_counts = nullptr, *d_leaders = nullptr, *d_pub = nullptr;
  std::vector<int> h_counts(20, -1), h_leaders(4, -1), h_pub(128, -1);
  try {
    ck(cudaMalloc(&d_counts, 20 * sizeof(int)));
    ck(cudaMalloc(&d_leaders, 4 * sizeof(int)));
    ck(cudaMalloc(&d_pub, 128 * sizeof(int)));
    elect_contracts_k<<<1, 128>>>(d_counts, d_leaders, d_pub, value);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_counts.data(), d_counts, 20 * sizeof(int), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_leaders.data(), d_leaders, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_pub.data(), d_pub, 128 * sizeof(int), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_pub));
    ck(cudaFree(d_leaders));
    ck(cudaFree(d_counts));
  } catch (...) {
    if (d_pub) cudaFree(d_pub);
    if (d_leaders) cudaFree(d_leaders);
    if (d_counts) cudaFree(d_counts);
    throw;
  }
  pybind11::dict res;
  res["counts"] = h_counts;
  res["leaders"] = h_leaders;
  res["pub"] = h_pub;
  return res;
}

static pybind11::dict run_timing_bench(int bench_kind, int mode, int ctas, int threads, int iters) {
  if (ctas < 1 || ctas > 64 || (threads != 64 && threads != 128) || iters < 1 || iters > 8192) {
    throw std::runtime_error("invalid launch params");
  }
  int slots = ctas * (threads / 32);
  uint32_t* d_val = nullptr;
  uint64_t* d_cyc = nullptr;
  std::vector<uint32_t> h_val(slots, 0);
  std::vector<uint64_t> h_cyc(slots, 0);
  try {
    ck(cudaMalloc(&d_val, slots * sizeof(uint32_t)));
    ck(cudaMalloc(&d_cyc, slots * sizeof(uint64_t)));
    ck(cudaMemset(d_val, 0, slots * sizeof(uint32_t)));
    ck(cudaMemset(d_cyc, 0, slots * sizeof(uint64_t)));
    if (bench_kind == 0) {
      if (mode == 0) elect_timing_k<0><<<ctas, threads>>>(iters, d_val, d_cyc);
      else elect_timing_k<1><<<ctas, threads>>>(iters, d_val, d_cyc);
    } else if (bench_kind == 1) {
      if (mode == 0) mbar_fastpath_k<0><<<ctas, threads>>>(iters, d_val, d_cyc);
      else if (mode == 1) mbar_fastpath_k<1><<<ctas, threads>>>(iters, d_val, d_cyc);
      else mbar_fastpath_k<2><<<ctas, threads>>>(iters, d_val, d_cyc);
    } else if (bench_kind == 2) {
      if (mode == 0) mbar_pingpong_k<0><<<ctas, 64>>>(iters, d_val, d_cyc);
      else if (mode == 1) mbar_pingpong_k<1><<<ctas, 64>>>(iters, d_val, d_cyc);
      else mbar_pingpong_k<2><<<ctas, 64>>>(iters, d_val, d_cyc);
    } else {
      throw std::runtime_error("unknown bench_kind");
    }
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_val.data(), d_val, slots * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_cyc.data(), d_cyc, slots * sizeof(uint64_t), cudaMemcpyDeviceToHost));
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

static std::vector<float> run_bulk_gather(
    const std::vector<float>& A,
    const std::vector<float>& B,
    const std::vector<int>& idx,
    int ctas,
    int ntile,
    int scope_mode) {
  constexpr int R = 4;
  constexpr int A_FLOATS = 256;
  constexpr int B_FLOATS = 32;
  constexpr int ROW_FLOATS = A_FLOATS + B_FLOATS;
  if (ctas < 1 || ctas > 8 || ntile < 1 || ntile > 8) throw std::runtime_error("budget");
  if (static_cast<int>(idx.size()) != ctas * ntile * R) throw std::runtime_error("idx size mismatch");
  if (A.empty() || A.size() % A_FLOATS != 0 || B.empty() || B.size() % B_FLOATS != 0) {
    throw std::runtime_error("table size mismatch");
  }
  int out_elems = ctas * ntile * R * ROW_FLOATS;
  std::vector<float> h_out(out_elems + 8, -16384.0f);
  float *d_A = nullptr, *d_B = nullptr, *d_out = nullptr;
  int* d_idx = nullptr;
  try {
    ck(cudaMalloc(&d_A, A.size() * sizeof(float)));
    ck(cudaMalloc(&d_B, B.size() * sizeof(float)));
    ck(cudaMalloc(&d_idx, idx.size() * sizeof(int)));
    ck(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
    ck(cudaMemcpy(d_A, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_idx, idx.data(), idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_out, h_out.data(), h_out.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (scope_mode == 0) {
      bulk_gather_ring_k<0><<<ctas, 128>>>(d_A, d_B, d_idx, d_out + 4, ntile);
    } else {
      bulk_gather_ring_k<1><<<ctas, 128>>>(d_A, d_B, d_idx, d_out + 4, ntile);
    }
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ck(cudaFree(d_out));
    ck(cudaFree(d_idx));
    ck(cudaFree(d_B));
    ck(cudaFree(d_A));
  } catch (...) {
    if (d_out) cudaFree(d_out);
    if (d_idx) cudaFree(d_idx);
    if (d_B) cudaFree(d_B);
    if (d_A) cudaFree(d_A);
    throw;
  }
  return h_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_elect_contracts", &run_elect_contracts);
  m.def("run_timing_bench", &run_timing_bench);
  m.def("run_bulk_gather", &run_bulk_gather);
}
