# vectorized_global_copy — aligned float4 global memory transfer

## Purpose

Transfer four contiguous float32 elements per thread using an aligned 16-byte load/store, while retaining scalar handling for tails and unaligned pointers.

## When needed (trigger)

Use when a contiguous float32 memory transfer needs a vector path but its element count need not be divisible by four, or its source and destination pointers may have different alignments. Inspect the compiled instructions rather than assuming a float4 expression produces a wide memory instruction.

## Minimal runnable example

The complete certified single-file CUDA source is [vector_copy.cu](../../../probes/pro6000/vector_copy.cu), with its host allocation, synchronization, readback and `PYBIND11_MODULE` binding. The complete executable driver is [run_vector_copy.py](../../../probes/pro6000/run_vector_copy.py). The following kernel is copied verbatim from that source, not a separately certified variant:

```cpp
// fk-cuda-cflags: -arch=sm_120 -lineinfo
__global__ void vector_copy(const float* a,float* b,int n){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(((reinterpret_cast<uintptr_t>(a)|reinterpret_cast<uintptr_t>(b))&15)==0){
  int q=n/4;
  if(t<q)reinterpret_cast<float4*>(b)[t]=reinterpret_cast<const float4*>(a)[t];
  if(t<n%4)b[4*q+t]=a[4*q+t];
 }else if(t<n)b[t]=a[t];
}
```

Reproduce from the repository root in a fresh work directory (CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.12.15 in the certified environment):

```sh
work=$(mktemp -d /tmp/fk-sm120-vector-copy.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/vector_copy.cu probes/pro6000/run_vector_copy.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_vector_copy.py"
```

The original `load_cuda_entry` compiles with `-O3 --use_fast_math -arch=sm_120 -lineinfo`; the driver then loads that exact binary in a separate process. Compile/run limits are 180/30 seconds. This staging command prepares the same tested inputs without modifying the original builder. A new directory is required because stage logs use exclusive creation.

## Certification and scope

- Probe 002 ran on compute capability 12.0, GPU UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`, driver 580.105.08, nvcc 13.0.88.
- Sizes: `1,3,4,5,31,32,33,127,128,129,255,256,257,1023,1024,1025,4095,4096,4097`.
- Source and destination offsets independently cover 0/1/2/3 float elements: 304 fixed cases, 265936 payload elements. Inputs are exactly representable float32 integers, including negatives and zero. Maximum absolute error is 0; output guards and finite-value checks pass.
- `PROBE PASS max_diff=0.0 # vector-copy samples=304 elements=265936`; original verdict parser audit passed. Compile and run both exited 0.
- Compiled SM120 `vector_copy` SASS contains `LDG.E.128` and `STG.E.128`, plus scalar tail/fallback loads and stores. This proves emitted width, not a throughput improvement.

## Independent paired timing observation

Probe 008 uses **different source and binary**: [copy_timing.cu](../../../probes/pro6000/copy_timing.cu) and [run_copy_timing.py](../../../probes/pro6000/run_copy_timing.py). It does not measure the 002 kernel above. Its 256-thread scalar and aligned float4 kernels share one Tensor binding, the same preallocated input, separate preallocated outputs and the current CUDA stream; allocation, JIT and CPU transfers are outside timing. The vector implementation launches fewer threads/CTAs than scalar, so this comparison does not isolate instruction width as the sole cause. Unaligned pointers are rejected, not handled by 002's fallback.

Original tool APIs `measure_paired(vector, scalar)` and `paired_performance` are used without modification: default 4-second burn-in, warmup20, e2e50, device50 calls × 5 windows, host-enqueue50, mirrored scalar/vector/vector/scalar order. Each of three sizes repeats three paired measurements. Both sides must have `host_bound_ratio < HOST_BOUND_RATIO_WARN` (original threshold 0.5) before interpreting the ordinary device window as kernel performance.

| Float32 elements | Scalar device μs, range across 3 paired measurements | Float4 device μs, range | Interpretation |
|---|---|---|---|
| 4096 | 2.26272–2.26880 | 2.28064–2.29120 | Both host-bound; no kernel speed claim |
| 262144 | 2.33216–2.34912 | 2.34368–2.35424 | Both host-bound; no kernel speed claim |
| 4194304 | 12.33248–12.33600 | 8.24000–8.24192 | Both pass the host-bound check; paired scalar/float4 ratio 1.4963–1.4971× |

For the largest size, input plus two outputs total 48 MiB, below the reported 128 MB L2. Repeated pointers, no cache flush or rotating buffers: this is a **hot-cache workload**, not streaming DRAM bandwidth. No GB/s, peak bandwidth or universally optimal kernel is established. The range is observed variation across three paired measurements, not a confidence interval. Same-window ratios must not be mixed with e2e latency, which includes host costs. No graph timing was substituted.

008 independently checked 26 small cases with exact integer float32 data, guards/finite values and zero error, and checked the three timed sizes before and after measurements. Its scalar SASS is `LDG.E`/`STG.E`; vector body is `LDG.E.128`/`STG.E.128` with a scalar tail. **008 has not run sanitizer** and does not inherit 002/007 safety coverage. Its original verdict parser audits correctness only, not the performance claim. The original sleep services remained resident, clocks were not locked, and pre/post snapshots do not prove an interference-free measurement.

## Gotchas

- Both pointers must be 16-byte aligned before casting to float4. If either is not aligned, this implementation uses the scalar path for the entire payload; it does not issue an unaligned float4 access.
- The last 0–3 elements are copied separately; vector threads only cover `n/4` complete vectors. The tested launch uses 128 threads/block and enough threads for the full scalar path.
- Scope is contiguous float32, separate allocated source/destination buffers, the listed positive sizes and offsets. Zero length, overlapping buffers, arbitrary strides/dtypes, other sizes and other toolchains are not certified by these samples.
- The wrapper intentionally rejects lengths above 4097 and exposes only one visible SM120 GPU. Its maximum explicit device buffer allocation is 32872 bytes; CUDA context memory is additional.
- Probe 007 subsequently ran Compute Sanitizer memcheck on the same 304 fixed cases and existing binary: exit 0, `ERROR SUMMARY: 0 errors`, numerical PASS. No racecheck, synccheck or initcheck coverage is claimed for this entry. Dynamic checks and guards do not prove safety for arbitrary inputs or schedules. No timing comparison or speedup was established for the 002/007 source; the separate 008 observation above has its own narrower performance scope.
- In the 002 source, scalar copying is the fallback mechanism, not its measured performance baseline. The 008 scalar baseline is separate source. This entry contains no conclusions from another architecture.

## Sources

- Probe 008: [independent CUDA source](../../../probes/pro6000/copy_timing.cu), [paired driver](../../../probes/pro6000/run_copy_timing.py), [original results](../../../probes/pro6000/logs-008/results.json), [SASS](../../../probes/pro6000/logs-008/sass.log), [correctness verdict audit](../../../probes/pro6000/logs-008/parser-audit.log), [source/tool hashes](../../../probes/pro6000/logs-008/local-hashes.log). Original tool API symbols: `measure_paired`, `paired_performance`, `HOST_BOUND_RATIO_WARN`.

- Probe 007: [memcheck log](../../../probes/pro6000/logs-007/002-memcheck.log), [exact commands/results](../../../probes/pro6000/logs-007/results.json), [source/driver/builder/binary bindings](../../../probes/pro6000/logs-007/bindings.json), [sanitizer driver](../../../probes/pro6000/run_sanitizer_matrix.py).

- GPU certification source: [complete CUDA probe](../../../probes/pro6000/vector_copy.cu), [driver](../../../probes/pro6000/run_vector_copy.py), [original run log](../../../probes/pro6000/logs-002/execution.log): `PROBE PASS max_diff=0.0`.
- [SM120 SASS](../../../probes/pro6000/logs-002/sass.log), [original verdict audit](../../../probes/pro6000/logs-002/parser-audit.log), [source/builder hashes](../../../probes/pro6000/logs-002/source-hashes.log).
- Public CUDA interfaces used by the probe: `float4`, `cudaMalloc`, `cudaMemcpy`, `cudaGetLastError`, `cudaDeviceSynchronize`, `cudaFree`.
