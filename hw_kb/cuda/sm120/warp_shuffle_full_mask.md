# warp_shuffle_full_mask — full-warp register exchange and sum

## Purpose

Exchange float32 register values within a complete physical warp, or combine them through shuffle-down additions, with explicit zero padding for lanes beyond the logical input.

## When needed (trigger)

Use when a partial logical warp still launches all 32 physical lanes and requires a well-defined value from a padding lane. All lanes in the full mask must execute the shuffle; this recipe does not cover sparse participation masks or cross-warp exchange.

## Minimal runnable example

The complete certified single-file CUDA source is [warp_shuffle.cu](../../../probes/pro6000/warp_shuffle.cu); [run_warp_shuffle.py](../../../probes/pro6000/run_warp_shuffle.py) constructs inputs, checks independent expected values and emits the verdict. This kernel is copied verbatim from the certified source:

```cpp
// fk-cuda-cflags: -arch=sm_120 -lineinfo
__global__ void warp_shuffle(const float* a,float* b,int n,int mode){
 int i=blockIdx.x*128+threadIdx.x,lane=threadIdx.x&31;
 float v=i<n?a[i]:0.f;
 if(mode<2){
  int peer=lane^(mode==0?1:16);
  float out=__shfl_sync(0xffffffffu,v,peer,32);
  if(i<n)b[i]=out;
 }else{
  for(int delta=16;delta>0;delta>>=1){
   float other=__shfl_down_sync(0xffffffffu,v,delta,32);
   if(lane+delta<32)v+=other;
  }
  if(lane==0 && i<n)b[i/32]=v;
 }
}
```

Reproduce from the repository root in the certified CUDA 13.0 / PyTorch 2.14.1+cu130 / Python 3.12 environment:

```sh
work=$(mktemp -d /tmp/fk-sm120-warp-shuffle.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/warp_shuffle.cu probes/pro6000/run_warp_shuffle.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_warp_shuffle.py"
```

The unmodified builder uses `-O3 --use_fast_math -arch=sm_120 -lineinfo`. Compilation and execution are isolated in 180/30-second bounded processes; the execution process loads the compiled artifact. Logs use exclusive creation, so use a fresh directory.

## Certification and scope

- Probe 004 ran on compute capability 12.0, GPU UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`, nvcc 13.0.88, driver 580.105.08, PyTorch 2.14.1+cu130.
- Fixed 128-thread blocks, complete physical warps, `mask=0xffffffff`, `width=32`, uniform mode. Mode 0/1 indexes `lane^1` / `lane^16`; mode 2 performs deltas 16/8/4/2/1 and only adds when `lane+delta<32`.
- Sizes: `1,3,4,5,31,32,33,63,64,65,127,128,129,255,256,257,1023,1024,1025,4095,4096,4097`.
- 22 sizes × 3 modes = 66 samples, 50439 cumulative input elements, 34161 output elements (33626 exchanged values and 535 warp sums).
- Inputs `float(i-n//2)` lie in [-2048,2048]; at most 32 terms and all intermediate partial sums remain exactly representable float32 integers. Maximum absolute/relative error is zero, output guards unchanged, all outputs finite.
- `PROBE PASS max_diff=0.0 # warp-shuffle samples=66 input_elements=50439 output_elements=34161`; original parser audit passed and compile/run exited 0.
- SM120 SASS contains `SHFL.IDX`, `SHFL.DOWN` and `FADD.FTZ`. These establish emitted mechanisms, not latency or throughput.

## Gotchas

- Logical tail lanes load zero but still execute every applicable shuffle. Do not early-return or exclude them while retaining the full mask: a padding source lane must actually participate.
- Every launched block has 128 threads, so physical warps are complete even for small `n`. The kernel's global index assumes this block size. Arbitrary block sizes or sparse masks are not certified.
- The shuffle-down result is accumulated only when its source lane lies within the 32-lane warp. All lanes execute the intrinsic before that condition; do not move the intrinsic into a partial-lane branch while keeping the full mask.
- Sum output has `ceil(n/32)` elements, with only lane zero of a warp containing input writing it. Exchanged-value modes have `n` outputs. These are primitive tests, not a complete operator algorithm.
- Exact zero error here relies on bounded, exactly representable integer data. It does not certify arbitrary floating-point rounding, NaN/Inf/subnormal behavior, other dtypes/strides or zero-length input.
- No cross-warp communication, sparse-mask contract, performance baseline or speedup was validated. Probe 007 subsequently ran memcheck and synccheck on the same 66 cases and existing binary: both exit 0 with `ERROR SUMMARY: 0 errors` and numerical PASS. Racecheck/initcheck were not run for this entry; fixed-case dynamic coverage does not prove arbitrary memory/synchronization safety.
- The wrapper bounds length to 4097 and requires one visible SM120 GPU. Maximum explicit device buffers are 32840 bytes, excluding context/driver memory.

## Sources

- Probe 007: [memcheck](../../../probes/pro6000/logs-007/004-memcheck.log), [synccheck](../../../probes/pro6000/logs-007/004-synccheck.log), [commands/results](../../../probes/pro6000/logs-007/results.json), [source/binary bindings](../../../probes/pro6000/logs-007/bindings.json).

- Certified GPU probe: [CUDA source](../../../probes/pro6000/warp_shuffle.cu), [driver](../../../probes/pro6000/run_warp_shuffle.py), [run log](../../../probes/pro6000/logs-004/execution.log): `PROBE PASS max_diff=0.0`.
- [SM120 SASS](../../../probes/pro6000/logs-004/sass.log), [original verdict audit](../../../probes/pro6000/logs-004/parser-audit.log), [source hashes](../../../probes/pro6000/logs-004/local-hashes.log).
- Public CUDA interfaces: `__shfl_sync`, `__shfl_down_sync`, `cudaMalloc`, `cudaMemcpy`, `cudaGetLastError`, `cudaDeviceSynchronize`, `cudaFree`.
