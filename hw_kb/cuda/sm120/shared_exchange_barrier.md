# shared_exchange_barrier — block-local publish, synchronize, exchange

## Purpose

Publish per-thread float32 values in shared memory and make them available to other threads in the same 128-thread block after an unconditional `__syncthreads()`.

## When needed (trigger)

Use when a block-local exchange crosses warp boundaries or a partial final block requires inactive lanes to initialize values that active lanes may read. Distinguish a correct shared layout from an unmeasured bank-conflict or padding optimization.

## Minimal runnable example

The complete certified source, including allocation, 128-thread launch, synchronization, guarded readback and binding, is [shared_exchange.cu](../../../probes/pro6000/shared_exchange.cu). Its complete driver is [run_shared_exchange.py](../../../probes/pro6000/run_shared_exchange.py). This kernel is copied verbatim from the tested source:

```cpp
// fk-cuda-cflags: -arch=sm_120 -lineinfo
__global__ void shared_exchange(const float* a,float* b,int n,int padded,int mode){
 __shared__ float tile[132];
 int lane=threadIdx.x, base=blockIdx.x*128, i=base+lane;
 int slot=lane+(padded?lane/32:0);
 tile[slot]=i<n?a[i]:-4096.f;
 __syncthreads();
 int peer=mode==0?(lane^65):(mode==1?(lane+33)%128:127-lane);
 float v=tile[peer+(padded?peer/32:0)];
 if(i<n)b[i]=v;
}
```

Reproduce from the repository root with the certified CUDA 13.0 / PyTorch 2.14.1+cu130 / Python 3.12 environment:

```sh
work=$(mktemp -d /tmp/fk-sm120-shared-exchange.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/shared_exchange.cu probes/pro6000/run_shared_exchange.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_shared_exchange.py"
```

The unmodified builder uses `-O3 --use_fast_math -arch=sm_120 -lineinfo`. The driver separates compile/run into bounded processes (180/30 seconds) and loads the compiled binary without compiling again in the execution stage. Use a fresh directory because logs use exclusive creation.

## Certification and scope

- Probe 003, compute capability 12.0, GPU UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`, CUDA 13 / PyTorch 2.14.1+cu130.
- Exactly 128 threads/block; two layouts: `slot=lane` and `slot=lane+lane/32`. The 132-float shared array occupies 528 bytes.
- Three tested permutations: `lane^65`, `(lane+33)%128`, `127-lane`. These exercise cross-warp block-local communication, not arbitrary exchange algorithms.
- Sizes: `1,3,4,5,31,32,33,63,64,65,127,128,129,255,256,257,1023,1024,1025,4095,4096,4097`.
- 2 layouts × 3 permutations × 22 sizes = 132 fixed samples / 100878 elements. Exactly representable float32 input integers; maximum absolute error 0, output guards and finite checks passed.
- `PROBE PASS max_diff=0.0 # shared-exchange samples=132 elements=100878`; original verdict audit passed, compile/run exited 0.
- SM120 SASS retains `STS` followed by `BAR.SYNC.DEFER_BLOCKING 0x0`, then `LDS`. This confirms the tested shared exchange and barrier were not optimized away, not a throughput claim.

## Gotchas

- Every lane initializes its own slot and reaches the barrier, including lanes past `n` in a partial block. Those lanes write `-4096`; active lanes reading them must expect that value. Do not move the barrier under `i<n` or return early before it.
- Both publication and consumption use the same slot mapping. The padding layout is certified for correctness only; no bank-conflict reduction or speedup was measured.
- The tested launch is fixed at 128 threads; the peer expressions and block base assume this size. Other block sizes or mappings are not certified.
- Scope is contiguous float32, listed positive sizes, separate buffers, ordinary block-local shared memory and synchronous block barrier. It does not establish correctness for arbitrary programs, strides/dtypes, zero-length inputs, cross-CTA communication or asynchronous barriers/copies.
- No barrier-removed experiment was performed: this test does not claim that removing the barrier must fail on every run.
- Probe 007 subsequently ran memcheck, racecheck and synccheck on the same 132 cases and existing binary: all exit 0, memcheck/synccheck report 0 errors, racecheck reports 0 hazards (0 errors, 0 warnings), numerical PASS. Initcheck was not run. This dynamic coverage does not prove arbitrary memory/race safety or schedules. No timing, occupancy, bank-conflict or padding-performance conclusion is available.
- The wrapper caps length at 4097 and requires one visible SM120 device. Explicit global buffers peak at 32840 bytes, excluding context memory. Do not generalize that budget to arbitrary callers.

## Sources

- Probe 007: [memcheck](../../../probes/pro6000/logs-007/003-memcheck.log), [racecheck](../../../probes/pro6000/logs-007/003-racecheck.log), [synccheck](../../../probes/pro6000/logs-007/003-synccheck.log), [commands/results](../../../probes/pro6000/logs-007/results.json), [source/binary bindings](../../../probes/pro6000/logs-007/bindings.json).

- GPU certification probe: [complete CUDA source](../../../probes/pro6000/shared_exchange.cu), [driver](../../../probes/pro6000/run_shared_exchange.py), [run log](../../../probes/pro6000/logs-003/execution.log): `PROBE PASS max_diff=0.0`.
- [SM120 SASS](../../../probes/pro6000/logs-003/sass.log), [verdict audit](../../../probes/pro6000/logs-003/parser-audit.log), [source hashes](../../../probes/pro6000/logs-003/local-hashes.log).
- Public CUDA interfaces: `__shared__`, `__syncthreads`, `cudaMalloc`, `cudaMemcpy`, `cudaGetLastError`, `cudaDeviceSynchronize`, `cudaFree`.
