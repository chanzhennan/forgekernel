# cp_async_full_tile — 16-byte global-to-shared copy and consumer handoff

## Purpose

Move one aligned 16-byte chunk per thread into shared memory, commit and wait for each thread's copy group, then rendezvous before other threads consume the tile.

## When needed (trigger)

Use for a full, aligned 2048-byte tile where a 128-thread block publishes data through ordinary `cp.async` and a different thread consumes each four-element chunk. This recipe establishes a single-group completion and block-local visibility contract, not a pipelined overlap or TMA contract.

## Minimal runnable example

The complete certified source with host allocation, alignment checks, 128-thread launch, guarded readback and Python binding is [cp_async_copy.cu](../../../probes/pro6000/cp_async_copy.cu); the complete executable driver is [run_cp_async_copy.py](../../../probes/pro6000/run_cp_async_copy.py). This kernel is copied verbatim from the tested source:

```cpp
// fk-cuda-cflags: -arch=sm_120 -lineinfo
__global__ void cp_async_copy(const float* a,float* b,int mode){
 __shared__ __align__(16) float tile[512];
 int t=threadIdx.x,base=blockIdx.x*512;
 unsigned shared_addr=static_cast<unsigned>(__cvta_generic_to_shared(tile+4*t));
 asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(shared_addr),"l"(a+base+4*t) : "memory");
 asm volatile("cp.async.commit_group;" ::: "memory");
 asm volatile("cp.async.wait_group 0;" ::: "memory");
 // Each producer waits for its own copy, then all threads rendezvous.
 __syncthreads();
 int peer=mode==0?(t^65):(t+33)%128;
 reinterpret_cast<float4*>(b+base)[t]=reinterpret_cast<const float4*>(tile)[peer];
}
```

Reproduce from the repository root in the certified CUDA 13 / PyTorch 2.14.1+cu130 / Python 3.12 environment:

```sh
work=$(mktemp -d /tmp/fk-sm120-cp-async.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/cp_async_copy.cu probes/pro6000/run_cp_async_copy.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_cp_async_copy.py"
```

The original builder uses `-O3 --use_fast_math -arch=sm_120 -lineinfo`; compile/run are isolated in 180/30-second processes. Execution loads the same compiled artifact without rebuilding. Use a fresh directory because logs are created exclusively.

## Certification and scope

- Probe 005 ran on compute capability 12.0, GPU UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`, CUDA 13 / PyTorch 2.14.1+cu130.
- Exactly 128 threads/block, each copying 16 bytes; each tile is 512 float32 values / 2048 bytes. Shared storage is explicitly 16-byte aligned; global source/destination pointers are checked for that alignment.
- 1/2/4/8/16 full blocks × two peer maps (`t^65`, `(t+33)%128`) = 10 samples. Four elements inside each chunk retain their order. Both maps include cross-thread/cross-warp consumption within the same CTA.
- Exactly representable float32 integer inputs `float(i-n//2)`, including negatives and zero, with maximum `n=8192`; cumulative input and output payloads each contain 31744 elements. Maximum absolute/relative error is zero, output guards unchanged and all values finite.
- `PROBE PASS max_diff=0.0 # cp-async samples=10 elements=31744`; original parser audit passed; compile/run exited 0.
- SM120 SASS contains `LDGSTS.E.128`, `LDGDEPBAR`, `DEPBAR.LE SB0, 0x0`, `BAR.SYNC.DEFER_BLOCKING 0x0`, then `LDS.128`. This is the observed lowering of this source/toolchain, not a guarantee of identical mnemonics elsewhere or a performance claim.

## Gotchas

- Every source and shared copy address is 16-byte aligned, and each accesses a complete 16-byte chunk. This probe does not cover tails, arbitrary alignment, predicated copy or zero-fill forms.
- `commit_group` and `wait_group 0` apply to each issuing thread's copies. The tested code waits and then has all 128 threads reach `__syncthreads()` before cross-thread shared consumption; do not substitute a per-thread wait for the CTA rendezvous.
- The source uses the shared-address conversion and full inline-assembly operands/clobbers shown above. Changing the addressing or ordering is a different, untested contract.
- The block size and tile size are fixed. No multi-stage overlapping pipeline, multiple pending groups, cross-CTA exchange, TMA bulk/tensor operation or alternative cache policy is certified here.
- These runs establish correctness for the listed full tiles and peer maps only. No arbitrary dtype/stride, removal-of-synchronization experiment, bandwidth/latency measurement or speedup was validated.
- Probe 007 subsequently ran memcheck, racecheck and synccheck on the same 10 cases and existing binary: all exit 0, memcheck/synccheck report 0 errors, racecheck reports 0 hazards (0 errors, 0 warnings), numerical PASS. Initcheck was not run. Fixed-case dynamic coverage and guards do not prove safety for arbitrary inputs, layouts or schedules.
- Wrapper caps the payload at 8192 elements; explicit global buffers peak at 65600 bytes and shared storage is 2048 bytes/block. Context/driver memory is additional.

## Sources

- Probe 007: [memcheck](../../../probes/pro6000/logs-007/005-memcheck.log), [racecheck](../../../probes/pro6000/logs-007/005-racecheck.log), [synccheck](../../../probes/pro6000/logs-007/005-synccheck.log), [commands/results](../../../probes/pro6000/logs-007/results.json), [source/binary bindings](../../../probes/pro6000/logs-007/bindings.json).

- Certified GPU probe: [CUDA source](../../../probes/pro6000/cp_async_copy.cu), [driver](../../../probes/pro6000/run_cp_async_copy.py), [original run log](../../../probes/pro6000/logs-005/execution.log): `PROBE PASS max_diff=0.0`.
- [SM120 SASS](../../../probes/pro6000/logs-005/sass.log), [original verdict audit](../../../probes/pro6000/logs-005/parser-audit.log), [environment and source hashes](../../../probes/pro6000/logs-005/environment-after.log).
- Public CUDA interfaces used by the probe: `__cvta_generic_to_shared`, `__syncthreads`, `cudaMalloc`, `cudaMemcpy`, `cudaGetLastError`, `cudaDeviceSynchronize`, `cudaFree`.
