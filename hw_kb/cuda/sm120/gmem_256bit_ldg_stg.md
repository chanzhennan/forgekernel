# gmem_256bit_ldg_stg — native 32-byte global accesses on SM120

> CUDA probe 013: `PROBE PASS max_diff=0.0`, 114 aligned cases + 28 offset/fallback cases, 206371 checked elements. Six kernels have zero LDL/STL. Timings are paired observations of these specific copy implementations, not a universal gain or DRAM bandwidth claim. No sanitizer was run.

## Purpose

Use one 256-bit load/store when each thread already owns 32 contiguous bytes, and confirm actual SM120 lowering rather than assuming a C++ type or packed PTX guarantees an instruction width.

## When needed (trigger)

- Two adjacent 128-bit transfers already belong to the same lane; evaluate a 32-byte access without changing ownership.
- Determine whether PTX `v8.b32`, `alignas(32)` or CUDA 13 `ulonglong4_32a` generates native `.256` in the current compiler.
- Guard runtime pointer alignment and select a tested 128-bit/scalar fallback instead of issuing illegal unaligned wide loads.

## Preconditions

The wide path requires both actual pointers 32-byte aligned and eight consecutive 32-bit elements/thread. A type declaration cannot repair an unaligned slice. The tested data is contiguous float32 in separate buffers; alignment checks do not establish safety for overlapping buffers or arbitrary strides.

## Minimal runnable example

The complete certified [gmem_256bit.cu](../../../probes/pro6000/gmem_256bit.cu) contains all six kernels, exact inline-PTX operands/clobbers, Tensor binding, alignment checks, current-stream launch and scalar tails. [run_gmem_256bit.py](../../../probes/pro6000/run_gmem_256bit.py) supplies every correctness case and original paired timing calls. Reproduce with CUDA 13 / PyTorch 2.14.1+cu130 from the repository root:

```sh
work=$(mktemp -d /tmp/fk-sm120-gmem256.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/gmem_256bit.cu probes/pro6000/run_gmem_256bit.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py src/forgekernel/card_template/eval/timing.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_gmem_256bit.py"
```

Source annotation is `// fk-cuda-cflags: -arch=sm_120 -lineinfo`; original builder also supplies `-O3 --use_fast_math`. Compile/run are separately limited to 180/90 seconds; logs require a fresh directory. Timing uses up to 168 MiB explicit buffers, excluding allocator/context retention.

## Five spellings plus runtime-guarded lowering

All counts below are whole-function **static** counts including scalar tails and NOP, not dynamic NCU counts or main-path-only instruction totals. Wide-body load/store counts are listed separately. Each direct variant uses the same 32B/thread ownership and 256-thread block.

| Mode / spelling | Wide-body load | Wide-body store | Static total | LDL/STL |
|---|---|---|---:|---:|
| 0: two adjacent `uint4` | `LDG.E.128` ×2 | `STG.E.128` ×2 | 48 | 0 |
| 1: PTX `ld.global.nc.v8.b32` / `st.global.v8.b32` | `LDG.E.ENL2.256.CONSTANT` ×1 | `STG.E.ENL2.256` ×1 | 40 | 0 |
| 2: PTX `.nc.L1::no_allocate` / `.L1::evict_first` | `LDG.E.NA.ENL2.256.CONSTANT` ×1 | `STG.E.EF.ENL2.256` ×1 | 40 | 0 |
| 3: `struct alignas(32) V32 { uint4 a,b; }` | `LDG.E.ENL2.256` ×1 | `STG.E.ENL2.256` ×1 | 40 | 0 |
| 4: CUDA 13 `ulonglong4_32a` | `LDG.E.ENL2.256` ×1 | `STG.E.ENL2.256` ×1 | 40 | 0 |
| 5: runtime alignment guard | 32B: `.256.CONSTANT`; 16B: `.128`; otherwise scalar `LDG.E` | 32B: `.256`; 16B: `.128`; otherwise scalar `STG.E` | 88 | 0 |

Modes 0–4 each also contain one scalar load/store tail. Mode 5 contains all three alignment paths. The 16B fallback uses one `uint4` per participating thread with adjusted launch coverage, and the remaining offsets use a scalar grid-stride loop. These are observed native SM120 instructions, not two `.128` instructions disguised as a `.256` source type.

## Correctness and alignment evidence

Seed 20261125, exactly representable float32 integers. Nineteen sizes `1,7,8,9,15,16,17,31,32,33,255,256,257,2047,2048,2049,8191,8192,8193` × six modes = 114 aligned cases. The payload starts eight floats (32B) after allocation base; all output prefix/suffix sentinels remain intact, outputs are finite and absolute error is zero. Scalar tails cover `n % 8` for the direct wide paths.

Twenty-eight additional cases use offsets 1..7 floats × sizes `8,33,257,2049`: the driver explicitly verifies mode 1 rejects non-32B alignment before launch and mode 5 returns exact values with intact guards. Source and destination have the same tested offset; independent mixed offsets are not certified by this set. Although the wrapper has the same alignment guard for direct modes 0–4, the explicit negative tests exercised mode 1 only. Total checked payload elements: 206371. The original numerical verdict parser passes.

## Original paired timing: same 32B/thread ownership

Unmodified `measure_paired` and `paired_performance`: 4-second burn-in, mirrored ABBA, three paired measurements per size/candidate, same preallocated input and separate outputs, same grid/block and per-thread elements. Allocation/JIT/CPU transfer are outside the timed calls. Both sides pass the original host-bound threshold 0.5. The implementations also differ in cache semantics (`.nc`, optional NA/EF) and generated address/control instructions, so this is not an experiment isolating access width as the sole causal variable.

Values are μs; median [min,max] across the three paired measurements, not confidence intervals. Ratios use the same device window and their own per-pair values, not a ratio of unrelated median windows.

| MiB/tensor; candidate | Baseline e2e | Candidate e2e | 2×128 device | 256 device | Paired speed ratio | Host-bound ratio baseline / candidate |
|---|---|---|---|---|---|---|
| 16; PTX nc | 12.640 [12.352,14.320] | 8.736 [8.672,8.864] | 10.278 [10.270,10.884] | 8.209 [8.204,8.215] | 1.2521 [1.2518,1.3249] | .203–.215 / .270–.271 |
| 16; PTX NA/EF | 12.080 [12.064,12.080] | 8.704 [8.592,9.216] | 10.289 [10.278,10.294] | 8.210 [8.208,8.211] | 1.2530 [1.2519,1.2542] | .212–.224 / .267–.267 |
| 56; PTX nc | 32.480 [32.208,32.480] | 22.048 [21.984,22.144] | 28.744 [28.743,28.744] | 18.506 [18.505,18.507] | 1.5532 [1.5531,1.5533] | .076–.080 / .117–.119 |
| 56; PTX NA/EF | 32.512 [32.496,32.576] | 22.096 [22.048,22.112] | 28.733 [28.730,28.761] | 18.482 [18.480,18.484] | 1.5545 [1.5545,1.5563] | .076–.077 / .118–.118 |

At 16 MiB/tensor, three buffers total 48 MiB, below reported 128MB L2: repeated pointers produce a warm-cache workload. At 56 MiB/tensor, three buffers total 168 MiB, but any individual call reads+writes 112 MiB; exceeding L2 with the combined allocation does **not** prove a cold DRAM-only workload. There was no flush/rotating-buffer cache-isolation experiment. No peak bandwidth or generic 1.55× promise follows. Only modes 1 and 2 were timed against mode 0; mode 3/4/5 speed is unmeasured.

## Gotchas

- Preserve 32B alignment for both operands, including row pitch and slice offsets. Do not infer valid unaligned `.256` execution from a guarded scalar fallback.
- Changing an operator's ownership to gather 32B/lane may cost more than wide accesses save; this experiment deliberately keeps ownership fixed. Verify the actual operator separately.
- `.nc` and cache-policy hints are additional contract choices. No benefit is assigned to NA/EF alone, and no pipe/cache attribution is established by these timings.
- Scope is this compiler/SM120, six spellings, listed float32 cases, two measured sizes. No arbitrary dtype/stride/overlap, sanitizer, NCU dynamic counts or universally optimal launch is certified.
- Existing services remained resident. Pre/post idle snapshots are not proof that every timing interval was interference-free. This is independent source and does not inherit sanitizer coverage from earlier copy probes.

## Sources

- Certified [CUDA source](../../../probes/pro6000/gmem_256bit.cu), [driver](../../../probes/pro6000/run_gmem_256bit.py), [execution log](../../../probes/pro6000/logs-013/execution.log): `PROBE PASS max_diff=0.0`.
- [Correctness/paired results](../../../probes/pro6000/logs-013/results.json), [SASS](../../../probes/pro6000/logs-013/sass.log), [static opcode counts](../../../probes/pro6000/logs-013/sass-counts.json), [parser audit](../../../probes/pro6000/logs-013/parser-audit.log), [source/tool hashes](../../../probes/pro6000/logs-013/local-hashes.json).
- Public CUDA/PTX symbols used: `uint4`, `ulonglong4_32a`, `ld.global.nc.v8.b32`, `st.global.v8.b32`. Original tool APIs: `measure_paired`, `paired_performance`, `HOST_BOUND_RATIO_WARN`.
