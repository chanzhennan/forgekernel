# mma_sync_hmma_run_register_feed — m16n8k16 mappings, accumulator distance and shared operand feed

> Probe 014: `PROBE PASS max_diff=0.0`, 150 fixed FP16/BF16 tiles / 19200 outputs. Static SASS and cycle tables below come from this SM120 probe. Cycle readings are single-CTA facts, not whole-kernel gains or a certified full-SM saturation limit. No sanitizer or NCU bank-conflict/pipe counters were run.

## Purpose

Map packed FP16/BF16 operands and FP32 accumulators for register-fed `mma.sync.aligned.m16n8k16.row.col`, then inspect how accumulator reuse distance and shared-memory layouts affect HMMA ordering, MOV relays and measured cycles.

## When needed (trigger)

- Wrong rows/columns after hand-written FP16/BF16 `mma.sync`; validate both row and column patterns and K-half membership rather than only a scalar checksum.
- Back-to-back HMMAs share an accumulator, or increased accumulator count introduces MOV despite zero spills.
- Row-wise LDS loads require reordering into MMA quads; compare native quads and `ldmatrix.x4` with the actual pitch, not just MOV count.

## Minimal runnable example

The complete certified [mma_sync_hmma.cu](../../../probes/pro6000/mma_sync_hmma.cu) includes tile mapping, FP16/BF16 assembly wrappers, three numerical load modes, distance kernels and four separate feed timing kernels. [run_mma_sync_hmma.py](../../../probes/pro6000/run_mma_sync_hmma.py) constructs all tile cases and cycle measurements. Use this full source instead of reconstructing fragment registers from an abbreviated example.

```sh
work=$(mktemp -d /tmp/fk-sm120-hmma-feed.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/mma_sync_hmma.cu probes/pro6000/run_mma_sync_hmma.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_mma_sync_hmma.py"
```

Compile annotation: `// fk-cuda-cflags: -arch=sm_120 -lineinfo`; original builder also applies `-O3 --use_fast_math`. CUDA 13 / PyTorch 2.14.1+cu130, one visible SM120 GPU; compile/run limits 180/60 seconds. Fresh directories preserve exclusive-created logs.

## Lane↔element mapping and numerical certification

For a full 32-lane warp, `g=lane>>2`, `t=lane&3`. Each A/B register packs two consecutive 16-bit values, low half first:

| Register | Logical elements |
|---|---|
| A a0 | A[g, 2t], A[g, 2t+1] |
| A a1 | A[g+8, 2t], A[g+8, 2t+1] |
| A a2 | A[g, 8+2t], A[g, 9+2t] |
| A a3 | A[g+8, 8+2t], A[g+8, 9+2t] |
| B b0 | B[2t,g], B[2t+1,g] |
| B b1 | B[8+2t,g], B[9+2t,g] |
| C/D c0,c1 | C/D[g,2t], C/D[g,2t+1] |
| C/D c2,c3 | C/D[g+8,2t], C/D[g+8,2t+1] |

A is row-major; B's logical row-major host input is stored column-major before upload. The `ldmatrix.x4` A-address mapping is row `(lane&7)+((lane>>3)&1)*8`, half-column `(lane>>4)*8` in the 16×16 b16 tile. The output mapping is identical for FP16 and BF16 variants, with FP32 accumulation.

Twenty-five fixed cases include A/B/C row and column ramps, upper/lower K-half tests, 16 k-slice basis cases and signed dense matrices. Two dtypes × three numerical load modes = 150 tiles / 19200 outputs, exact zero error and intact output guards. The actual numerical mode0 obtains qa through direct shared scalar indexing: its two volatile LDS.128 reads into lo/hi are not used to construct qa. Therefore the 150-tile verdict certifies this mapping implementation, **not** the separate timed row-wise interleaving implementation for arbitrary matrix values. Numerical mode1 uses native-quad LDS.128 and mode2 uses ldmatrix.x4.

## Fact 1 — accumulator distance D

One CTA, 128/256 threads, nrep=1024, seven measured launches. The JSON labels these nominally 1/2 warps per SMSP; no hardware placement counter validates that mapping. “Normalized /2” below is arithmetic normalization of the 256-thread per-warp value, not a separately measured SMSP throughput. Cycles include loop control and compiler-generated instructions. BF16 D=3 was not measured.

| Type | D / SASS minD | Loop HMMA / MOV / total | 128 threads cyc/HMMA [min,max] | 256 threads cyc/HMMA per warp [min,max] | 256 normalized /2 |
|---|---|---|---|---|---|
| FP16 | 1 / 1 | 1 / 0 / 4 | 29.82 [29.81,29.84] | 33.03 [33.00,33.06] | 16.52 |
| FP16 | 2 / 2 | 2 / 0 / 6 | 23.08 [23.07,23.09] | 31.74 [31.72,31.85] | 15.87 |
| FP16 | 3 / 3 | 3 / 0 / 8 | 21.11 [21.11,21.12] | 31.93 [31.88,31.95] | 15.96 |
| FP16 | 4 / 4 | 4 / 2 / 12 | 20.59 [20.58,20.59] | 32.96 [32.95,32.97] | 16.48 |
| FP16 | 8 / 8 | 8 / 20 / 34 | 19.54 [19.54,19.54] | 33.73 [33.73,33.73] | 16.86 |
| BF16 | 1 / 1 | 1 / 0 / 4 | 29.83 [29.80,29.85] | 33.04 [33.03,33.07] | 16.52 |
| BF16 | 2 / 2 | 2 / 0 / 6 | 23.08 [23.07,23.09] | 31.78 [31.73,31.83] | 15.89 |
| BF16 | 4 / 4 | 4 / 2 / 12 | 20.59 [20.58,20.59] | 32.96 [32.95,32.97] | 16.48 |
| BF16 | 8 / 8 | 8 / 20 / 34 | 19.54 [19.54,19.54] | 33.73 [33.72,33.73] | 16.86 |

SM120 back-to-back D=1 observations are approximately 29.8 cycles. At 256 threads the best measured distance settings are D=2/3 (FP16) and D=2 (BF16); D=4/8 have more MOV and slightly higher normalized values. These correlations do not isolate MOV as the sole cause, nor establish a universal saturation distance or a throughput ratio to another GPU. No other architecture's cycle values are inherited.

## Fact 2 — shared-memory A-quad feed

Each loop iteration has two k16 steps × four accumulators = eight FP16 HMMA. Tables show static loop instructions; window MOV additionally counts one setup MOV. All compiled kernels have zero LDL/STL.

| Feed | Loop load | Loop MOV (window MOV) | Loop total / minD | 128 threads cyc/HMMA [min,max] | 256 per-warp cyc/HMMA [min,max] | 256 normalized /2 |
|---|---|---|---|---|---|---|
| Row-wise LDS.128, 80B pitch, interleaving | LDS.128×8 | 32 (33) | 53 / 1 | 34.544 [34.544,34.544] | 64.804 [64.748,64.899] | 32.402 |
| Quad-native LDS.128 | LDS.128×8 | 0 (1) | 24 / 4 | 26.136 [26.136,26.136] | 36.809 [35.975,37.633] | 18.404 |
| ldmatrix.x4, 80B pitch | LDSM.16.M88.4×8 | 0 (1) | 24 / 4 | 24.641 [24.641,24.641] | 37.535 [37.350,38.097] | 18.768 |
| ldmatrix.x4, 64B pitch | LDSM.16.M88.4×8 | 0 (1) | 24 / 4 | 64.017 [64.017,64.017] | 126.203 [126.169,128.004] | 63.101 |

At 256 threads, quad-native and 80B ldmatrix are 1.76× and 1.73× faster than the row-wise timing variant. The 64B ldmatrix variant is 2.60×/3.36× slower than 80B at 128/256 threads despite identical static loop counts and zero MOV. The 64B row progression revisits the same shared-bank subsets, consistent with a conflict-prone layout. This is a **measured pitch penalty plus address-pattern explanation**, not an NCU-measured bank-conflict count or proof that all time difference has a single cause.

## Gotchas

- FP16/BF16 PTX maps to `HMMA.16816.F32` / `HMMA.16816.F32.BF16`; `ldmatrix.x4` maps to `LDSM.16.M88.4`. Other MMA shapes, sparse forms and precision contracts are not certified.
- Row/column-ramp mapping checks and feed timing are separate kernels. Do not expand tile numeric certification to the timed feed paths' arbitrary-input correctness; especially numerical mode0's unused lo/hi loads do not certify its timing counterpart.
- Keep all warp lanes participating and use the exact tested shared alignment/layout. A zero-MOV stream does not imply a low-conflict layout; pitch remains observable.
- Static SASS counts are not dynamic execution or NCU metrics. “1/2 warps per SMSP” is a nominal label. No cross-architecture throughput-halving, full-SM peak or whole-GEMM/attention speedup follows.
- The report's seven-launch ranges are observed variation, not confidence intervals. Only one host clock sample (2295MHz SM, 12481MHz memory) was recorded during the run; it does not justify cycles-to-nanoseconds conversion or stable-clock claims.
- No sanitizer or NCU counters were run; fixed exact samples do not certify arbitrary floating-point error, dimensions, tails, alignment or race safety.

## Sources

- Certified [CUDA probe](../../../probes/pro6000/mma_sync_hmma.cu), [driver](../../../probes/pro6000/run_mma_sync_hmma.py), [execution log](../../../probes/pro6000/logs-014/execution.log): `PROBE PASS max_diff=0.0`.
- [All numeric/cycle results](../../../probes/pro6000/logs-014/results.json), [SASS](../../../probes/pro6000/logs-014/sass.log), [static counts](../../../probes/pro6000/logs-014/sass-counts.json), [parser audit](../../../probes/pro6000/logs-014/parser-audit.log), [source/tool hashes](../../../probes/pro6000/logs-014/local-hashes.json).
- Public PTX interface symbols used: `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, `ld.shared.v4.b32`, `clock64`.
