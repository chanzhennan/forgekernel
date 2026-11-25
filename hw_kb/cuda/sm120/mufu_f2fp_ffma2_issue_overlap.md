# mufu_f2fp_ffma2_issue_overlap — SM120 issue, dependency-chain and mixed-issue observations

> GPU-certified CUDA probe 012: 240 timing/numerical calls, 737280 outputs, 8 packing cases. `PROBE PASS max_diff=5.960464e-08`; pure conversion/BF16/F32-pair paths have zero error. All 16 compiled kernels have zero LDL/STL. Cycle readings include loop control and compiler-generated instructions. No NCU pipeline attribution, sanitizer or whole-operator speedup is certified.

## Purpose

Measure independent-chain issue cost, dependent-chain cost and overlap of `MUFU.EX2`, BF16 packing `F2FP`, native packed-BF16 FMA and the actual SM120 lowering of packed-FP32 FMA. Do not assume another architecture's packed-FP32 SASS spelling or cycle ledger applies here.

## When needed (trigger)

- An exp2/packing/scaling segment needs an instruction-class ledger rather than a guessed MUFU-only floor.
- `fma.rn.ftz.f32x2` unexpectedly emits scalar `FFMA.FTZ` or MOV-heavy code; inspect the real loop before treating packed PTX as one issued instruction.
- Choose between packed BF16 arithmetic and two FP32 results only when their different numerical semantics are acceptable; this measurement is not permission to change precision silently.
- Check `cvt.rn.bf16x2.f32` lane order, RN ties, subnormals and selected NaN encodings using bitwise evidence.

## Minimal runnable example

Use the complete certified [mufu_f2fp.cu](../../../probes/pro6000/mufu_f2fp.cu) and [run_mufu_f2fp.py](../../../probes/pro6000/run_mufu_f2fp.py). The source contains `pipe_k<kMu,kCv,kBf,kF2,kLat>`, `seg_k<kUseBf16>`, and the separate bitwise packing kernel. These tested helpers are reproduced verbatim:

```cpp
__device__ __forceinline__ float ex2a(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t cvt_pk(float hi, float lo) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint64_t ffma2(uint64_t a, uint64_t b, uint64_t c) {
  uint64_t d;
  asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c));
  return d;
}
```

The full source supplies includes, launch guards and `// fk-cuda-cflags: -arch=sm_120 -lineinfo`. Reproduce with CUDA 13 / PyTorch 2.14.1+cu130 in a fresh directory:

```sh
work=$(mktemp -d /tmp/fk-sm120-mufu-f2fp.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/mufu_f2fp.cu probes/pro6000/run_mufu_f2fp.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_mufu_f2fp.py"
```

## Measurement contract and SM120 lowering

One CTA, 128 or 256 threads, 1024 iterations, 16 channels. Each setting has one warmup and seven measured launches; variant order alternates, each warp lane zero records clock64 difference, and results use launch warp medians. The dataset calls the thread counts nominally 1/2 warps per SMSP; no per-SMSP placement counter was measured, so tables use **128/256 threads**, not proven placement. Ranges are observed launch variation, not confidence intervals.

On this SM120 compilation, 16 PTX `fma.rn.ftz.f32x2` operations lower to **32 scalar `FFMA.FTZ`**, not a native `FFMA2`: the issue loop additionally has one constant-building `HFMA2` and four MOV. This is the key spelling difference from the SM100 packed-FP32 recipe; no SM100 cycle number is imported. `fma.rn.bf16x2` instead emits native `HFMA2.BF16_V2`. Mixing packed-FP32 with F2FP emits 24 MOV and negative overlap in this probe, while packed-BF16 with F2FP needs no such MOV and overlaps well. This is observed lowering, not a universal impossibility claim for other operands or compilers.

## Single-class cycles and static SASS

Each issue iteration performs 16 PTX operations on independent channels. Dependent mode updates channel zero 16 times; “hop” divides the measured iteration by 16 and still includes loop overhead. MUFU implements `ex2a(-x)` and includes negating FADD. Control×3 means UIADD3, UISETP, BRA.U.

| Class | 128 threads cycles/iter [min,max]; per PTX op | 256 threads cycles/iter [min,max]; per PTX op | Dependent cycles/hop 128 / 256 (cycles/iter) | Issue-loop static SASS |
|---|---|---|---|---|
| MUFU.EX2 + negation | 156.30 [156.28,156.30]; 9.77 | 281.13 [281.08,281.16]; 17.57 | 24.08 / 24.12 (385.30 / 385.97) | 35: MUFU×16, FADD.FTZ×16, control×3 |
| F2FP.BF16.F32.PACK_AB | 43.31 [43.27,43.32]; 2.71 | 65.96 [65.85,66.00]; 4.12 | 4.52 / 4.62 (72.32 / 73.99) | 19: F2FP×16, control×3 |
| HFMA2.BF16_V2 | 42.04 [42.04,42.06]; 2.63 | 70.02 [70.01,70.05]; 4.38 | 4.44 / 4.50 (71.04 / 72.06) | 19: HFMA2.BF16_V2×16, control×3 |
| fma.rn.ftz.f32x2 | 53.04 [53.04,53.07]; 3.32/pair (1.66/FFMA) | 88.02 [87.96,88.06]; 5.50/pair (2.75/FFMA) | 5.07 / 5.44 (81.04 / 87.06) | 40: FFMA.FTZ×32, MOV×4, HFMA2×1, control×3 |

Dependent MUFU loop histogram contains 16 FADD and 16 MUFU (35 total); dependent FP32-pair loop has 32 FFMA, one HFMA2, one MOV and control×3 (37 total). No claim of an overhead-free intrinsic latency is made.

## Pairwise mixed issue

`overlap=(Ta+Tb-Tab)/(Ta+Tb-max(Ta,Tb))`. Values near one mean this measured mix is close to the larger standalone cost; values above one are not proof of more than full pipeline overlap, and values below zero mean slower than the sum. Pipe sharing requires separate NCU evidence.

| Mix | 128 threads: Tab / sum / max → overlap | 256 threads: Tab / sum / max → overlap | Loop static SASS |
|---|---|---|---|
| MUFU + F2FP | 156.35 / 199.61 / 156.30 → 1.00 | 279.01 / 347.09 / 281.13 → 1.03 | 51: MUFU×16,FADD×16,F2FP×16,control×3 |
| MUFU + HFMA2.BF16_V2 | 165.03 / 198.34 / 156.30 → 0.79 | 279.95 / 351.15 / 281.13 → 1.02 | 51: MUFU×16,FADD×16,HFMA2.BF16_V2×16,control×3 |
| F2FP + HFMA2.BF16_V2 | 53.04 / 85.35 / 43.31 → 0.77 | 85.03 / 135.98 / 70.02 → 0.77 | 35: F2FP×16,HFMA2.BF16_V2×16,control×3; no MOV |
| MUFU + FP32 pair | 159.03 / 209.34 / 156.30 → 0.95 | 288.47 / 369.16 / 281.13 → 0.92 | 94: MUFU×16,FADD×16,FFMA.FTZ×32,MOV×26,HFMA2×1,control×3 |
| F2FP + FP32 pair | 100.05 / 96.36 / 53.04 → -0.09 | 176.04 / 153.98 / 88.02 → -0.33 | 76: F2FP×16,FFMA.FTZ×32,MOV×24,HFMA2×1,control×3 |

## 2:1:1 mixed segment

Each iteration contains 16 MUFU + 8 F2FP + 8 packed-BF16 or packed-FP32 operations. Standalone sum is `Tmu + 0.5*Tcv + 0.5*Tscale`.

| Segment | 128 threads: measured / MUFU / standalone sum; delta | 256 threads: measured / MUFU / standalone sum; delta | Loop static SASS |
|---|---|---|---|
| BF16 pair | 158.35 / 156.30 / 198.97; +2.05 | 279.79 / 281.13 / 349.12; -1.34 | 51: MUFU×16,FADD×16,F2FP×8,HFMA2.BF16_V2×8,control×3 |
| FP32 pair | 156.39 / 156.30 / 204.47; +0.09 | 281.76 / 281.13 / 358.13; +0.63 | 64: MUFU×16,FADD×16,F2FP×8,FFMA.FTZ×16,MOV×4,HFMA2×1,control×3 |

## N2 bitwise BF16 packing

`cvt_pk(hi,lo)` puts the rounded first operand in bits31:16 and second in bits15:0. Eight tested pairs have zero mismatches. Individual tested facts:

- Normal values: 1.0→0x3F80, 0.5→0x3F00, -2.5→0xC020, 0.25→0x3E80, -0.125→0xBE00.
- RN ties: FP32 0x3F808000→BF16 0x3F80; 0x3F818000→0x3F82.
- Subnormals are not blanket-flushed by this conversion: 0x00018000→0x0002; 0x00008000→0x0000 (RN tie). Do not confuse this with the FTZ MUFU/FMA operations.
- +0/-0 preserve 0x0000/0x8000; +Inf/-Inf produce 0x7F80/0xFF80.
- Tested quiet NaN 0x7FC00001 and signaling NaN 0x7F800001 both canonicalize to 0x7FFF. This certifies these bit patterns, not all NaN payload/sign policies.

## Gotchas

- Packed FP32 PTX is not synonymous with one native packed-FP32 SASS instruction on SM120. Inspect the actual loop, including MOV/constant construction. The extra MOV accompanies the observed negative-overlap case; no isolated causal intervention proved MOV alone is its cause.
- BF16 and FP32-pair arithmetic differ in precision. Native HFMA2 overlap does not justify changing an operator's accuracy contract.
- Cycles include loop control, compiler scheduling and MUFU input negation. SASS counts are static, not dynamic NCU counts. No pipeline-resource identity, full-SM saturation, end-to-end speedup or generic instruction latency is certified.
- Timed checks use the fixed initial values and recurrence in the driver, not arbitrary inputs. Pure F2FP/BF16/FP32-pair numerical error is zero; MUFU-containing results have maximum absolute error 5.960464477539063e-08. N2 is a separate bitwise test.
- Sanitizer was not run. Two host clock samples report 2295/2302 MHz SM and 12481 MHz memory; these are not synchronized to device timestamp intervals. No cycles-to-nanoseconds conversion or stable-clock guarantee.

## Sources

- Certified [CUDA probe](../../../probes/pro6000/mufu_f2fp.cu), [driver](../../../probes/pro6000/run_mufu_f2fp.py), [execution log](../../../probes/pro6000/logs-012/execution.log): `PROBE PASS max_diff=5.960464e-08`.
- [All cycle/numerical results](../../../probes/pro6000/logs-012/results.json), [SASS](../../../probes/pro6000/logs-012/sass.log), [static counts](../../../probes/pro6000/logs-012/sass-counts.json), [parser audit](../../../probes/pro6000/logs-012/parser-audit.log), [source hashes](../../../probes/pro6000/logs-012/local-hashes.json).
- Public CUDA/PTX interface symbols used by this probe: `ex2.approx.ftz.f32`, `cvt.rn.bf16x2.f32`, `fma.rn.bf16x2`, `fma.rn.ftz.f32x2`, `clock64`.
