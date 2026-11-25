# merge_face_lds128_read_map — LDS.128 phase mapping and row pitch

## Purpose

Compare three 16-row shared-face read mappings while holding the logical face data and STS.64 initialization fixed.

## When needed (trigger)

A sequence of LDS.128 reads has high cycle cost despite unchanged data and zero spills. Compare padding with a different lane-to-row/chunk map before assuming an instruction-width problem.

## Minimal runnable example

Complete tested `merge_face_lds128_k<kMode>` is in [smem_atoms_swizzle.cu](../../../probes/pro6000/smem_atoms_swizzle.cu); [driver](../../../probes/pro6000/run_smem_atoms_swizzle.py) checks face values and cycles. Reproduce using the full-source staging command in [matrix atom exchange](smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md). The three maps use `t'=threadIdx.x&127`:

| Variant | Row / chunk | Pitch in floats |
|---|---|---|
| V0 | row=t'%16, ch=t'/16 | 64 (256 bytes) |
| V1 | row=t'%16, ch=t'/16 | 68 (+16-byte padding) |
| V2 | row=t'/8, ch=t'%8 | 64 (no padding) |

The eight load addresses span four faces and two 128-byte halves: `face + ww*16*P + row*P + (ch+8*h)*4`, then `ld.shared.v4.f32`. Write setup uses `st.shared.v2.f32`. Use the complete source for synchronization and dynamic feedback, rather than just these address expressions.

## Observations

512 iterations, 15-launch medians; cycles/iter cover eight LDS.128 and accumulation/control. All variants return the same 4096 logical face floats bitwise. This verifies the face image, not every timed load's accumulated result (that accumulator is not normally returned).

| Map | 128T cycles/iter | 256T cycles/iter | Speed ratio vs V0 (128/256) | Per LDS.128 cycles (128/256) |
|---|---:|---:|---|---|
| V0 P64 | 1024.24 | 2047.65 | 1 /1 | 128.03 /255.96 |
| V1 P68 | 202.04 | 290.62 | 5.07 /7.05 | 25.25 /36.33 |
| V2 P64 | 185.88 | 283.45 | 5.51 /7.22 | 23.23 /35.43 |

Whole-function static SASS: V0/V2 688 instructions, V1 496; all have STS.64×16, LDS.128×56, FADD.FTZ×227. LOP3 counts are70/11/70. All nine probe kernels have zero LDL/STL. These are static emitted counts, not eight runtime loads multiplied by iterations.

## Gotchas

- The P64 row-map address pattern is described as 8-way conflict-prone; P68 changes bank phase, and V2 spreads the phase across a contiguous 128-byte row. NCU returned exit1 `ERR_NVGPUCTRPERM`, so **no measured dynamic bank-conflict count** establishes an exact conflict multiplier or sole-cause attribution.
- At 256 threads the source uses `(warp&3)` for initialization, so warps separated by four write the same face locations with the same values. The byte check passed, but this is overlapping initialization, not certified race freedom; no sanitizer was run. Do not copy that ownership pattern into a concurrent writer design without fixing ownership and revalidating.
- The 4096-float check reads the face image after the timed sequence. It does not prove the eight-load accumulator mapping numerically equivalent across variants. Timing and image correctness are separate facts.
- Padding costs storage; changing lane ownership may add work elsewhere. No whole-operator benefit, arbitrary pitch/stride safety or universal optimal map is certified.

## Sources

- [Certified source](../../../probes/pro6000/smem_atoms_swizzle.cu), [driver](../../../probes/pro6000/run_smem_atoms_swizzle.py), [results](../../../probes/pro6000/logs-016/results.json), [execution](../../../probes/pro6000/logs-016/execution.log): `PROBE PASS max_diff=0.0`.
- [SASS counts](../../../probes/pro6000/logs-016/sass-counts.json), [NCU permission failure](../../../probes/pro6000/logs-016/ncu_probe.json), [parser audit](../../../probes/pro6000/logs-016/parser-audit.log), [source hashes](../../../probes/pro6000/logs-016/local-hashes.json).
- Public PTX interfaces: `ld.shared.v4.f32`, `st.shared.v2.f32`, `clock64`, `__syncthreads`.
