# ldg_prologue_mov_cctl — zero-fill prologue versus clamped addresses

## Purpose

Determine whether removing register-zero initialization before register-fed MMA actually helps, rather than assuming an earlier first HMMA improves runtime.

## When needed (trigger)

Many zero writes precede HMMA after predicated global loads. **Anti-trigger:** many out-of-bounds lanes/warps would skip loads; clamping makes them perform real loads and may be slower. Do not apply this transformation where clamped values contribute to valid reductions or B operands.

## Minimal runnable example

Use the complete successful-r2 `ldg_prologue_mma_k` in [codegen_lowering_opts.cu](../../../probes/pro6000/codegen_lowering_opts.cu) and [driver](../../../probes/pro6000/run_codegen_lowering_opts.py); reproduce with the staging command in [shared addressing](smem_shared_window_lds_addressing.md).

The tested clamp is `rc = row - (row >= M) * (row - (M - 1))`. Eight `ld.global.nc.v8.b32` loads feed16 HMMA instructions; the r2 B operand is a fixed valid packed half value `0x38003800`, independent of out-of-bounds A rows. Only valid output rows are stored. Exact PTX zero initialization/predicate/load constraints are in the linked source.

## Static and cycle evidence

| Variant | First HMMA index in original audit | Segment P zero-register writes | Whole static instructions | M64 cycles | M96 cycles | M128 cycles |
|---|---:|---:|---:|---:|---:|---:|
| Predicated zero-fill | 59 | 52 | 192 | 961.0 | 1359.25 | 1449.5 |
| Arithmetic clamp | 42 | 0 | 160 | 1434.5 | 1466.25 | 1473.75 |

Valid outputs agree with zero-fill at M64/96/128, `max_diff=0.0`. The52 count is zeroed register destinations under the original audit, not necessarily52 instructions (CS2R can zero multiple registers). Both variants have zero LDL/STL. Fewer static instructions and earlier HMMA did not yield a measured gain here; M64 clamp is about1.49× slower, M96 about1.08× slower. Predicated-off loads skip their operation; clamp uses valid M−1 addresses and introduces extra real loading work. No dynamic NCU transaction count was obtained.

## Gotchas

- Critical semantic restriction: clamped lanes may affect only output rows ultimately discarded by guards. They must not enter a valid row's K reduction, shared reduction, or B operand. First r1 violated this and produced diff160.0; the preserved failed log is direct counterevidence to unconditional clamping.
- The successful r2 fixed B independently. Its equality is a comparison against zero-fill for fixed cases, not arbitrary MMA-input semantics or a production replacement proof.
- Consider clamp only after profiling and same-input measurement show the zero-write prologue, rather than extra memory traffic, is limiting. This probe contains no measured winning clamp workload.
- No cache-policy optimum, CCTL gain, sanitizer, NCU stall attribution or whole-operator speedup is certified. Static counts cannot substitute for dynamic cost.

## Sources

- [Successful source](../../../probes/pro6000/codegen_lowering_opts.cu), [driver](../../../probes/pro6000/run_codegen_lowering_opts.py), [results](../../../probes/pro6000/logs-017/results.json), [run](../../../probes/pro6000/logs-017/execution.log): `PROBE PASS max_diff=0.0`.
- [r1 numerical failure](../../../probes/pro6000/logs-017/execution-r1-fail.log), [SASS counts](../../../probes/pro6000/logs-017/sass-counts.json), [SASS](../../../probes/pro6000/logs-017/sass.log), [parser audit](../../../probes/pro6000/logs-017/parser-audit.log).
- Public PTX symbols:predicated `ld.global.nc.v8.b32`, `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
