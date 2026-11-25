# softmax_segment_ilp — named-barrier placement, max spelling and byte-load width

## Purpose

Inspect independent softmax-like segments at emitted-code level: source placement around a named arrival, maximum-reduction spelling and aligned shared byte flags.

## When needed (trigger)

Moving register arithmetic across bar.arrive appears ineffective, max lowering uses compare/select chains, or sixteen adjacent shared bytes scalarize into LDS.U8 and PRMT. These are separate mechanism probes, not a complete softmax algorithm recipe.

## Minimal runnable example

Use complete `softmax_handoff_k`, `softmax_ilp_k`, `softmax_byte_flags_k` in [pdl_ilp_rmem.cu](../../../probes/pro6000/pdl_ilp_rmem.cu), [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py), and the full-suite staging command in [PDL](pdl_griddepcontrol_launch.md). Exact PTX and named-barrier participation are in that source; do not reconstruct a partial barrier protocol from timing tables.

## Named-barrier placement

Writing32 register scaling operations before or after `bar.arrive 1,256` generates identical audited SASS streams for these two variants:160 static instructions, REG48, STACK0, no LDL/STL, BAR.ARV at audited index60, one FMUL and one MUFU before it. Output difference0. This demonstrates source order did not pin arithmetic in this compilation, not permission to reorder shared/global memory around synchronization.

## Max and ILP table

512 iterations,15 launches. Whole-function opcode counts are static, not dynamic pipe occupancy.

| Variant | REG/STACK | Static count | Key max instructions | Cycles/iteration [min,max] | Numerical difference vs ternary |
|---|---|---:|---|---|---|
| Ternary max, one chain | 35/0 | 336 | FSETP45,FSEL45,FMNMX3 | 323.95 [323.93,324.01] | 0 |
| fmaxf, one chain | 35/0 | 288 | FMNMX48,FSETP0,FSEL0 | 248.96 [248.93,248.98] | 0 |
| fmaxf, four chains | 42/0 | 288 | FMNMX48,FSETP0,FSEL0 | 252.95 [252.85,252.96] | abs .052978515625; rel3.236466e-5 |

The fmaxf path is1.30× faster than ternary for these fixed inputs. Four chains are not faster than one here and change summation order. Original r1 absolute tolerance1e-4 failed; r2 uses total-sum feedback and a documented relative tolerance1e-4. Do not call this variant bitwise equivalent or hide the .05298 absolute difference. SASS shows two-input FMNMX, not FMNMX3. No hardware queue/pipe-counter evidence identifies the cause of the four-chain outcome.

## Shared16-byte flags

| Spelling | REG/STACK | Static count | Key loads/conversions | Cycles/iteration [min,max] |
|---|---|---:|---|---|
| Runtime byte offset | 33/0 | 336 | LDS.U8×80,PRMT×78,LDS.128×0 | 176.43 [176.40,176.47] |
| Compile-provable aligned offset | 18/0 | 152 | LDS.U8×0,LDS.128×3,PRMT×21 | 11.74 [11.71,11.74] |
| Explicit uint4 | 27/0 | 224 | LDS.U8×0,LDS.128×1,SHF×37 | 11.78 [11.74,11.79] |

Fixed outputs agree exactly; aligned alternatives are about15× faster in this complete segment probe. This does not mean one LDS.128 is universally15× faster than one byte load: address/conversion/control instructions also differ.

## Gotchas

- Preserve named-barrier count256 and participating-thread roles from the tested source. An arrive is not a compiler barrier for independent register arithmetic; no arbitrary memory reordering is certified.
- Byte loads require real alignment/address-range correctness; explicit uint4 is not a license to read an unaligned or undersized buffer.
- Four-chain numerical tolerance is a tested decision, not a universal relaxation for generated operators. Special floating-point values and arbitrary shapes are not covered.
- No sanitizer, NCU pipeline attribution or end-to-end softmax performance was measured. The overall probe verdict's3.236466e-5 is a relative error for this subgroup, not an absolute error bound for all outputs.

## Sources

- [Source](../../../probes/pro6000/pdl_ilp_rmem.cu), [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py), [results](../../../probes/pro6000/logs-018/results.json), [SASS](../../../probes/pro6000/logs-018/sass.log), [counts](../../../probes/pro6000/logs-018/sass-counts.json), [resource usage](../../../probes/pro6000/logs-018/res-usage.log), [r1 failure](../../../probes/pro6000/logs-018/execution-r1-fail.log), [parser audit](../../../probes/pro6000/logs-018/parser-audit.log).
- Public interfaces: `bar.arrive`, `bar.sync`, `fmaxf`, `uint4`, `clock64`.
