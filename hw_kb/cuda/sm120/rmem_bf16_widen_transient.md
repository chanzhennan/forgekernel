# rmem_bf16_widen_transient — hoisting, repeated widening and register caps

## Purpose

Inspect whether BF16 values widened at multiple use sites stay live in FP32, are recomputed, or spill when launch bounds constrain registers.

## When needed (trigger)

A register cap is expected to induce cheap recomputation, or identical volatile assembly is expected to force two distinct widenings. Inspect actual SASS/resources and compare fixed outputs before applying either assumption.

## Minimal runnable example

Use complete `rmem_bf16_widen_k<kWidenMode>` in [pdl_ilp_rmem.cu](../../../probes/pro6000/pdl_ilp_rmem.cu) and [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py); full-suite staging is in [PDL](pdl_griddepcontrol_launch.md). The standalone stressor has two BF16 x use sites and row-invariant weight w; it is not a generated operator algorithm recipe. Opaque uses identical volatile shl/and assembly at sites; split uses prmt at one x site and shl/and at the other, plus a late weight load. Capped applies `__launch_bounds__(128,12)` versus uncapped variants' `(128,4)`.

## Observed resources, lowering and cycles

6016 rows×1024 BF16 columns,188 blocks,15 launches. All four variants' final packed outputs are bitwise identical to naive on the tested inputs. Counts are whole-function static audit metrics.

| Variant | REG | STACK bytes | LDL/STL | Static instructions | Widen audit metric / PRMT / SHF / LOP3 | Cycles/row [min,max] |
|---|---:|---:|---|---:|---|---|
| naive C++ | 95 | 0 | 0/0 | 328 | 80 /0 /45 /35 | 3271.25 [2828.25,3880.88] |
| opaque identical volatile asm | 71 | 0 | 0/0 | 328 | 80 /0 /45 /35 | 3517.13 [3152.13,4410.88] |
| split prmt+shl/and, late w | 80 | 0 | 0/0 | 360 | 112 /32 /30 /35 | 3427.38 [3112.13,3836.25] |
| capped naive | 40 | 184 | 46/46 | 424 | 83 /0 /47 /36 | 4428.50 [4024.0,5161.38] |

Every variant has F2FP×16. The original audit's “widen_ops” field sums SHF/LOP3/PRMT plus IMAD.U32 and IMAD.SHL.U32. Split112 includes PRMT32+SHF30+LOP335+IMAD15, not112 unique scalar conversions. Address/control work can share those opcode categories; treat it as the defined audit metric, not exact semantic conversion count.

Naive keeps hoisted w FP32 copies and merges x widening sites. Opaque reduces registers but identical volatile text does not prevent ptxas merging x. Split preserves32 PRMT in addition to other widening work, consistent with distinct spellings preventing that merge; the late weight load is another changed variable. Capped spills rather than switching to the hoped-for recomputation, and median cost is1.35× naive. Lower REG is not automatically faster: naive is fastest by these medians despite REG95.

## Gotchas

- A volatile assembly block is not a guaranteed ptxas no-CSE/no-hoisting boundary for identical arithmetic across sites. Check the exact current binary.
- Register caps affect occupancy/resource choices and can introduce local-memory traffic. This one capped variant is negative evidence against assuming recomputation, not a theorem that caps always spill.
- Cycle ranges are substantial and overlap for the three non-spilling variants; medians do not establish a universal ranking or confidence interval. Do not claim opaque/split outperform naive here.
- Packed output equality can hide differences in intermediate FP32 values. Only fixed final BF16 outputs were compared; no arbitrary RMSNorm numerical contract or exact-intermediate equivalence is established.
- No sanitizer, NCU dynamic traffic/occupancy counters, universal compiler behavior or production performance claim.

## Sources

- [Source](../../../probes/pro6000/pdl_ilp_rmem.cu), [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py), [results](../../../probes/pro6000/logs-018/results.json), [SASS](../../../probes/pro6000/logs-018/sass.log), [audit metrics](../../../probes/pro6000/logs-018/sass-counts.json), [audit implementation](../../../probes/pro6000/audit_pdl_ilp_rmem.py), [resources](../../../probes/pro6000/logs-018/res-usage.log), [hashes](../../../probes/pro6000/logs-018/local-hashes.json).
- Public interfaces: `prmt.b32`, `shl.b32`, `and.b32`, `cvt.rn.bf16x2.f32`, `asm volatile`, `__launch_bounds__`.
