# mbarrier_ring_unrolled_const_addr — unroll scope and immediate barrier offsets

## Purpose

Compare unrolling one S-slot round with fully unrolling fixed K24, while auditing whether barrier operands actually become constant/immediate addresses.

## When needed (trigger)

A ring retains address/index bookkeeping or IMAD.HI despite source unrolling; inspect emitted PHASECHK offsets and code size rather than assuming the loop was fully specialized.

## Minimal runnable example

Use complete shape2/shape3 variants of `mbarrier_ring_shape_k` in [tma_mbarrier_clc.cu](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py), and [reproduction command](tma_param_desc_inline_ptx.md). [Rolled-loop entry](mbarrier_ring_rolled_loop.md) supplies the same-work rolled comparisons and phase cautions.

## Static and measured observations

All rows REG27/STACK0/LDL0/STL0, fixed K24 outputs exact. Shape2 handles K23 correctly; full unroll is specialized to K24 and was **not** tested at K23.

| S | Form | IMAD.HI | PHASECHK total/immediate | Whole static count | Producer cycles/beat [min,max] | Consumer cycles/beat [min,max] |
|---|---|---:|---|---:|---|---|
| 3 | unroll by S | 1 | 12/6 | 296 | 220.75 [212.71,220.79] | 239.46 [232.92,239.50] |
| 3 | full unroll K24 | 0 | 50/32 | 600 | 205.96 [205.92,205.96] | 233.33 [233.04,233.54] |
| 4 | unroll by S | 0 | 16/10 | 344 | 171.79 [171.63,176.29] | 192.54 [192.38,192.67] |
| 4 | full unroll K24 | 0 | 50/36 | 600 | 162.08 [157.88,163.58] | 188.29 [184.00,189.08] |

Full unroll is lowest in this fixed table but increases static code to600 instructions. S3 round unroll still has IMAD.HI. Neither immediate offsets nor greater code size predict a universal gain; the ring buffering and compiler schedule matter.

## Gotchas

- Do not run the K24 specialization on other K while claiming the dynamic-form certification. Tail/nondivisible behavior is separately validated only for shapes0/1/2.
- Immediate PHASECHK count is a static spelling fact, not NCU dynamic wait count or memory-traffic reduction.
- These cycle windows include handshakes and scheduling. No sanitizer, instruction-cache experiment, arbitrary S/K or end-to-end operator speedup is certified.

## Sources

- [Source](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py), [results](../../../probes/pro6000/logs-019/results.json), [SASS/resource counts](../../../probes/pro6000/logs-019/sass-counts.json), [parser audit](../../../probes/pro6000/logs-019/parser-audit.log).
- Public interfaces: `#pragma unroll`, CTA mbarrier parity wait/arrive, `clock64`.
