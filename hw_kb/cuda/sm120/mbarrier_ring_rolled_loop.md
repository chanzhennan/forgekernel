# mbarrier_ring_rolled_loop — modulo versus running slot counter

## Purpose

Keep a producer/consumer shared ring correct across slot reuse and compare non-power-of-two modulo with an explicit running slot counter.

## When needed (trigger)

S=3 indexing generates IMAD.HI, or a nondivisible work count breaks slot/phase progression. Fewer index instructions are not sufficient evidence of a faster ring.

## Minimal runnable example

Use full `mbarrier_ring_shape_k<S,shape>` and its producer/consumer beat helpers in [tma_mbarrier_clc.cu](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py) and [reproduction command](tma_param_desc_inline_ptx.md). Preserve empty/full parity, transaction-byte accounting, consumption and slot reuse; do not extract index arithmetic alone.

## Rolled measurements

All fixed K24 tests return exact outputs; rolled forms additionally pass K23 for both S. REG27, STACK0, LDL/STL0 in every form. Producer and consumer clock windows are reported separately; these are not whole-kernel latency.

| S | Form | IMAD.HI | PHASECHK total/immediate | Whole static count | Producer cycles/beat | Consumer cycles/beat |
|---|---|---:|---|---:|---:|---:|
| 3 | k%3 | 1 | 4/0 | 184 | 210.38 | 235.79 |
| 3 | running counter | 0 | 4/0 | 184 | 221.00 | 245.13 |
| 4 | k%4 | 0 | 4/0 | 184 | 163.67 | 189.58 |
| 4 | running counter | 0 | 4/0 | 184 | 163.71 | 188.75 |

The running counter removes IMAD.HI for S3 but is slower in this measured pair. Do not claim that removing modulo alone improves performance. S4 generally lowers cycles in this workload; it also changes ring depth, available buffering and scheduling, not just divisor arithmetic. The reported approximately20–22% reduction applies to selected comparisons, not a universal ratio across all forms. See [unrolled forms](mbarrier_ring_unrolled_const_addr.md).

## Gotchas

- Carry phase with slot reuse, not merely the low bit of global work index. K23 tests matter because K is not divisible by S.
- Static PHASECHK counts include compiler duplication; they are not a count of runtime failed polls.
- No sanitizer, arbitrary ring depth/producer speed, whole-operator gain or general instruction-causality claim is certified.

## Sources

- [Source](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py), [results](../../../probes/pro6000/logs-019/results.json), [SASS counts](../../../probes/pro6000/logs-019/sass-counts.json), [run log](../../../probes/pro6000/logs-019/execution.log): `PROBE PASS max_diff=0.0`.
- Public PTX interfaces: CTA mbarrier wait/arrive/expect_tx and `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes`.
