# cluster_launch_control_work_queue — cancel pending CTA work and claim it once

## Purpose

Let resident CTAs process declared-grid work by canceling pending launches and querying the canceled CTA identity, while verifying every logical item is processed exactly once.

## When needed (trigger)

A persistent work queue needs hardware-mediated work claiming instead of assuming every declared CTA physically launches. Distinguish observed launch count from grid size and do not generalize one occupancy setting to all workloads.

## Minimal runnable example

Use complete `clc_try_cancel`, `clc_query` and `clc_work_queue_k` in [tma_mbarrier_clc.cu](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py) and [reproduction command](tma_param_desc_inline_ptx.md). The source initializes an aligned response/barrier, publishes initialization, arms16 transaction bytes, issues cancellation, processes the current item, waits for response completion, queries success/CTA-x, fences/reconverges, and either exits or takes the returned item.

PTX uses `clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128`, `query_cancel.is_canceled` and `query_cancel.get_first_ctaid::x`. This sequence is a runtime certification beyond the earlier compile-only CLC probe.

## Observed runtime queue

SM120 device reports188SM. Grid declares2048 items,128 threads/CTA and65536 dynamic shared bytes/CTA to constrain occupancy in this experiment. Each item contains128 ints; output transform and atomic per-item claim counters are checked.

| Spin cycles/item | Repetitions | Physical CTA launches | Dynamically canceled/claimed items | Max items handled by one launched CTA | Every item exactly once |
|---:|---:|---|---|---|---|
| 4000 | 4 | 188,188,188,188 | 1860 each | 11 each | PASS |
| 0 | 4 | 188,188,188,188 | 1860 each | 11 each | PASS |

All2048 items have claim_count1 and exact output, max_diff0. Observed launch count matches188SM under this allocation; it is not a general guarantee of one launched CTA per SM or a proof of hardware placement. SASS emits UGETNEXTWORKID.SELFCAST×1, LDS.128×1 and PHASECHK×2; REG18,STACK0,LDL/STL0,120 static instructions.

## Gotchas

- Query the completed response before using the returned item id. Cancellation failure ends this worker's claiming loop; an unvalidated id must not be processed.
- A successfully canceled pending CTA's logical item must be handled exactly once by the claimant. Verify both counts and output, not just a final sum.
- The measured188 physical launches/1860 claims depend on device, dynamic shared allocation and scheduling. Do not bake them into a general queue or treat them as throughput numbers.
- Scope is the tested1D grid and protocol; no arbitrary clusters, priorities, preemption schedule, sanitizer, forward-progress theorem or performance gain is certified.

## Sources

- [Source](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py), [results](../../../probes/pro6000/logs-019/results.json), [SASS/resource counts](../../../probes/pro6000/logs-019/sass-counts.json), [run log](../../../probes/pro6000/logs-019/execution.log): `PROBE PASS max_diff=0.0`.
- Public PTX interfaces: `clusterlaunchcontrol.try_cancel`, `clusterlaunchcontrol.query_cancel`, `mbarrier.arrive.expect_tx`, `fence.mbarrier_init.release.cluster`.
