# rmem_array_runtime_index_local_frame — local frames despite low register usage

## Purpose

Recognize runtime-indexed small arrays that lower to a local-memory stack frame even when register usage is low, and compare two tested ways to remove the table/frame.

## When needed (trigger)

Resource usage shows STACK and SASS LDL/STL despite REG far below the nominal limit. Do not assume every local frame is caused by excessive live-register pressure or that every runtime lookup must spill.

## Minimal runnable example

Use `rmem_local_frame_k<kMode>` in [pdl_ilp_rmem.cu](../../../probes/pro6000/pdl_ilp_rmem.cu) and [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py); full-suite reproduction is in [PDL](pdl_griddepcontrol_launch.md). T builds and reads a runtime-indexed four-record table; K consumes through a scalar cursor; U unrolls both writes and reads at constant indices with guards; P fills16 constant slots and performs a single runtime-indexed read.

## Resource and cycle evidence

256 iterations,15 launches; original `cuobjdump -res-usage` and static SASS audit:

| Variant | REG | STACK bytes | LDL/STL | Static instructions | Cycles/iteration [min,max] | Output relationship |
|---|---:|---:|---|---:|---|---|
| T:runtime table | 21 | 48 | 6/3 | 112 | 1638.05 [1636.87,1638.48] | baseline |
| K:scalar cursor | 18 | 0 | 0/0 | 64 | 1301.04 [1298.84,1301.22] | bitwise equal to T |
| U:unroll both sides+guard | 78 | 0 | 0/0 | 664 | 1429.43 [1427.42,1431.22] | bitwise equal to T |
| P:one runtime read of16 slots | 34 | 0 | 0/0 | 480 | 78.34 [78.16,78.44] | different diagnostic workload |

K/U are1.26×/1.15× faster than T in this probe. P is a counterexample to “runtime index always spills”; it is not a semantic replacement or a20× speedup over T, because its work differs. Register-selection-tree lowering avoids a local frame in P. Whole-function counts do not equal dynamic operations per iteration.

## Gotchas

- Low REG21 did not prevent a48-byte local frame. Inspect both stack/resource metadata and LDL/STL, then the indexing pattern.
- U must make both producer and consumer indices compile-time constants; unrolling one side alone is not certified. It uses more registers and code than K, so “no spill” does not mean optimal.
- K changes storage/dataflow to consume values as produced. Only the fixed cases with bitwise equality establish its tested semantic equivalence; do not discard a table needed for future reuse.
- No arbitrary table size, irregular indices, compiler version, occupancy optimum, sanitizer or whole-operator gain is certified. Keep P's distinct task separate from equal-work comparisons.

## Sources

- [Source](../../../probes/pro6000/pdl_ilp_rmem.cu), [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py), [results](../../../probes/pro6000/logs-018/results.json), [SASS counts](../../../probes/pro6000/logs-018/sass-counts.json), [resource usage](../../../probes/pro6000/logs-018/res-usage.log), [execution](../../../probes/pro6000/logs-018/execution.log), [hashes](../../../probes/pro6000/logs-018/local-hashes.json).
- Public interfaces: CUDA C++ local arrays, `#pragma unroll`, `clock64`, `cuobjdump` resource usage.
