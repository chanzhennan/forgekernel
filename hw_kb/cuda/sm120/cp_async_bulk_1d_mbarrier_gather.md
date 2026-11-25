# cp_async_bulk_1d_mbarrier_gather — CTA-local byte-accounted gather ring

## Purpose

Gather indexed contiguous rows from global memory into a two-slot shared-memory ring with `cp.async.bulk` and mbarrier transaction-byte completion, without constructing a tensor map.

## When needed (trigger)

A single-CTA gather needs bulk global→shared transfers, or the `.shared::cluster` spelling unexpectedly adds out-of-line address handling. Also consult the compile-target boundary below before transplanting a tcgen05/TMEM design into SM120.

## Minimal runnable example

Use the complete tested `bulk_gather_ring_k<kScope>` in [arch_boundary_sync.cu](../../../probes/pro6000/arch_boundary_sync.cu) and [driver](../../../probes/pro6000/run_arch_boundary_sync.py); full reproduction staging is in [elect_one](elect_one.md). Source annotation selects `-arch=sm_120 -lineinfo`, original builder adds `-O3 --use_fast_math`.

For each stage, the source initializes two count-one barriers, elects one issuer in warp0, and arms `mbarrier.arrive.expect_tx` for exactly 4608 bytes: four rows × (1024-byte A segment +128-byte B segment). Each segment issues one of the following exact spellings with a 32-bit shared address, 64-bit global pointer, byte count and 32-bit barrier address:

```cpp
asm volatile(
    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
    :: "r"(d_a), "l"(s_a), "r"(1024u), "r"(b_addr) : "memory");
asm volatile(
    "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
    :: "r"(d_b), "l"(s_b), "r"(128u), "r"(b_addr) : "memory");
```

The complete probe includes variables, aligned storage, producer selection, wait parity `(c>>1)&1`, next-slot issuance, output readback, `fence.proxy.async.shared::cta` and CTA rendezvous before reuse. Copying just these issue lines is not the whole synchronization contract.

## Numerical and static SASS evidence

Twelve cases: two scope spellings × 1/4 CTAs × 1/3/4 tiles. Both spellings match the CPU gather on 92160 total output elements with `max_diff=0.0`; each scope covers 46080 elements. Negative index sentinel -1 is clamped branchlessly to row0; it is not a zero-filled output. General positive out-of-range indices are not certified.

| Scope spelling | Cases / elements | UBLKCP.S.G | CALL.ABS.NOINC | MOV / R2UR | Whole-function static instructions |
|---|---|---:|---:|---|---:|
| shared::cluster | 6 /46080 | 16 | 16 | 120 /69 | 736 |
| shared::cta | 6 /46080 | 16 | 0 | 15 /19 | 336 |

Both execute bulk copies. On this compiler/SM120 code, cluster scope adds 16 LEPC/CALL address-handling sequences; CTA scope avoids them. Prefer `.shared::cta` for the tested single-CTA destination. This is a code-generation footprint difference, not a measured kernel speedup or proof of cross-CTA transport. All ten runtime probe functions have zero LDL/STL.

## Compile-target boundary: do not emit tcgen05/TMEM here

CUDA 13.0.88 `nvcc -O3 -arch=<target> -c` gives:

| Tested snippet | sm_120 | sm_120a | Evidence |
|---|---|---|---|
| elect.sync | exit0 | exit0 | ELECT |
| CTA mbarrier init/arrive/try_wait/test_wait | exit0 | exit0 | SYNCS families / optional NANOSLEEP |
| cp.async.bulk shared::cluster and shared::cta | exit0 | exit0 | UBLKCP.S.G |
| clusterlaunchcontrol.try_cancel | exit0 | exit0 | UGETNEXTWORKID.SELFCAST; compile only |
| tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 | exit255 | exit255 | `Instruction 'tcgen05.alloc' not supported on .target 'sm_120'` |
| tcgen05.mma.cta_group::1.kind::f16 | exit255 | exit255 | `Instruction 'tcgen05.mma' not supported on .target 'sm_120'` |

**Generation rule for this validated SM120/toolchain target: do not generate tcgen05 allocation/MMA or a TMEM/UMMA path; use the certified register-fed [mma.sync](mma_sync_hmma_run_register_feed.md) path (or its public WMMA API) instead.** Changing to `sm_120a` did not make the tested instructions legal. These are explicit compiler-target rejection facts, not a runtime test of forbidden instructions or a complete physical inventory proving every possible TMEM-related feature absent. CLC compile success is not certification of a persistent queue or cancellation runtime protocol.

## Gotchas

- Maintain 16-byte copy/destination alignment and exact transaction bytes. In the tested stage the pitch is 288 floats=1152 bytes and all copies are full segments; arbitrary tails/alignment are not certified.
- Select one issuer per CTA using warp0 election, not one issuer in every warp. Wait for the correct phase and retain the explicit reuse fence/rendezvous from the full source.
- Do not infer that cluster scope requires remote storage in this test: both operands refer to the local CTA. No remote shared-memory/cluster synchronization was tested.
- The wait ring uses the measured preferred no-hint try_wait spelling from [mbarrier_wait_encoding](mbarrier_wait_encoding.md); that preference is workload-specific, not a universal policy theorem.
- SASS instruction totals are static, not NCU dynamic counts. No sanitizer, racecheck, full-operator performance or arbitrary-index safety was certified.

## Sources

- Certified [source](../../../probes/pro6000/arch_boundary_sync.cu), [driver](../../../probes/pro6000/run_arch_boundary_sync.py), [results](../../../probes/pro6000/logs-015/results.json), [run log](../../../probes/pro6000/logs-015/execution.log): `PROBE PASS max_diff=0.0`.
- [Compile-target matrix and exact errors](../../../probes/pro6000/logs-015/compile_matrix.json), [SASS](../../../probes/pro6000/logs-015/sass.log), [static counts](../../../probes/pro6000/logs-015/sass-counts.json), [parser audit](../../../probes/pro6000/logs-015/parser-audit.log), [source/tool hashes](../../../probes/pro6000/logs-015/local-hashes.json).
- Public PTX interfaces used: `cp.async.bulk`, `mbarrier.arrive.expect_tx.shared::cta.b64`, `mbarrier.try_wait.parity.shared::cta.b64`, `fence.proxy.async.shared::cta`.
