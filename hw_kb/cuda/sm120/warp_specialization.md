# warp_specialization — `setmaxnreg.dec` / `setmaxnreg.inc` producer-consumer register quota split on SM120a

> One file per hardware interface. Operator-agnostic: mechanism only. CUDA mode: examples are CUDA C++ / inline PTX.

## Purpose

Split a CTA's register file between low-register producer warps (`setmaxnreg.dec`) and high-register consumer warps (`setmaxnreg.inc`) on SM120a, coordinated through an `mbarrier` + `cp.async.bulk.shared::cta` ring.

## When needed (trigger)

- Producer warps only issue TMA / `cp.async.bulk` + `mbarrier` handshakes while consumer warps need high per-thread register counts (e.g. `168` regs/thread for Tensor Core accumulators).
- `ptxas` rejects `setmaxnreg.dec` / `setmaxnreg.inc` with `not supported on .target 'sm_120'` even when `-arch=sm_120a` was passed.

## Minimal runnable example

The complete certified source is [fp8_fp4_ws_gather4.cu](../../../probes/pro6000/fp8_fp4_ws_gather4.cu) (`ws_mbarrier_bulk_ring_k`) and driver [run_fp8_fp4_ws_gather4.py](../../../probes/pro6000/run_fp8_fp4_ws_gather4.py).

```cpp
// fk-cuda-cflags: -gencode=arch=compute_120a,code=sm_120a -lineinfo
// Producer warp (warp 0) releases registers; consumer warps (warps 1..4) acquire registers:
if (warp_id == 0) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(40));
  // issue cp.async.bulk.shared::cta + mbarrier::complete_tx::bytes
} else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(168));
  // wait full_bar[slot], compute, arrive empty_bar[slot]
}
```

## Certification and scope (SM120a / CUDA 13.0 `V13.0.88`)

- **Compile target requirement**: fails under `-arch=sm_120` and `-arch=sm_120a` (exit `255`, `.target sm_120`); **passes under `-gencode=arch=compute_120a,code=sm_120a`** with native SASS `USETMAXREG.DEALLOC.CTAPOOL 0x28` and `USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa8`.
- **Numerical certification**: 1 producer warp (`40` regs) + 4 consumer warps (`168` regs), 2-slot `mbarrier` + `cp.async.bulk.shared::cta` ring (`CALL=0`) across `n_tiles={1, 2, 7, 32}` x `{setmaxnreg off, on}` (8 cases) all passed with `max_diff=0.0` (`PROBE PASS max_diff=0.0 # fp8-fp4-ws-gather4 cases=27`).

## Gotchas

- **Must use `-gencode=arch=compute_120a,code=sm_120a`**: `-arch=sm_120a` alone generates `.target sm_120` and fails in `ptxas`.
- **Empty-barrier initial parity for pre-filled ring slots**: for a 2-slot ring where the producer skips waiting on `tile < 2` and starts waiting on `empty_bar[slot]` at `tile >= 2`, initialize `empty_parity[slot] = 0u` (not `1u`); initializing to `1u` matches the fresh barrier state immediately, causing the producer to overwrite an in-use slot (observed as `unspecified launch failure` before fixing).
- Avoid runtime-indexed local parity arrays (`uint32_t parity[2]` indexed by `slot = tile & 1`): even in this certified probe, runtime indexing caused `STACK=8B / LDL=4 / STL=9` on both variants (independent of `setmaxnreg`); use scalar registers or unrolled slots as in [rmem_array_runtime_index_local_frame.md](rmem_array_runtime_index_local_frame.md).
- Certified for functional correctness and SASS lowering without sanitizer or end-to-end throughput claims.

## Sources

- GPU certification probe: [fp8_fp4_ws_gather4.cu](../../../probes/pro6000/fp8_fp4_ws_gather4.cu), [run_fp8_fp4_ws_gather4.py](../../../probes/pro6000/run_fp8_fp4_ws_gather4.py), [execution.log](../../../probes/pro6000/logs-021/execution.log): `PROBE PASS max_diff=0.0 # fp8-fp4-ws-gather4 cases=27`.
- [compile_matrix.json](../../../probes/pro6000/logs-021/compile_matrix.json), [sass-counts.json](../../../probes/pro6000/logs-021/sass-counts.json), [res-usage.log](../../../probes/pro6000/logs-021/res-usage.log).
- Public PTX ISA instructions: `setmaxnreg.dec.sync.aligned.u32`, `setmaxnreg.inc.sync.aligned.u32`.
