# smem_shared_window_lds_addressing — retain shared-address provenance

## Purpose

Keep dynamic shared-memory accesses in LDS/STS rather than generic LD.E/ST.E when aligning an internal shared window.

## When needed (trigger)

SASS contains generic LD.E/ST.E for arrays derived from extern shared storage, especially after a 64-bit uintptr_t rounding roundtrip. Inspect lowering rather than assuming pointer type preserves shared provenance.

## Minimal runnable example

Use the complete [codegen_lowering_opts.cu](../../../probes/pro6000/codegen_lowering_opts.cu), `smem_addr_gather_k` and `smem_ptr_chase_k`, plus [driver](../../../probes/pro6000/run_codegen_lowering_opts.py). Tested A computes a 32-bit shared-address remainder and adds the padding to the original pointer:

```cpp
base = dyn_raw + ((ALIGN - (smem_u32(dyn_raw) & (ALIGN - 1))) & (ALIGN - 1));
```

B declares `extern __shared__ __align__(1024) uint8_t dyn_aligned[]`; C explicitly converts to a shared address and uses inline `ld.shared`/`st.shared`. The full probe supplies exact constraints, allocation and synchronization. Reproduce all three probe groups:

```sh
work=$(mktemp -d /tmp/fk-sm120-codegen.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/codegen_lowering_opts.cu probes/pro6000/run_codegen_lowering_opts.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_codegen_lowering_opts.py"
```

CUDA13/PyTorch2.14.1+cu130, source `-arch=sm_120 -lineinfo`, original builder. Use fresh exclusive-log directory.

## Observed lowering

Gather test:256 threads,148-byte static shared array before dynamic region, fixed data outputs match exactly.

| Spelling | Raw dynamic base rem1024 | Generic LD.E*/ST.E* | LDS* (LDS.128) / STS* | Whole-function static instructions |
|---|---:|---|---|---:|
| uintptr_t round-up roundtrip | 160 | 9 /2 | 1 (0) /1, static array only | 128 |
| A:32-bit shared remainder + original pointer | 160 | 0 /0 | 10 (1) /3 | 104 |
| B:aligned extern shared declaration | 0 | 0 /0 | 10 (1) /3 | 104 |
| C:explicit shared PTX | 160 | 0 /0 | 10 (1) /3 | 112 |

Separate single-thread pointer-chase,4096 hops/10 launches: generic roundtrip38.0137 [38.0137,38.0171] cycles/hop vs A33.6074 [33.6074,33.6111], difference4.4063 and ratio1.13. B/C were not timed in this chase. All16 compiled functions have no LDL/STL.

## Gotchas

- Reserve enough dynamic allocation for padding plus payload; pointer arithmetic must remain within allocation. This probe uses1024-byte alignment and fixed allocation, not arbitrary alignment/size proof.
- Explicit shared PTX C recovers the state space even though it derives its base through the roundtrip; do not conflate it with preserving C++ provenance.
- Generic LD.E does not mean the address points to global memory. These are state-space/codegen facts, not measured long_scoreboard contention or NCU pipe attribution.
- Cycle figures include loop/control; no pure LDS latency, universal compiler behavior, sanitizer or production speedup is certified.

## Sources

- [Source](../../../probes/pro6000/codegen_lowering_opts.cu), [driver](../../../probes/pro6000/run_codegen_lowering_opts.py), [results](../../../probes/pro6000/logs-017/results.json), [execution](../../../probes/pro6000/logs-017/execution.log): `PROBE PASS max_diff=0.0`.
- [SASS counts](../../../probes/pro6000/logs-017/sass-counts.json), [SASS](../../../probes/pro6000/logs-017/sass.log), [hashes](../../../probes/pro6000/logs-017/local-hashes.json).
- Public interfaces:`__cvta_generic_to_shared`, `ld.shared`, `st.shared`, `__align__`, `clock64`.
