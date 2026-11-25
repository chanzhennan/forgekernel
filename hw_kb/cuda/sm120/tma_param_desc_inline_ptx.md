# tma_param_desc_inline_ptx — SM120 tensor-map parameter and scope lowering

## Purpose

Pass a tensor map as `const __grid_constant__ CUtensorMap`, take its address for inline PTX, and preserve the TMA load/store completion and proxy-fence contract.

## When needed (trigger)

TMA descriptor passing is uncertain, a local TMA load unexpectedly inserts CALL/stack storage, or a global-memory descriptor needs the explicit acquire path. Do not copy a cluster spelling merely because it compiled elsewhere.

## Minimal runnable example

Complete `tma_2d_roundtrip_k<kScope>` and host encoders are in [tma_mbarrier_clc.cu](../../../probes/pro6000/tma_mbarrier_clc.cu); [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py) supplies all cases. Source uses `const __grid_constant__ CUtensorMap tm_in,tm_out`, then `&tm_in`/`&tm_out`. A2048-byte mbarrier transaction precedes the2D load; after wait, threads update shared data, execute `fence.proxy.async.shared::cta` and rendezvous; issuer stores via bulk_group, commits, waits for read completion and synchronizes before reuse.

```sh
work=$(mktemp -d /tmp/fk-sm120-tma-ring-clc.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/tma_mbarrier_clc.cu probes/pro6000/run_tma_mbarrier_clc.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_tma_mbarrier_clc.py"
```

This runs the full019 suite. Explicit source flags select sm_120 and lineinfo; CUDA13/PyTorch2.14.1+cu130. Use a fresh directory.

## Roundtrip and scope observations

64×256 uint16 image,16 tiles of16×64, NONE and128B swizzle. All three paths return exact expected input-plus-one output, `max_diff=0.0`; SW128 produces a nonidentity16-byte-block shared permutation that TMA store maps back to logical coordinates. It is not a raw byte identity in shared memory.

| Descriptor/load scope | REG/STACK bytes | LDL/STL | Whole static count / MOV / CALL | NONE cycles/tile [min,max] | SW128 cycles/tile [min,max] |
|---|---|---|---|---|---|
| grid constant + shared::cta | 32/0 | 0/0 | 176 /1 /0 | 915.69 [915.19,916.63] | 915.63 [915.19,916.06] |
| grid constant + shared::cluster | 25/8 | 0/1 | 208 /11 /1 | 1048.19 [1048.13,1048.25] | 1048.13 [1047.19,1048.38] |
| GMEM input descriptor + acquire + CTA | 32/0 | 0/0 | 176 /— /0 | correctness only | correctness only |

Every path has UTMALDG.2D×1 and UTMASTG.2D×1. GMEM descriptor additionally emits UTMACCTL.IV from `fence.proxy.tensormap::generic.acquire.gpu [ptr],128`. On this local workload, cluster spelling adds one CALL.ABS.NOINC and an8-byte stack frame, with about132.5 more cycles/tile (1.145×). This is compiler-specific observed codegen/cost, not a universal cluster-scope penalty or proof of remote TMA transport.

## Gotchas

- Parameter addressability uses the tested grid-constant declaration; preserve descriptor lifetime and the full source's encoding/alignment constraints.
- The acquire-fence path was tested for the prepared GMEM descriptor, not arbitrary concurrent descriptor mutation.
- Use CTA scope for this certified local destination to avoid the observed call/frame. No sanitizer, dynamic-counter attribution, arbitrary shape/swizzle safety or full-operator speedup is certified.
- Host CUDA context must exist before descriptor API tests: failed r1 returned201 without initialization; r2 calls cudaFree(0).

## Sources

- [Source](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py), [results](../../../probes/pro6000/logs-019/results.json), [run](../../../probes/pro6000/logs-019/execution.log): `PROBE PASS max_diff=0.0`.
- [SASS/resource counts](../../../probes/pro6000/logs-019/sass-counts.json), [resources](../../../probes/pro6000/logs-019/res-usage.log), [hashes](../../../probes/pro6000/logs-019/local-hashes.json).
- Public interfaces: `CUtensorMap`, `__grid_constant__`, `cuTensorMapEncodeTiled`, `cp.async.bulk.tensor.2d`, `fence.proxy.tensormap::generic.acquire.gpu`.
