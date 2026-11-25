# elect_one — warp election and barrier publication on SM120

## Purpose

Select one participating lane per warp with `elect.sync`; use a warp-uniform outer predicate when exactly one issuer per CTA is required.

## When needed (trigger)

A per-CTA initialization or bulk-copy issue is accidentally repeated once per warp, or an elected initializer must publish an mbarrier before other threads arrive. Election scope is not CTA scope.

## Minimal runnable example

The complete tested helpers and kernels are in [arch_boundary_sync.cu](../../../probes/pro6000/arch_boundary_sync.cu): `elect_one_full`, `elect_one_mask`, `elect_contracts_k` and `elect_timing_k`. [run_arch_boundary_sync.py](../../../probes/pro6000/run_arch_boundary_sync.py) runs the exact contracts, compile matrix and timing. The full source contains the PTX constraint strings and `// fk-cuda-cflags: -arch=sm_120 -lineinfo`.

```sh
work=$(mktemp -d /tmp/fk-sm120-sync.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/arch_boundary_sync.cu probes/pro6000/run_arch_boundary_sync.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_arch_boundary_sync.py"
```

This reproduces the complete probe, including intentional compilation failures for unsupported targets, not just election. Use a fresh directory. CUDA 13.0.88 / PyTorch 2.14.1+cu130; one SM120 GPU.

## Five contracts and fresh barrier parity

| Contract in a 128-thread CTA | Observed result |
|---|---|
| No election, every lane increments its warp counter | [32,32,32,32] |
| Full-mask elect independently in each warp | [1,1,1,1] |
| Warp zero only, then elect | [1,0,0,0] |
| Elected initializer → mbarrier.init(count128) → CTA synchronization → arrive/wait → payload read | All 128 threads read published value |
| Divergent region with 13/14/15/16 active lanes and `__activemask()` membermask | [1,1,1,1], elected leader in each tested active mask |

The observed leaders were lane zero in these masks; this does not establish a universal chosen-lane identity. A fresh count-one barrier returned parity1=true/parity0=false before arrive, then parity0=true/parity1=false after arrive. Wait on the intended phase; do not interpret an arbitrary true parity as completion of new work.

## SASS and timing observation

For 1024 shared-accumulation iterations, 20-launch medians:

| Selection | Cycles/iteration | Full-function SASS |
|---|---:|---|
| elect.sync | 47.6543 | ELECT×5, 80 total static instructions |
| lane==0 | 45.1523 | ISETP.NE.AND×4, ELECT×0, 80 total |

These include shared load/add/store, loop and warp synchronization. They are not standalone ELECT latency; elect was not faster in this loop. All probe functions had zero LDL/STL.

## Gotchas

- Warp election plus a warp-uniform predicate is necessary for a single CTA issuer in this tested pattern. Election is not a memory fence; keep the explicit initialization publication sequence.
- Use the active membermask in the tested divergent region; arbitrary divergence/mask protocols are not certified.
- Do not use single-thread election as a replacement for full-warp collective participation (e.g. MMA/ldmatrix).
- Fixed contracts passed with `max_diff=0.0`; sanitizer and NCU were not run. No general schedule safety, whole-operator speedup or cluster-barrier initialization contract is established.

## Sources

- Certified [source](../../../probes/pro6000/arch_boundary_sync.cu), [driver](../../../probes/pro6000/run_arch_boundary_sync.py), [results](../../../probes/pro6000/logs-015/results.json), [execution](../../../probes/pro6000/logs-015/execution.log): `PROBE PASS max_diff=0.0`.
- [SASS counts](../../../probes/pro6000/logs-015/sass-counts.json), [SASS](../../../probes/pro6000/logs-015/sass.log), [parser audit](../../../probes/pro6000/logs-015/parser-audit.log), [source hashes](../../../probes/pro6000/logs-015/local-hashes.json).
- Public interfaces used: `elect.sync`, `__activemask`, `__syncthreads`, `mbarrier.init.shared::cta.b64`, `mbarrier.arrive.shared::cta.b64`.
