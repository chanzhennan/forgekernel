# tma_flat_restage_box_rank — fold a flat segment into legal box dimensions

## Purpose

Represent a2048-element uint16 run as a3D tensor-map box rather than exceeding a tested per-dimension box limit.

## When needed (trigger)

cuTensorMapEncodeTiled rejects a wide flat box or a swizzle-incompatible inner dimension. Separate descriptor validation errors from kernel/TMA failures and initialize a CUDA context before probing the API.

## Minimal runnable example

Use the exact host encoders and `tma_3d_flat_restage_k` in [tma_mbarrier_clc.cu](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py) and full-suite reproduction command in [descriptor passing](tma_param_desc_inline_ptx.md). The3D kernel takes a grid-constant map, arms4096 transaction bytes, issues a CTA-scoped3D load with coordinates `{0,c0_seg*8,c1_blk}`, waits parity0 and copies2048 uint16 shared values out.

## Descriptor boundary observations

| Tested box/type/configuration | CUresult |
|---|---|
| 2D {256,8}, uint16 | CUDA_SUCCESS(0) |
| 2D {512,1}, uint16 | CUDA_ERROR_INVALID_VALUE(1) |
| 2D {512,1}, uint8 | CUDA_ERROR_INVALID_VALUE(1) |
| 2D {128,16}, uint16, SW128 inner span256B | CUDA_ERROR_INVALID_VALUE(1) |

These are the specific valid/invalid descriptors supplied by the probe; do not generalize them to every rank/type/swizzle. Folding the run to box `(256,8,1)` keeps each box dimension within the tested boundary. Twelve segment/block coordinates (`c0=0..3`, `c1=0..2`) return24576 elements with max_diff0.

The3D kernel emits UTMALDG.3D×1, REG10, STACK0, no LDL/STL,64 whole-function static instructions and one MOV. No timing or bandwidth gain is established for this rank transformation.

## Gotchas

- Preserve the full descriptor's global dimensions/strides and coordinate transform; merely changing box rank without those fields changes addresses.
- Failed r1 called the encoder without a current context and got CUDA_ERROR_INVALID_CONTEXT(201). That is not a box-limit observation; successful r2 initialized with cudaFree(0).
- No arbitrary-rank packing, partial segment, swizzled3D layout, sanitizer or production correctness proof is certified.

## Sources

- [Complete source](../../../probes/pro6000/tma_mbarrier_clc.cu), [driver](../../../probes/pro6000/run_tma_mbarrier_clc.py), [results](../../../probes/pro6000/logs-019/results.json), [SASS/resource counts](../../../probes/pro6000/logs-019/sass-counts.json), [r1 failure](../../../probes/pro6000/logs-019/execution-r1-fail.log), [parser audit](../../../probes/pro6000/logs-019/parser-audit.log).
- Public interfaces: `cuTensorMapEncodeTiled`, `CUtensorMap`, `cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes`.
