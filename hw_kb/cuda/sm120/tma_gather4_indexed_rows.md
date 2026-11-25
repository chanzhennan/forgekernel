# tma_gather4_indexed_rows — TMA 2D `gather4` indexed row collection into SW128 shared memory on SM120

> One file per hardware interface. Operator-agnostic: mechanism only. CUDA mode: examples are CUDA C++ / inline PTX.

## Purpose

Gather 4 non-contiguous rows per instruction from a 2D global tensor into a 128-byte swizzled (`SW128`) shared memory tile using `cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4` with hardware out-of-bounds zero-fill.

## When needed (trigger)

- Sparse / indexed attention, MoE token gather, or KV-cache page gather that pulls rows by an index table into an `SW128` operand face without scalar address math.
- `gather4` raises `an illegal instruction` or `CUDA_ERROR_INVALID_VALUE` because the tensor map box height is > 1.

## Minimal runnable example

The complete certified source is [fp8_fp4_ws_gather4.cu](../../../probes/pro6000/fp8_fp4_ws_gather4.cu) (`tma_gather4_sw128_k`) and driver [run_fp8_fp4_ws_gather4.py](../../../probes/pro6000/run_fp8_fp4_ws_gather4.py).

```cpp
// fk-cuda-cflags: -arch=sm_120 -lineinfo
// Host: encode 2D tensor map with boxDim = {64, 1} (uint16_t = 128 B/row), CU_TENSOR_MAP_SWIZZLE_128B,
//       CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE.
// Device (single elected thread, .shared::cta avoids CALL.ABS.NOINC):
asm volatile(
    "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes"
    " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];\n"
    :: "r"(dst_smem_u32), "l"(&tmap),
       "r"(col_elem), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(mbar_u32)
    : "memory");
```

## Certification and scope (SM120 / CUDA 13.0 `V13.0.88`)

- **Compile & SASS**: compiles cleanly under `-arch=sm_120`, `-arch=sm_120a`, and `-gencode=arch=compute_120a,code=sm_120a`; generates native **`UTMALDG.2D.GATHER4`** (`REG=24, STACK=0, 0 LDL/STL, CALL=0`).
- **Numerical certification**: 3 test groups (`in_range_4rows`, `in_range_16rows_dup` with duplicate indices, and `oob_mix_8rows` mixing negative and out-of-bounds row indices verifying hardware zero-fill) all passed with `mismatches=0` (`max_diff=0.0`, `1309–1833` cycles per launch, `PROBE PASS max_diff=0.0 # fp8-fp4-ws-gather4 cases=27`).

## Gotchas

- **Box height must be `1`**: encode `boxDim = {64, 1}` (1 row of 128 B for `uint16_t` under `CU_TENSOR_MAP_SWIZZLE_128B`), not `{64, 4}`.
- **Use `.shared::cta` on SM120**: avoids `CALL.ABS.NOINC` address-space checks observed on `.shared::cluster` in [cp_async_bulk_1d_mbarrier_gather.md](cp_async_bulk_1d_mbarrier_gather.md) and [tma_param_desc_inline_ptx.md](tma_param_desc_inline_ptx.md).
- **Initialize primary CUDA context before `cuTensorMapEncodeTiled`** (e.g. `cudaFree(0)`), otherwise the driver API returns `CUDA_ERROR_INVALID_CONTEXT (201)`.
- Certified for `uint16_t` `SW128` 4-row gather without sanitizer; does not establish full-kernel bandwidth claims.

## Sources

- GPU certification probe: [fp8_fp4_ws_gather4.cu](../../../probes/pro6000/fp8_fp4_ws_gather4.cu), [run_fp8_fp4_ws_gather4.py](../../../probes/pro6000/run_fp8_fp4_ws_gather4.py), [execution.log](../../../probes/pro6000/logs-021/execution.log): `PROBE PASS max_diff=0.0 # fp8-fp4-ws-gather4 cases=27`.
- [compile_matrix.json](../../../probes/pro6000/logs-021/compile_matrix.json), [sass-counts.json](../../../probes/pro6000/logs-021/sass-counts.json), [parser-audit.log](../../../probes/pro6000/logs-021/parser-audit.log).
- Public CUDA Driver API & PTX ISA: `cuTensorMapEncodeTiled`, `cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4`.
