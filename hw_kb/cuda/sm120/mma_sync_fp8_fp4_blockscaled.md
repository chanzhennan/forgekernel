# mma_sync_fp8_fp4_blockscaled — FP8 (`m16n8k32`), MXFP8 (`m16n8k32`) and NVFP4 (`m16n8k64`) block-scaled `mma.sync` on SM120 / SM120a

> One file per hardware interface. Operator-agnostic: mechanism only. CUDA mode: examples are CUDA C++ / inline PTX.

## Purpose

Issue register-fed FP8 (`e4m3` / `e5m2`), MXFP8 (`kind::mxf8f6f4`), and NVFP4 (`kind::mxf4nvf4`) `mma.sync` instructions on SM120 / SM120a with the exact compile flags, scale modifiers, and verified accumulator chain-distance timings.

## When needed (trigger)

- Writing FP8 (`m16n8k32`), MXFP8 block-scaled (`m16n8k32`), or NVFP4 block-scaled (`m16n8k64`) Tensor Core kernels on PRO 6000 (SM120).
- `ptxas` rejects `kind::mxf8f6f4` / `kind::mxf4nvf4` with `Instruction 'mma with block scale' not supported on .target 'sm_120'` even when `-arch=sm_120a` was passed.
- `ptxas` rejects NVFP4 with `Illegal modifier '.scale_vec::2X' for instruction 'mma' with type '.ue4m3'`.
- Confirming that `tcgen05` / TMEM remains unsupported even under `-gencode=arch=compute_120a,code=sm_120a`.

## Minimal runnable example

The complete certified single-file CUDA source is [fp8_fp4_ws_gather4.cu](../../../probes/pro6000/fp8_fp4_ws_gather4.cu) and the staged driver is [run_fp8_fp4_ws_gather4.py](../../../probes/pro6000/run_fp8_fp4_ws_gather4.py).

```cpp
// fk-cuda-cflags: -gencode=arch=compute_120a,code=sm_120a -lineinfo
// FP8 E4M3 x E4M3 -> F32 (compiles on sm_120 and compute_120a/sm_120a):
asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
      "f"(c0), "f"(c1), "f"(c2), "f"(c3));

// MXFP8 block-scaled (requires -gencode=arch=compute_120a,code=sm_120a):
asm volatile(
    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X"
    ".m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
    "%14, {0, 0}, %15, {0, 0};\n"
    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
      "f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(sfa), "r"(sfb));

// NVFP4 block-scaled (requires -gencode=arch=compute_120a,code=sm_120a and .scale_vec::4X):
asm volatile(
    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X"
    ".m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
    "%14, {0, 0}, %15, {0, 0};\n"
    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
      "f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(sfa), "r"(sfb));
```

## Certification and scope (SM120 / CUDA 13.0 `V13.0.88`)

- **Compile target matrix** ([compile_matrix.json](../../../probes/pro6000/logs-021/compile_matrix.json)):
  - Standard FP8 (`e4m3`/`e5m2`) compiles under `-arch=sm_120`, `-arch=sm_120a`, and `-gencode=arch=compute_120a,code=sm_120a` (`QMMA.16832.F32.E4M3.E4M3` / `QMMA.16832.F32.E5M2.E4M3`).
  - MXFP8 (`QMMA.SF.16832.F32.E4M3.E4M3.E8`) and NVFP4 (`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`) fail under `-arch=sm_120` and `-arch=sm_120a` (exit `255`, `.target sm_120`), and **pass only under `-gencode=arch=compute_120a,code=sm_120a`**.
  - `tcgen05.alloc` fails under all three targets including `-gencode=arch=compute_120a,code=sm_120a` (`not supported on .target 'sm_120a'`).
- **Numerical certification**: 4 precision variants x 4 exact integer tiles (16 tiles total) all passed with `max_diff=0.0` (`PROBE PASS max_diff=0.0 # fp8-fp4-ws-gather4 cases=27`), `STACK=0, 0 LDL/STL`.
- **Same-accumulator distance `D` timings** (`nrep=512`, 7-launch median, cycles/MMA per warp, `STACK=0`):

| Variant | SASS opcode | 128 threads (`D=1 / 2 / 4`) | 256 threads (`D=1 / 2 / 4`) | `REG` (`D=1/2/4`) |
|---|---|---|---|---|
| `fp8_e4m3_e4m3` | `QMMA.16832.F32.E4M3.E4M3` | `30.16 / 23.08 / 20.04` | `33.21 / 31.81 / 32.30` | `18 / 20 / 28` |
| `fp8_e5m2_e4m3` | `QMMA.16832.F32.E5M2.E4M3` | `30.16 / 23.08 / 20.04` | `33.21 / 31.81 / 32.30` | `18 / 20 / 28` |
| `mxfp8_bs_e4m3` | `QMMA.SF.16832.F32.E4M3.E4M3.E8` | `30.17 / 23.08 / 20.04` | `33.22 / 31.83 / 32.31` | `18 / 22 / 30` |
| `nvfp4_bs_e2m1` | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | `30.20 / 23.10 / 20.05` | `33.25 / 31.84 / 32.31` | `18 / 22 / 30` |

## Gotchas

- **Do not use `-arch=sm_120a` alone in `fk-cuda-cflags`**: CUDA 13.0 `nvcc -arch=sm_120a` lowers to `.target sm_120`, rejecting block-scaled `mma.sync`. Always spell `-gencode=arch=compute_120a,code=sm_120a`.
- **NVFP4 scale vector modifier is `.scale_vec::4X`**, not `.scale_vec::2X` when using `.ue4m3`.
- **No `tcgen05` / TMEM**: even with `compute_120a`/`sm_120a`, `tcgen05` is rejected; use register-fed `mma.sync`.
- Certified on small exact integer tiles without sanitizer; does not replace end-to-end quantization accuracy or GEMM throughput benchmarks.

## Sources

- GPU certification probe: [fp8_fp4_ws_gather4.cu](../../../probes/pro6000/fp8_fp4_ws_gather4.cu), [run_fp8_fp4_ws_gather4.py](../../../probes/pro6000/run_fp8_fp4_ws_gather4.py), [execution.log](../../../probes/pro6000/logs-021/execution.log): `PROBE PASS max_diff=0.0 # fp8-fp4-ws-gather4 cases=27`.
- [compile_matrix.json](../../../probes/pro6000/logs-021/compile_matrix.json), [sass-counts.json](../../../probes/pro6000/logs-021/sass-counts.json), [parser-audit.log](../../../probes/pro6000/logs-021/parser-audit.log).
- Public PTX ISA instructions: `mma.sync.aligned.m16n8k32`, `mma.sync.aligned.kind::mxf8f6f4.block_scale`, `mma.sync.aligned.kind::mxf4nvf4.block_scale`.
