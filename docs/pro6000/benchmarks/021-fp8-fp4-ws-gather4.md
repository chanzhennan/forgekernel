# 021：SM120 / SM120a 下 FP8/FP4 Block-Scaled `mma.sync`、`setmaxnreg` Warp Specialization 与 TMA `gather4` 实测

## 结论
本项切换至新授权测试 Pod `yanghanshuo-dev`（容器 `dev`，GPU0 UUID `GPU-2c5d213e-219e-a207-4cba-39179b84b601`，8 张 PRO6000 均空闲 `0% / 0 MiB`，CUDA 13.0 `V13.0.88`，driver `580.105.08`，PyTorch `2.13.0+cu130`，Python `3.12.3`），完成编译期三目标矩阵与运行期全量实测（compile/run/audit 退出码均为 `0`，原 `parse_probe_verdict(audit=True)` 通过，`overall_max_diff = 0.0`）：

1. **重大工具链编译目标发现（CUDA 13.0 `V13.0.88`）**：
   - 在 CUDA 13.0 下，**`nvcc -arch=sm_120a` 默认生成的 PTX 虚拟架构是 `.target sm_120`**，而非 `.target sm_120a`；因此 `setmaxnreg` 与 MXFP8/NVFP4 block-scaled `mma.sync` 在 `-arch=sm_120` 与 `-arch=sm_120a` 下均被 `ptxas` 报错拒绝（exit `255`）。
   - **必须显式写 `-gencode=arch=compute_120a,code=sm_120a`**（原 `leaderboard.py` 的 `fk-cuda-cflags` 白名单已放行）：三类指令全部编译通过（`ELF: sm_120a.cubin`）并在 PRO6000 硬件上运行误差 `0.0`！
   - 同时复核 `tcgen05.alloc` 在 `-gencode=arch=compute_120a,code=sm_120a` 下依然被 `ptxas` 报错拒绝（`Instruction 'tcgen05.alloc' not supported on .target 'sm_120a'`），进一步夯实 SM120 禁用 `tcgen05`/TMEM 的硬边界。
   - NVFP4 (`e2m1` + `ue4m3`) block-scaled `mma.sync` 的合法向量缩放修饰符为 **`.scale_vec::4X`**（`r1` 实测 `.scale_vec::2X` 报错 `Illegal modifier '.scale_vec::2X' for instruction 'mma' with type '.ue4m3'`）。
2. **FP8 (`m16n8k32`) 与 MXFP8 / NVFP4 Block-Scaled (`m16n8k32` / `m16n8k64`) `mma.sync` 数值与周期**：
   - 4 种变体（`fp8_e4m3_e4m3`、`fp8_e5m2_e4m3`、`mxfp8_bs_e4m3`、`nvfp4_bs_e2m1`）× 4 组精确小整数样本（identity + 0 C、identity + 非零 C、高半 K 基向量、正负稠密矩阵）= **16 组 tile 全部 `max_diff=0.0`**，全部 `STACK=0, 0 LDL/STL`。
   - 原生 SASS 助记符分别为：`QMMA.16832.F32.E4M3.E4M3`、`QMMA.16832.F32.E5M2.E4M3`、`QMMA.SF.16832.F32.E4M3.E4M3.E8` 与 **`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`**。
   - **同累加器距离 `D=1, 2, 4` 的 `clock64` 周期（4 种变体几乎完全一致）**：
     - `128T`（名义 1 warp/SMSP）：`D=1 / 2 / 4` 分别为 **`30.16–30.20 / 23.08–23.10 / 20.04–20.05` cycles/MMA**；
     - `256T`（名义 2 warps/SMSP）：`D=1 / 2 / 4` 分别为 **`33.21–33.25 / 31.81–31.84 / 32.30–32.31` cycles/MMA per warp**（名义每 SMSP 约 **`15.91–15.92` cycles/MMA**，与 014 的 `HMMA.16816.F32` 同拍！因 K 维度分别是 BF16 的 2×（FP8 `k=32`）和 4×（NVFP4 `k=64`），单条指令的等效吞吐相应为 BF16 的 2× 和 4×）。
3. **`setmaxnreg` Warp Specialization（1 producer warp `dec 40` + 4 consumer warps `inc 168`）**：
   - 在 `-gencode=arch=compute_120a,code=sm_120a` 下原生生成 **`USETMAXREG.DEALLOC.CTAPOOL 0x28`** 与 **`USETMAXREG.TRY_ALLOC.CTAPOOL UP0, 0xa8`**（`REG=168`，对照组 `kUseSetMaxNReg=false` `REG=25, USETMAXREG=0`）；
   - 2-slot `mbarrier` + `cp.async.bulk.shared::cta` 环在 `n_tiles={1, 2, 7, 32}` × `{false, true}` = 8 组测试中全部 `max_diff=0.0`，`CALL=0`（注：两变体均因 `uint32_t parity[2]` 用运行期 `slot=tile&1` 下标触发 `STACK=8B / LDL=4 / STL=9`，印证 018 规则，非 `setmaxnreg` 导致）。
4. **TMA `gather4` 索引行收集（box `{64, 1}` SW128，`.shared::cta`）**：
   - 在 `-arch=sm_120` 与 `-gencode=arch=compute_120a,code=sm_120a` 下均原生生成 **`UTMALDG.2D.GATHER4`**（`REG=24, STACK=0, 0 LDL/STL, CALL=0`）；
   - 3 组测试（4 行越界内、16 行含重复索引、8 行混合负索引/越界自动零填充）全部 **`mismatches=0`（`max_diff=0.0`）**，耗时分别为 `1454 / 1833 / 1309` cycles。

## (A) 三目标编译期指令支持矩阵（CUDA 13.0 `V13.0.88`）
完整输出见 [`compile_matrix.json`](../../../probes/pro6000/logs-021/compile_matrix.json)：

| PTX 指令 / 特性片段 | `-arch=sm_120` | `-arch=sm_120a` | `-gencode=arch=compute_120a,code=sm_120a` | 原生 SASS 助记符或报错原因 |
|---|---|---|---|---|
| `mma.sync...m16n8k32...e4m3.e4m3` | PASS (0) | PASS (0) | PASS (0) | `QMMA.16832.F32.E4M3.E4M3` |
| `mma.sync...m16n8k32...e5m2.e4m3` | PASS (0) | PASS (0) | PASS (0) | `QMMA.16832.F32.E5M2.E4M3` |
| `mma.sync...kind::mxf8f6f4.block_scale...ue8m0` | FAIL (255) | FAIL (255) | **PASS (0)** | **`QMMA.SF.16832.F32.E4M3.E4M3.E8`** |
| `mma.sync...kind::mxf4nvf4.block_scale.scale_vec::4X...ue4m3` | FAIL (255) | FAIL (255) | **PASS (0)** | **`OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`** |
| `setmaxnreg.dec/inc.sync.aligned.u32` | FAIL (255) | FAIL (255) | **PASS (0)** | **`USETMAXREG.DEALLOC` / `TRY_ALLOC.CTAPOOL`** |
| `cp.async.bulk.tensor.2d.shared::cta...tile::gather4` | PASS (0) | PASS (0) | PASS (0) | `UTMALDG.2D.GATHER4` |
| `tcgen05.alloc.cta_group::1...` | FAIL (255) | FAIL (255) | **FAIL (255)** | `Instruction 'tcgen05.alloc' not supported on .target 'sm_120a'` |

## (B) 运行期 `mma.sync` 周期、SASS 与 `cuobjdump -res-usage` 汇总表
源码见 [`fp8_fp4_ws_gather4.cu`](../../../probes/pro6000/fp8_fp4_ws_gather4.cu)，驱动见 [`run_fp8_fp4_ws_gather4.py`](../../../probes/pro6000/run_fp8_fp4_ws_gather4.py)，审计见 [`sass-counts.json`](../../../probes/pro6000/logs-021/sass-counts.json) 与 [`res-usage.log`](../../../probes/pro6000/logs-021/res-usage.log)（`nrep=512`，7 launches 中位数，单位 cycles/MMA per warp）：

| 变体 | SASS 助记符 | `128T`: `D=1 / D=2 / D=4` | `256T`: `D=1 / D=2 / D=4` | `REG` (`D=1/2/4`) | `STACK` / Spill |
|---|---|---|---|---|---|
| `fp8_e4m3_e4m3` | `QMMA.16832.F32.E4M3.E4M3` | `30.16 / 23.08 / 20.04` | `33.21 / 31.81 / 32.30` | `18 / 20 / 28` | `0 / 0` |
| `fp8_e5m2_e4m3` | `QMMA.16832.F32.E5M2.E4M3` | `30.16 / 23.08 / 20.04` | `33.21 / 31.81 / 32.30` | `18 / 20 / 28` | `0 / 0` |
| `mxfp8_bs_e4m3` | `QMMA.SF.16832.F32.E4M3.E4M3.E8` | `30.17 / 23.08 / 20.04` | `33.22 / 31.83 / 32.31` | `18 / 22 / 30` | `0 / 0` |
| `nvfp4_bs_e2m1` | `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | `30.20 / 23.10 / 20.05` | `33.25 / 31.84 / 32.31` | `18 / 22 / 30` | `0 / 0` |

## 环境、复现、历史排障与证据
- Pod `yanghanshuo-dev` / `dev`，GPU0 UUID `GPU-2c5d213e-219e-a207-4cba-39179b84b601`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-021-20261125T170000Z-r3`；编译 59.632s（含 21 次 `nvcc -c` 三目标矩阵 + 原 `load_cuda_entry`），运行 2.016s，退出码均为 `0`。前后 GPU0 均空闲 `0% / 0 MiB`，无其他计算进程。
- **历史排障留档（完整保留）**：
  - `r1`（[`execution-r1-fail.log`](../../../probes/pro6000/logs-021/execution-r1-fail.log)）：使用 `-arch=sm_120a` 被 `ptxas` 降级为 `.target sm_120` 导致 `setmaxnreg` 与 block-scaled `mma` 报错，且 NVFP4 误写 `.scale_vec::2X`；
  - `r2`（[`execution-r2-fail.log`](../../../probes/pro6000/logs-021/execution-r2-fail.log)）：改用 `-gencode=arch=compute_120a,code=sm_120a` 与 `.scale_vec::4X` 后 FP8/MXFP8/NVFP4 全部通过，`ws_mbarrier_bulk_ring_k` 在 `n_tiles=7` 触发 `unspecified launch failure`，根因是 `empty_parity[2]` 初值误写为 `{1u, 1u}`（在 `tile>=2` 分支下首次等待 consumer 释放应等 `parity=0u`，`{1u, 1u}` 导致 producer 跳过等待直接覆写 slot）；修正为 `{0u, 0u}` 后在 `r3` 全部 27 项一次通过。

```sh
R=/ssd1/zhennanc/pro6000-validation-021-20261125T170000Z-r3
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python3 -u "$R/run_fp8_fp4_ws_gather4.py" all
```

- [成功执行日志](../../../probes/pro6000/logs-021/execution.log)、[r1 失败日志](../../../probes/pro6000/logs-021/execution-r1-fail.log)、[r2 失败日志](../../../probes/pro6000/logs-021/execution-r2-fail.log)、[完整结果 JSON](../../../probes/pro6000/logs-021/results.json)、[三目标编译矩阵](../../../probes/pro6000/logs-021/compile_matrix.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-021/sass.log)、[`cuobjdump -res-usage` 日志](../../../probes/pro6000/logs-021/res-usage.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-021/sass-counts.json)、[审计日志](../../../probes/pro6000/logs-021/audit.log)、[原 parser 审计](../../../probes/pro6000/logs-021/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-021/artifact.json)、[本地哈希](../../../probes/pro6000/logs-021/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-021/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-021/environment-after.log)。
- 边界声明：本项为单卡 microbenchmark 与编译/运行期架构事实，未运行 sanitizer；已限定收录至 SM120 KB（`mma_sync_fp8_fp4_blockscaled.md`、`warp_specialization.md`、`tma_gather4_indexed_rows.md`，原 loader/lint 复验通过，精确 33 文件）。
