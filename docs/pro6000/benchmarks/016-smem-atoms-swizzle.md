# 016：Shared Memory 矩阵原子（`stmatrix.x4` / `ldmatrix.x4`）、SW128/SW64 Swizzle、Merge-Face `LDS.128` 映射与 NCU 计数器探测

## 结论
对标原 [`hw_kb/cuda/sm100/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md`](../../../hw_kb/cuda/sm100/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md)、[`merge_face_lds128_read_map.md`](../../../hw_kb/cuda/sm100/merge_face_lds128_read_map.md) 与 [`smem_sw64_row_face_store_width.md`](../../../hw_kb/cuda/sm100/smem_sw64_row_face_store_width.md)，在 PRO6000 (`sm_120`) 上实测通过（compile/run/audit 退出码均为 `0`，全部 9 个 kernel `0 LDL/STL` spill）：

1. **`stmatrix.sync.aligned.m8n8.x4[.trans].shared.b16` 与 `ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16` 原生支持与双射验证**：
   - 在 `-arch=sm_120` 下，`stmatrix.x4` / `stmatrix.x4.trans` / `ldmatrix.x4` / `ldmatrix.x4.trans` 分别原生生成 `STSM.16.M88.4`、`STSM.16.MT88.4`、`LDSM.16.M88.4`、`LDSM.16.MT88.4`。
   - 24 组双向斜坡与非对称坐标编码（`row_ramp`、`col_ramp`、`r*257+c*17+5` × `use_sw128={0,1}` × `st_trans={0,1}` × `ld_trans={0,1}`）全部位级精确匹配（`max_diff=0.0`）。
   - 端到端 **C-fragment 寄存器 $\to$ `stmatrix.x4` (SW128) $\to$ `ldmatrix.x4.trans` $\to$ `mma.sync.m16n8k16` B-operand** 在 4 组非对称矩阵乘法（1,024 元素）下 `max_diff=0.0`，生成 `STSM.16.M88.4`×1 + `LDSM.16.M88.4`×1 + `LDSM.16.MT88.4`×1 + `HMMA.16816.F32`×2。
2. **SW128 XOR Swizzle 对 `stmatrix.x4` + `ldmatrix.x4.trans` 的周期与 SASS 收益**：
   - 每迭代 4 对 `STSM.16.M88.4` + `LDSM.16.MT88.4`（512 iters，15 launches 中位数）：无 swizzle（128 B row pitch 撞 bank）在 128 / 256 线程下耗时 **`1024.28 / 2048.06` cycles/iter**（每对 **`256.07 / 512.01` cycles**）；开启 **SW128 XOR swizzle** 后降至 **`224.69 / 256.33` cycles/iter**（每对 **`56.17 / 64.08` cycles**），加速 **`4.56x / 7.99x`**。
   - **重要对齐陷阱（首轮 r1 实测捕获）**：`stmatrix.x4` / `ldmatrix.x4` 要求每个线程提供的行地址 **16 B 对齐**；`cb_a = (lane/8)>>1` 为列块索引（每块 8 个 `uint16` = 16 B），字节偏移必须写 `cb_a * 16`（即 `(8 * cb_a) * 2`），若误写为 `cb_a * 8` 会在硬件执行时触发 `RuntimeError: misaligned address`。
3. **Merge-Face `LDS.128` 读映射（`merge_face_lds128_read_map`）周期对比**：
   - 写侧 `st.shared.v2.f32`（`STS.64`×16）固定，读侧每迭代 8 条 `ld.shared.v4.f32`（512 iters，15 launches 中位数，三种模式读回的 4,096 个 float 位级完全一致）：
   - `V0`（`row = t%16, ch = t/16, P=64`，256 B pitch 8-way 冲突）：128 / 256 线程耗时 **`1024.24 / 2047.65` cycles/iter**（`128.03 / 255.96` cycles/`LDS.128`）；
   - `V1`（`row = t%16, ch = t/16, P=68`，+16 B padding 消冲突）：降至 **`202.04 / 290.62` cycles/iter**（`25.25 / 36.33` cycles/`LDS.128`，加速 **`5.07x / 7.05x`**）；
   - `V2`（`row = t/8, ch = t%8, P=64`，同相位沿连续 128 B 行展开，无需 padding）：降至 **`185.88 / 283.45` cycles/iter**（`23.23 / 35.43` cycles/`LDS.128`，加速 **`5.51x / 7.22x`**）。
4. **SW64 Staging Face 写出宽度（`smem_sw64_row_face_store_width`）周期对比**：
   - `lane = row`、64 B row pitch、SW64 swizzle（512 iters，15 launches 中位数，两种写法落盘的 2,048 个 word 位级完全一致）：
   - 窄写 `st.shared.u32`×16（4-way bank conflict）：128 / 256 线程耗时 **`240.14 / 480.32` cycles/iter**；
   - 宽写 `st.shared.v4.b32`×4（`STS.128`，无冲突）：降至 **`70.34 / 128.71` cycles/iter**，加速 **`3.41x / 3.73x`**。
5. **NCU 硬件计数器权限探测实况**：
   - 在容器内执行 `ncu --metrics l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,... --csv` 返回退出码 `1`，报错原文：`==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0.`（已原样记录于 [`ncu_probe.json`](../../../probes/pro6000/logs-016/ncu_probe.json)）。因此当前容器需依赖 `%clock64` 与静态 SASS 进行 shared memory conflict 归因，不伪造 NCU 硬件计数器读数。

## Shared Memory 周期与静态 SASS 汇总表（`iters=512`，15 次 launch 中位数）
源码见 [`smem_atoms_swizzle.cu`](../../../probes/pro6000/smem_atoms_swizzle.cu)，驱动见 [`run_smem_atoms_swizzle.py`](../../../probes/pro6000/run_smem_atoms_swizzle.py)，审计见 [`sass-counts.json`](../../../probes/pro6000/logs-016/sass-counts.json)：

| 实验组 | 变体 | 128 线程 (4 warps) cycles/iter [min, max] | 256 线程 (8 warps) cycles/iter [min, max] | 相对冲突基线加速比 (128T / 256T) | 关键静态 SASS 指令统计 (`all_histogram`, 全部 `0 LDL/STL`) |
|---|---|---|---|---|---|
| **A. Matrix Atoms (`4×STSM.x4 + 4×LDSM.x4.trans`)** | `unswizzled_128B` (`kSwizzle=0`) | 1024.28 [1024.28, 1024.29] (256.07/pair) | 2048.06 [2048.05, 2048.07] (512.01/pair) | 1.00x / 1.00x | 640: `STSM.16.M88.4`×116, `LDSM.16.MT88.4`×116, `LOP3.LUT`×121, `MOV`×220 |
| **A. Matrix Atoms (`4×STSM.x4 + 4×LDSM.x4.trans`)** | `sw128_xor` (`kSwizzle=1`) | **224.69** [224.68, 224.72] (**56.17**/pair) | **256.33** [256.32, 256.36] (**64.08**/pair) | **4.56x / 7.99x** | 432: `STSM.16.M88.4`×116, `LDSM.16.MT88.4`×116, `LOP3.LUT`×126, `MOV`×0 |
| **B. Merge Face (`8×ld.shared.v4.f32`)** | `V0_rowmap_P64_8way` (`P=64`) | 1024.24 [1024.24, 1024.24] (128.03/LDS) | 2047.65 [2047.65, 2047.65] (255.96/LDS) | 1.00x / 1.00x | 688: `STS.64`×16, `LDS.128`×56, `FADD.FTZ`×227, `LOP3.LUT`×70 |
| **B. Merge Face (`8×ld.shared.v4.f32`)** | `V1_rowmap_P68_pad16B` (`P=68`) | **202.04** [202.04, 202.04] (**25.25**/LDS) | **290.62** [290.62, 290.62] (**36.33**/LDS) | **5.07x / 7.05x** | 496: `STS.64`×16, `LDS.128`×56, `FADD.FTZ`×227, `LOP3.LUT`×11 |
| **B. Merge Face (`8×ld.shared.v4.f32`)** | `V2_chunkmap_P64` (`P=64`) | **185.88** [185.88, 185.88] (**23.23**/LDS) | **283.45** [283.45, 283.45] (**35.43**/LDS) | **5.51x / 7.22x** | 688: `STS.64`×16, `LDS.128`×56, `FADD.FTZ`×227, `LOP3.LUT`×70 |
| **C. SW64 Row-Face Store (`64B/lane`)** | `sw64_u32_narrow_16x` (`st.shared.u32`×16) | 240.14 [240.14, 240.14] | 480.32 [480.32, 480.32] | 1.00x / 1.00x | 136: `STS`×14, `STS.64`×1, `LOP3.LUT`×16, `IADD3`×43 |
| **C. SW64 Row-Face Store (`64B/lane`)** | `sw64_v4_wide_4x` (`st.shared.v4.b32`×4) | **70.34** [70.34, 70.34] | **128.71** [128.71, 128.71] | **3.41x / 3.73x** | 432: `STS.128`×60, `LOP3.LUT`×21, `IADD3`×105 |

## 收录审核边界

已限定收录[matrix atoms](../../../hw_kb/cuda/sm120/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md)、[merge map](../../../hw_kb/cuda/sm120/merge_face_lds128_read_map.md)、[store width](../../../hw_kb/cuda/sm120/smem_sw64_row_face_store_width.md)。NCU权限失败意味着上文bank conflict倍数是地址分析，不是动态counter实测；周期/SASS差异不能仅归因一个因素。
- merge-face在256T仍以`warp&3`共享初始化face且写相同值；未sanitizer，不能声称race-free。4096输出验证face图像，不是计时load累加结果逐项验证。
- SW64 r3的8warp独立存储已修，但实际仅前4warp共2048words读回检查；256T计时不等于验证全部8张face。
- 原loader/lint独立CPU-only复验与证据见[接入记录](../kb-integration.md)。原失败日志保留，不迁移其它probe的sanitizer认证。

## 环境、复现、历史失败留档与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-016-20261125T121200Z-r3`；编译 13.529s、运行 1.766s，退出码均为 `0`。前后 GPU0 均为 `0% util / 75467 MiB`，既有 `sgl_diffusion` 服务 PID 9639–9646 完好。
- **历史排障记录（完整保留）**：
  - 首轮 `r1`（[`execution-r1-fail.log`](../../../probes/pro6000/logs-016/execution-r1-fail.log)）：`stsm_ldsm_timing_k` 将 `cb_a` 偏移误写为 `cb_a * 8`（8 B 对齐而非 16 B 对齐），触发 `RuntimeError: misaligned address`；
  - 次轮 `r2`（[`execution-r2-fail.log`](../../../probes/pro6000/logs-016/execution-r2-fail.log)）：`sw64_store_width_k` 在 `threads=256`（8 warps）下使用 `(warp & 3)` 共享 4 个 warp 的 smem 区域，导致写回校验竞态；改为每 warp 独立 512 words 后在 `r3` 全部通过。

```sh
R=/ssd1/zhennanc/pro6000-validation-016-20261125T121200Z-r3
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_smem_atoms_swizzle.py"
```

- [成功执行日志](../../../probes/pro6000/logs-016/execution.log)、[完整结果 JSON](../../../probes/pro6000/logs-016/results.json)、[NCU 权限探测 JSON](../../../probes/pro6000/logs-016/ncu_probe.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-016/sass.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-016/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-016/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-016/artifact.json)、[本地哈希](../../../probes/pro6000/logs-016/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-016/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-016/environment-after.log)。
