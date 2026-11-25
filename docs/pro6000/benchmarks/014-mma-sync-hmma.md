# 014：`mma.sync.aligned.m16n8k16` (`f16` / `bf16`) + `ldmatrix.x4` 寄存器喂数周期、映射与 SASS 读数

## 结论
对标原 [`hw_kb/cuda/sm100/mma_sync_hmma_run_register_feed.md`](../../../hw_kb/cuda/sm100/mma_sync_hmma_run_register_feed.md)，在 PRO6000 (`sm_120`) 上实测通过：
1. **指令可用性与双向斜坡（Double-Edge Bijection）映射**：PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`（SASS `HMMA.16816.F32`）、`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`（SASS `HMMA.16816.F32.BF16`）与 `ldmatrix.sync.aligned.m8n8.x4.shared.b16`（SASS `LDSM.16.M88.4`）在 `-arch=sm_120` 下全部原生支持。25 组 `m16n8k16` 矩阵样本（含 A/B/C 双向行列斜坡、上/下半 K 映射、16 个 k-slice 基向量与正负稠密矩阵）× 2 种精度（`f16`/`bf16`）× 3 种喂数路径 = **150 组 tile 测试（19,200 个输出元素）全部 `max_diff=0.0`**，前后 8-float guard 完好。
2. **SM120 与 B200 (SM100) 的关键 HMMA 流水线差异**：
   - 在 PRO6000 (`sm_120`) 上，`f16` 与 `bf16` 的 `HMMA.16816.F32` 具有完全相同的周期曲线：同累加器背靠背延迟（`D=1`，1 warp/SMSP）约为 **`29.82 ~ 29.83` cycles/HMMA**（对比 B200 为 `24.21` cycles）。
   - 在 **2 warps / SMSP**（`threads=256`）下，SM120 在 **`D >= 2` 即达到饱和，每 SMSP 约为 `15.87 ~ 15.96` cycles / HMMA**（每 warp 约 `31.74 ~ 31.93` cycles/HMMA），约为 B200（`8.02` cycles/HMMA/SMSP）的 **2 倍周期（即每 SMSP Tensor Core `m16n8k16` 吞吐约为 B200 的一半）**；当 `D=4, 8` 时因 `ptxas` 在循环体内插入 `2` / `20` 条寄存器 `MOV`（寄存器压力上升），每 SMSP 周期微增至 `16.48 / 16.86` cycles/HMMA。
3. **Shared Memory A-Quad 喂数路径与 `ldmatrix` 行跨距（Row Pitch）陷阱**：
   - **Row-wise `LDS.128`**（分别读取 `row g` 与 `row g+8` 再交错组装 quad）：循环体内 `ptxas` 被迫插入 **32 条 `MOV`**（总静态指令 53 条），且把前两次 HMMA 的同累加器距离压缩为 `minD=1`；在 1 / 2 warps per SMSP 下耗时 **`34.54 / 64.80` cycles/HMMA per warp**（每 SMSP `34.54 / 32.40`）。
   - **Quad-native `LDS.128`** vs **`ldmatrix.x4`（80 B 无冲突行跨距）**：两者在循环体内均为 **`0` 条 `MOV`**、**24 条静态指令**（8 条 `LDS.128` 或 8 条 `LDSM.16.M88.4` + 8 条 `HMMA.16816.F32` + 控制/NOP），同累加器最小距离保持 `minD=4`；在 1 / 2 warps per SMSP 下耗时分别为 **`26.14 / 36.81`** 与 **`24.64 / 37.54` cycles/HMMA per warp**（每 SMSP 约 **`18.40 / 18.77` cycles/HMMA**），在 2 warps/SMSP 下比 row-wise `LDS.128` 快 **1.73x ~ 1.76x**。
   - **`ldmatrix.x4` 的 64 B 行跨距 bank conflict 实测代价**：虽然静态 SASS 完全相同（0 条 `MOV`、24 条指令），但当行跨距为 64 B（16 个 `uint32_t`）时，8 个相邻行的 16 B 行首地址以 64 B 步进落在相同的 shared memory bank 子集上，导致每 HMMA 周期暴增至 **`64.02 / 126.20` cycles/HMMA per warp**（比 80 B 跨距慢 **2.60x ~ 3.36x**）。

## 审核限定（优先于上文架构推断）
- 数值mode0实际用直接shared标量索引组成qa，两次volatile LDS128的lo/hi并未进入qa；150tiles认证该映射实现，不等同于Fact2 row-wise计时路径任意矩阵数值认证。
- 128/256threads为真实配置，1/2warps每SMSP是名义标签，perSMSP列仅归一化；未测placement/饱和计数器，不能推出B200吞吐一半。BF16 D3未测。
- 64B/80B的周期差与bank地址模式相符，但未NCU动态bank conflict计数，不能独立证明全部慢因；MOV与周期变化也非单因果隔离实验。
- JSON运行中只有一个host样本，SM2295MHz/mem12481MHz；不能以文中2302作为interval时钟或换算ns。

## Fact 1：同累加器依赖距离 `D` 的周期与 SASS 统计（`nrep=1024`，7 次 launch 中位数）
源码见 [`mma_sync_hmma.cu`](../../../probes/pro6000/mma_sync_hmma.cu)，审计脚本见 [`audit_mma_sync_hmma.py`](../../../probes/pro6000/audit_mma_sync_hmma.py)，完整数据见 [`results.json`](../../../probes/pro6000/logs-014/results.json) 与 [`sass-counts.json`](../../../probes/pro6000/logs-014/sass-counts.json)。全部 kernel `0 LDL/STL` spill。

| 精度 (`PTX`) | 距离 `D` | 循环体 `minD` (SASS) | 循环体静态指令 (`HMMA` / `MOV` / 总数) | 1 warp/SMSP (`threads=128`) cyc/HMMA [min, max] | 2 warps/SMSP (`threads=256`) per-warp cyc/HMMA [min, max] | 2 warps/SMSP **per-SMSP** cyc/HMMA |
|---|---|---|---|---|---|---|
| `f16` (`HMMA.16816.F32`) | `D = 1` | 1 | `1 / 0 / 4` | **29.82** [29.81, 29.84] | 33.03 [33.00, 33.06] | **16.52** |
| `f16` (`HMMA.16816.F32`) | `D = 2` | 2 | `2 / 0 / 6` | **23.08** [23.07, 23.09] | 31.74 [31.72, 31.85] | **15.87** |
| `f16` (`HMMA.16816.F32`) | `D = 3` | 3 | `3 / 0 / 8` | **21.11** [21.11, 21.12] | 31.93 [31.88, 31.95] | **15.96** |
| `f16` (`HMMA.16816.F32`) | `D = 4` | 4 | `4 / 2 / 12` | **20.59** [20.58, 20.59] | 32.96 [32.95, 32.97] | **16.48** |
| `f16` (`HMMA.16816.F32`) | `D = 8` | 8 | `8 / 20 / 34` | **19.54** [19.54, 19.54] | 33.73 [33.73, 33.73] | **16.86** |
| `bf16` (`HMMA.16816.F32.BF16`) | `D = 1` | 1 | `1 / 0 / 4` | **29.83** [29.80, 29.85] | 33.04 [33.03, 33.07] | **16.52** |
| `bf16` (`HMMA.16816.F32.BF16`) | `D = 2` | 2 | `2 / 0 / 6` | **23.08** [23.07, 23.09] | 31.78 [31.73, 31.83] | **15.89** |
| `bf16` (`HMMA.16816.F32.BF16`) | `D = 4` | 4 | `4 / 2 / 12` | **20.59** [20.58, 20.59] | 32.96 [32.95, 32.97] | **16.48** |
| `bf16` (`HMMA.16816.F32.BF16`) | `D = 8` | 8 | `8 / 20 / 34` | **19.54** [19.54, 19.54] | 33.73 [33.72, 33.73] | **16.86** |

## Fact 2：Shared Memory A-Quad 喂数路径对比（每轮 2 个 k16 步 × 4 累加器 = 8 条 `HMMA.16816.F32`）

| 喂数路径 (`feed_k<MODE>`) | 循环体 load 指令 | 循环体 `MOV` 数 (`window_moves`) | 循环体静态总指令 (`minD`) | 1 warp/SMSP cyc/HMMA per warp | 2 warps/SMSP cyc/HMMA per warp (**per SMSP**) |
|---|---|---|---|---|---|
| Mode 0: Row-wise `LDS.128` (80 B pitch, 交错组装) | `LDS.128` ×8 | **32** (33) | 53 (`minD = 1`) | **34.54** [34.54, 34.54] | **64.80** (**32.40**) |
| Mode 1: Quad-native `LDS.128` (预交错布局) | `LDS.128` ×8 | **0** (1) | 24 (`minD = 4`) | **26.14** [26.14, 26.14] | **36.81** (**18.40**) |
| Mode 2: `ldmatrix.x4` (`80 B` pitch, 无冲突) | `LDSM.16.M88.4` ×8 | **0** (1) | 24 (`minD = 4`) | **24.64** [24.64, 24.64] | **37.54** (**18.77**) |
| Mode 3: `ldmatrix.x4` (`64 B` pitch, bank conflict 对照) | `LDSM.16.M88.4` ×8 | **0** (1) | 24 (`minD = 4`) | **64.02** [64.02, 64.02] | **126.20** (**63.10**) |

## 环境、复现与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-014-20261125T115300Z`；编译限时 180s（实测 12.1s），运行限时 60s（实测 2.1s），compile/run/remote/kubectl 退出码均为 0。显式设备内存分配 `< 64 KiB`。
- 运行中 host 采样 GPU0 时钟为 SM `2302 MHz`、mem `12481 MHz`；前后 GPU0 均为 `0% util / 75467 MiB`，既有 `sgl_diffusion` 服务 PID 9639–9646 完好。

```sh
R=/ssd1/zhennanc/pro6000-validation-014-20261125T115300Z
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_mma_sync_hmma.py"
```

- [执行日志](../../../probes/pro6000/logs-014/execution.log)、[完整周期与数值验证 JSON](../../../probes/pro6000/logs-014/results.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-014/sass.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-014/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-014/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-014/artifact.json)、[本地哈希](../../../probes/pro6000/logs-014/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-014/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-014/environment-after.log)。
- 边界声明：本项认证了 `m16n8k16` (`f16`/`bf16`) 与 `ldmatrix.x4` 的精确 fragment 映射、静态 SASS 形状与单 CTA 周期曲线；整算子收益仍需在具体 GEMM/Attention 算子内同任务测量。已限定收录[SM120 recipe](../../../hw_kb/cuda/sm120/mma_sync_hmma_run_register_feed.md)，保留上述审核边界；原loader/lint CPU-only复验通过，详见[接入记录](../kb-integration.md)。
