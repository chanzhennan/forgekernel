# 012：`MUFU.EX2`、`F2FP`、`HFMA2` (`bf16x2`) 与 `fma.f32x2` 的周期、重叠与 SASS 读数

## 结论
对标原 [`hw_kb/cuda/sm100/mufu_f2fp_ffma2_issue_overlap.md`](../../../hw_kb/cuda/sm100/mufu_f2fp_ffma2_issue_overlap.md)，在 PRO6000 (`sm_120`) 上实测通过：240 次定时/数值调用（737,280 个输出元素）与 8 组 `cvt.rn.bf16x2.f32` 位级边界测试全部通过（纯 `F2FP` / `HFMA2` / `fma.f32x2` 误差 `0.0`，含 `MUFU.EX2` 最大绝对误差 `5.960464e-08`），所有 16 个编译出的 kernel 均 `0 LDL/STL` spill。

**关键 SM120 架构事实**：
1. 在 `sm_120`（及 `sm_120a`）上，PTX `fma.rn.ftz.f32x2` 在线程私有寄存器（R）上**不会生成单条 `FFMA2` SASS 指令**，而是被 `ptxas` 拆解为 **2 条标量 `FFMA.FTZ`**（16 次 PTX `fma.f32x2` 在循环体内生成 32 条 `FFMA.FTZ` + 1 条常数构造 `HFMA2` + 4 条 `MOV`）。
2. PTX `fma.rn.bf16x2` 在 `sm_120` 上原生生成单条 **`HFMA2.BF16_V2`**（16 次生成 16 条 `HFMA2.BF16_V2`，0 条额外 `MOV`）。
3. `MUFU.EX2` 与 `F2FP.BF16.F32.PACK_AB` 混合发射重叠度在 1 / 2 warps per SMSP 下达 **1.00 / 1.03**（完全隐藏在 MUFU 周期下，不争抢 MUFU 管道）；`2 MUFU : 1 F2FP : 1 HFMA2/FFMA` 混合段在 1 / 2 warps per SMSP 下耗时与单独 `MUFU.EX2` 仅差 `-1.3 ~ +2.0` cycles/iter。
4. `F2FP` 与 `fma.f32x2`（32 条 `FFMA.FTZ`）同循环混发时，编译器插入 24 条 `MOV`，循环体膨胀至 76 条静态指令，重叠度为负（`-0.09 / -0.33`）；而 `F2FP` 与 `HFMA2.BF16_V2` 混发无额外 `MOV`（35 条指令），重叠度为 **0.77 / 0.77**。

## 实现与测量口径
- [CUDA 源码](../../../probes/pro6000/mufu_f2fp.cu)、[驱动](../../../probes/pro6000/run_mufu_f2fp.py)、[原工具审计](../../../probes/pro6000/audit_mufu_f2fp.py)。
- 沿用原 `mufu_f2fp_ffma2_issue_overlap.md` 的 `pipe_k<kMu, kCv, kBf, kF2, kLat>` 与 `seg_k<kUseBf16>` 结构：
  - 1 CTA，`threads=128`（1 warp / SMSP）与 `threads=256`（2 warps / SMSP），`iters=1024`。
  - `NCH=16`：吞吐/发射模式（`kLat=false`）每迭代更新 16 条独立寄存器链；延迟模式（`kLat=true`）固定更新 `j=0` 形成长度 16 的真依赖链（`MUFU` 的 15 条 `FADD.FTZ`+`MUFU.EX2` 位于循环体内，第 1 条被 `ptxas` 提至循环入口并在回跳前闭合 16 步依赖环，静态总数仍为 16 对）。
  - 每个设置在同任务内运行 1 次 warmup + 7 次测量（正逆序交替），每 warp lane 0 记录 `clock64()` 差值，取 7 次 launch 的 warp 中位数。
- **N2 位级打包测试**（`pack_probe_k`）：验证 `cvt.rn.bf16x2.f32` 对常规浮点数、tie-to-even（`0x3F808000 -> 0x3F80`、`0x3F818000 -> 0x3F82`）、subnormal 不冲零且 RN 舍入（`0x00018000 -> 0x0002`、`0x00008000 -> 0x0000`）、正负零、无穷大以及 quiet/signaling NaN 规范化为 `0x7FFF`，8 组样本 `mismatch=0`。

## 单类指令周期与 SASS 统计（`iters=1024`，7 次 launch 中位数）

| 类别 (每迭代 16 次 PTX 操作) | 1 warp/SMSP (`threads=128`) cycles/iter (per op) | 2 warps/SMSP (`threads=256`) cycles/iter (per op) | 依赖链延迟 1 / 2 warps (cycles/hop) | 循环体静态 SASS 指令数与构成 (`loop_histogram`) |
|---|---|---|---|---|
| `MUFU.EX2` (`ex2a(-x)`, 含取反 `FADD.FTZ`) | 156.30 [156.28, 156.30] (**9.77**) | 281.13 [281.08, 281.16] (**17.57**) | **24.08 / 24.12** (385.30 / 385.97 per iter) | 35: `MUFU.EX2`×16, `FADD.FTZ`×16, `UIADD3`×1, `UISETP`×1, `BRA.U`×1 |
| `F2FP.BF16.F32.PACK_AB` (`cvt.rn.bf16x2.f32`) | 43.31 [43.27, 43.32] (**2.71**) | 65.96 [65.85, 66.00] (**4.12**) | **4.52 / 4.62** (72.32 / 73.99 per iter) | 19: `F2FP`×16, `UIADD3`×1, `UISETP`×1, `BRA.U`×1 |
| `HFMA2.BF16_V2` (`fma.rn.bf16x2`) | 42.04 [42.04, 42.06] (**2.63**) | 70.02 [70.01, 70.05] (**4.38**) | **4.44 / 4.50** (71.04 / 72.06 per iter) | 19: `HFMA2.BF16_V2`×16, `UIADD3`×1, `UISETP`×1, `BRA.U`×1 |
| `fma.rn.ftz.f32x2` (SM120 拆为 2×`FFMA.FTZ`/op) | 53.04 [53.04, 53.07] (**3.32** per pair / 1.66 per FFMA) | 88.02 [87.96, 88.06] (**5.50** per pair / 2.75 per FFMA) | **5.07 / 5.44** (81.04 / 87.06 per iter) | 40: `FFMA.FTZ`×32, `MOV`×4, `HFMA2`×1, `UIADD3`×1, `UISETP`×1, `BRA.U`×1 |

## 双类混合发射重叠度（Pairwise Mixed Issue）
重叠度公式：$\text{overlap} = (T_a + T_b - T_{ab}) / (T_a + T_b - \max(T_a, T_b))$。

| 组合 | 1 warp/SMSP: 实测 $T_{ab}$ / $T_a+T_b$ / $\max$ → overlap | 2 warps/SMSP: 实测 $T_{ab}$ / $T_a+T_b$ / $\max$ → overlap | 循环体静态 SASS 指令数与构成 |
|---|---|---|---|
| `MUFU.EX2` + `F2FP` | 156.35 / 199.61 / 156.30 → **1.00** (0.999) | 279.01 / 347.09 / 281.13 → **1.03** | 51: `MUFU`×16, `FADD`×16, `F2FP`×16, 控制×3 |
| `MUFU.EX2` + `HFMA2.BF16_V2` | 165.03 / 198.34 / 156.30 → **0.79** | 279.95 / 351.15 / 281.13 → **1.02** | 51: `MUFU`×16, `FADD`×16, `HFMA2.BF16_V2`×16, 控制×3 |
| `F2FP` + `HFMA2.BF16_V2` | 53.04 / 85.35 / 43.31 → **0.77** | 85.03 / 135.98 / 70.02 → **0.77** | 35: `F2FP`×16, `HFMA2.BF16_V2`×16, 控制×3 |
| `MUFU.EX2` + `fma.f32x2` (32×`FFMA`) | 159.03 / 209.34 / 156.30 → **0.95** | 288.47 / 369.16 / 281.13 → **0.92** | 94: `MUFU`×16, `FADD`×16, `FFMA`×32, `MOV`×26, `HFMA2`×1, 控制×3 |
| `F2FP` + `fma.f32x2` (32×`FFMA`) | 100.05 / 96.36 / 53.04 → **-0.09** | 176.04 / 153.98 / 88.02 → **-0.33** | 76: `F2FP`×16, `FFMA`×32, `MOV`×24, `HFMA2`×1, 控制×3 |

## 2 : 1 : 1 混合段（每迭代 16 `MUFU.EX2` + 8 `F2FP` + 8 `HFMA2` 或 `fma.f32x2`）

| 混合段变体 | 1 warp/SMSP: 实测 / MUFU only / 单类折算和 | 2 warps/SMSP: 实测 / MUFU only / 单类折算和 | 循环体静态 SASS 指令数与构成 |
|---|---|---|---|
| `seg_211_bf16x2` (`HFMA2.BF16_V2`×8) | **158.35** / 156.30 / 198.97 (+2.05 vs MUFU) | **279.79** / 281.13 / 349.12 (-1.34 vs MUFU) | 51: `MUFU`×16, `FADD`×16, `F2FP`×8, `HFMA2.BF16_V2`×8, 控制×3 |
| `seg_211_f32x2` (`FFMA.FTZ`×16) | **156.39** / 156.30 / 204.47 (+0.09 vs MUFU) | **281.76** / 281.13 / 358.13 (+0.63 vs MUFU) | 64: `MUFU`×16, `FADD`×16, `F2FP`×8, `FFMA.FTZ`×16, `MOV`×4, `HFMA2`×1, 控制×3 |

## 环境、复现与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-012-20261125T112000Z`；编译限时 180s（实测 11.321s），运行限时 60s（实测 2.167s），compile/run/remote/kubectl 退出码均为 0。显式设备内存分配最大 `256*16*4*2 + 8*8 = 32,832` 字节。
- 运行中 host 采样 GPU0 时钟为 SM `2302 MHz`、mem `12481 MHz`；前后既有 `sgl_diffusion::scheduler_U0..U7`（PID 9639–9646）保持完好，未 kill/restart/修改服务。

```sh
R=/ssd1/zhennanc/pro6000-validation-012-20261125T112000Z
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_mufu_f2fp.py"
```

- [执行日志](../../../probes/pro6000/logs-012/execution.log)、[完整周期/重叠/误差 JSON](../../../probes/pro6000/logs-012/results.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-012/sass.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-012/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-012/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-012/artifact.json)、[本地哈希](../../../probes/pro6000/logs-012/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-012/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-012/environment-after.log)。
- 边界声明：本项为单 CTA microbenchmark 账本事实，包含循环控制与编译器插入的 `MOV` / 取反 `FADD.FTZ`；未运行 NCU 管道计数器或 sanitizer，不直接等同于整算子端到端加速。主代理审核后已收录[SM120 KB条目](../../../hw_kb/cuda/sm120/mufu_f2fp_ffma2_issue_overlap.md)，原loader/lint独立CPU-only复验通过，详见[接入记录](../kb-integration.md)。
