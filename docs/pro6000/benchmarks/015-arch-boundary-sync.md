# 015：SM120 同步、异步批量搬运与架构专有指令（`elect.sync` / `mbarrier` / `cp.async.bulk` / `CLC` / `tcgen05`）支持边界、周期与 SASS 读数

## 结论
对标原 [`hw_kb/cuda/sm100/elect_one.md`](../../../hw_kb/cuda/sm100/elect_one.md)、[`mbarrier_wait_encoding.md`](../../../hw_kb/cuda/sm100/mbarrier_wait_encoding.md) 与 [`cp_async_bulk_1d_mbarrier_gather.md`](../../../hw_kb/cuda/sm100/cp_async_bulk_1d_mbarrier_gather.md)，在 PRO6000 (`sm_120` / `sm_120a`) 上完成编译期指令边界与运行期 GPU 实测（compile/run/audit 退出码均为 `0`）：

1. **编译期指令支持矩阵（`-arch=sm_120` vs `-arch=sm_120a`，CUDA 13.0 `V13.0.88`）**：
   - **`tcgen05` / `TMEM` 明确不支持**：无论在 `-arch=sm_120` 还是 `-arch=sm_120a` 下，`tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32` 与 `tcgen05.mma.cta_group::1.kind::f16` 均被 `ptxas` 报错拒绝（退出码 `255`，报错原文：`Instruction 'tcgen05.alloc' / 'tcgen05.mma' not supported on .target 'sm_120'`、`Feature '.cta_group::1' / '.kind::f16' not supported on .target 'sm_120'`）。算子生成 Agent 在 SM120 上严禁生成 `tcgen05.*` 或 `TMEM` 指令，Tensor Core 必须走 `mma.sync`（`HMMA`）。
   - **`elect.sync`、`mbarrier`、`cp.async.bulk`、`clusterlaunchcontrol.try_cancel` 原生支持**：在 `-arch=sm_120` 与 `-arch=sm_120a` 下均编译通过（退出码 `0`），分别生成 `ELECT`、`SYNCS.EXCH.64` / `SYNCS.ARRIVE.TRANS64` / `SYNCS.PHASECHK.TRANS64[.TRYWAIT]` / `NANOSLEEP.SYNCS`、`UBLKCP.S.G` 以及 `UGETNEXTWORKID.SELFCAST`。
2. **`elect.sync` 契约与周期**：
   - 5 项选举契约（无选举对照 `[32,32,32,32]`、warp 级 `elect.sync` `[1,1,1,1]`、CTA 级 `warp==0 && elect` `[1,0,0,0]`、分歧掩码 `__activemask()` `[1,1,1,1]` 且 leader lane 均在活跃掩码内、`elect -> init -> __syncthreads -> arrive/wait` 128 线程发布）与新屏障 parity 惯例（arrive 前 parity 1 为真/0 为假，arrive 后 parity 0 为真/1 为假）全部 PASS。
   - 单线程 shared 累加循环（1024 iters，20 launches 中位数）：`elect.sync` (`ELECT`) 为 **`47.65` cycles/iter**，显式 `lane == 0` (`ISETP.NE.AND`) 为 **`45.15` cycles/iter**。
3. **`mbarrier` 三种等待编码的 SASS 与周期**：
   - SASS 区分：`try_wait` 无 hint 仅生成 `SYNCS.PHASECHK.TRANS64.TRYWAIT`（`0 NANOSLEEP`）；`try_wait` 带 `1000 ns` hint 生成 `SYNCS.PHASECHK.TRANS64.TRYWAIT` + `@!P1 NANOSLEEP.SYNCS 0x3e8` + `@!P1 SYNCS.PHASECHK.TRANS64`；`test_wait` 自旋生成 `SYNCS.PHASECHK.TRANS64`（无 `.TRYWAIT`，`0 NANOSLEEP`）。
   - Fast-path（已到达，1024 iters）：`try_wait` 无 hint 与带 hint 均为 **`64.19` cycles/wait**；`test_wait` 循环为 **`121.19` cycles/wait**。
   - Producer-consumer 2-slot ping-pong 真实等待（512 handshakes，20 launches 中位数，1 CTA / 32 CTAs）：**无 hint `try_wait` 最快，为 `119.55 / 119.55` cycles/handshake**；`test_wait` 自旋为 **`150.61 / 150.62` cycles/handshake**（慢 `1.26x`）；带 `1000 ns` hint 的 `try_wait` 最慢，为 **`168.16 / 168.17` cycles/handshake**（慢 `1.41x`）。
4. **`cp.async.bulk` 1D gather + `mbarrier::complete_tx::bytes` 关键 SASS 差异**：
   - `.shared::cluster` 与 `.shared::cta` 两种拼写在 12 组 2-slot 环测试（92,160 个元素，含 `-1` 负索引哨兵无分支钳位）下数值误差均为 `0.0`，主拷贝指令均为 `UBLKCP.S.G`（16 条）。
   - **关键陷阱**：在 `-arch=sm_120` 下，`.shared::cluster` 拼写会让 `ptxas` 额外生成 **16 次 `LEPC` + `CALL.ABS.NOINC` 地址检查子程序调用**，使全函数静态指令数膨胀至 **736 条（含 120 条 `MOV`、69 条 `R2UR`）**；而改为 **`.shared::cta`** 后，完全消除了 `CALL.ABS.NOINC`，全函数静态指令数降至 **336 条（仅 15 条 `MOV`、19 条 `R2UR`）**。因此单 CTA 内使用 `cp.async.bulk` 在 SM120 上应优先使用 `.shared::cta`。

## (A) 编译期指令支持矩阵（`nvcc -O3 -arch=<arch> -c`，CUDA 13.0 `V13.0.88`）
完整输出见 [`compile_matrix.json`](../../../probes/pro6000/logs-015/compile_matrix.json)：

| PTX 指令 / 特性片段 | `-arch=sm_120` | `-arch=sm_120a` | 生成的关键 SASS 指令 或 `ptxas` 报错原文 |
|---|---|---|---|
| `elect.sync rx\|px, 0xffffffff;` | PASS (exit 0) | PASS (exit 0) | `ELECT P0, UR6, PT` |
| `mbarrier.init/arrive/try_wait/test_wait.shared::cta.b64` | PASS (exit 0) | PASS (exit 0) | `SYNCS.EXCH.64`, `SYNCS.ARRIVE.TRANS64.A1T0`, `SYNCS.PHASECHK.TRANS64.TRYWAIT`, `NANOSLEEP.SYNCS 0x3e8`, `SYNCS.PHASECHK.TRANS64` |
| `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` | PASS (exit 0) | PASS (exit 0) | `UBLKCP.S.G [UR6], [UR4], UR8`（但在复杂寻址下附带 `CALL.ABS.NOINC`） |
| `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` | PASS (exit 0) | PASS (exit 0) | `UBLKCP.S.G [UR6], [UR4], UR8`（直接内联寻址，无 `CALL.ABS.NOINC`） |
| `clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128` | PASS (exit 0) | PASS (exit 0) | `UGETNEXTWORKID.SELFCAST [UR4], [UR5]` |
| `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32` | **FAIL (exit 255)** | **FAIL (exit 255)** | `error: Instruction 'tcgen05.alloc' not supported on .target 'sm_120'`; `Feature '.cta_group::1' not supported on .target 'sm_120'` |
| `tcgen05.mma.cta_group::1.kind::f16` | **FAIL (exit 255)** | **FAIL (exit 255)** | `error: Instruction 'tcgen05.mma' not supported on .target 'sm_120'`; `Feature '.cta_group::1' / '.kind::f16' not supported on .target 'sm_120'` |

## (B) 运行期 `mbarrier` 等待编码与 `elect.sync` 周期、SASS 统计
源码见 [`arch_boundary_sync.cu`](../../../probes/pro6000/arch_boundary_sync.cu)，驱动见 [`run_arch_boundary_sync.py`](../../../probes/pro6000/run_arch_boundary_sync.py)，原工具 SASS 统计见 [`sass-counts.json`](../../../probes/pro6000/logs-015/sass-counts.json)（全部 10 个编译函数均 `0 LDL/STL` spill）：

| 基准测试 / 变体 | 关键同步 SASS 计数（全函数） | Fast-path (1024 iters) 中位数 [min, max] cycles | Ping-pong 1 CTA (512 iters) 中位数 [min, max] cycles/handshake | Ping-pong 32 CTAs (512 iters) 中位数 [min, max] cycles/handshake |
|---|---|---|---|---|
| `try_wait` 无 hint (`kEnc=0`) | `TRYWAIT`×10 (fast) / ×20 (pp), `NANOSLEEP`×0 | **64.19** [64.19, 64.19] | **119.55** [119.55, 119.55] (prod 119.34 / cons 119.76) | **119.55** [119.55, 119.55] (prod 119.35 / cons 119.77) |
| `try_wait` 带 `1000 ns` hint (`kEnc=1`) | `TRYWAIT`×10, `NANOSLEEP.SYNCS`×5 (fast)/×10 (pp), `PHASECHK`×5/×10 | **64.19** [64.19, 64.19] | **168.16** [168.16, 168.16] (prod 167.87 / cons 168.46) | **168.17** [168.14, 168.19] (prod 167.88 / cons 168.47) |
| `test_wait` 自旋 (`kEnc=2`) | `PHASECHK`×5 (fast) / ×10 (pp), `TRYWAIT`×0, `NANOSLEEP`×0 | **121.19** [121.19, 121.19] | **150.61** [150.61, 150.61] (prod 150.32 / cons 150.90) | **150.62** [150.62, 150.62] (prod 150.33 / cons 150.91) |
| `elect_timing_k<0>` (`elect.sync`) | `ELECT`×5, 静态总指令 80 | **47.65** [47.65, 47.65] cyc/iter | — | — |
| `elect_timing_k<1>` (`lane == 0`) | `ISETP.NE.AND`×4, `ELECT`×0, 静态总指令 80 | **45.15** [45.15, 45.15] cyc/iter | — | — |

## (C) `cp.async.bulk` 1D Gather Ring 两种 Scope 的 SASS 与正确性对比

| Kernel 变体 | PTX 指令前缀 | 测试样本与输出元素 | `max_diff` | `UBLKCP.S.G` 数量 | `CALL.ABS.NOINC` 数量 | `MOV` / `R2UR` 数量 | 全函数静态 SASS 总指令数 |
|---|---|---|---|---|---|---|---|
| `bulk_gather_ring_k<0>` | `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` | 6 组 (1/4 CTAs × 1/3/4 tiles), 46,080 floats | `0.0` | 16 | **16** | 120 / 69 | **736** |
| `bulk_gather_ring_k<1>` | `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` | 6 组 (1/4 CTAs × 1/3/4 tiles), 46,080 floats | `0.0` | 16 | **0** | 15 / 19 | **336** |

## 环境、复现与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 执行前确认 Pod 上 014 已完全退出，严格串行单卡运行；独立远端目录 `/ssd1/zhennanc/pro6000-validation-015-20261125T115800Z`；编译阶段 24.642s（含 14 次 `nvcc -c` 矩阵探针 + `load_cuda_entry`），运行阶段 1.816s，退出码均为 `0`。
- 前后 GPU0 均为 `0% util / 75467 MiB`（SM `2295–2302 MHz`，mem `12481 MHz`），既有 `sgl_diffusion::scheduler_U0..U7`（PID 9639–9646）完好无损。

```sh
R=/ssd1/zhennanc/pro6000-validation-015-20261125T115800Z
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_arch_boundary_sync.py"
```

- [执行日志](../../../probes/pro6000/logs-015/execution.log)、[完整结果 JSON](../../../probes/pro6000/logs-015/results.json)、[编译矩阵 JSON](../../../probes/pro6000/logs-015/compile_matrix.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-015/sass.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-015/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-015/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-015/artifact.json)、[本地哈希](../../../probes/pro6000/logs-015/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-015/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-015/environment-after.log)。
- 边界声明：`tcgen05` 的拒绝结论基于 CUDA 13.0 (`V13.0.88`) `ptxas` 对 `.target sm_120`（含 `-arch=sm_120` 与 `-arch=sm_120a`）的编译期实测；`clusterlaunchcontrol.try_cancel` 本轮仅验证了编译期降低为 `UGETNEXTWORKID.SELFCAST`，未跑运行期 persistent 队列；本轮新增源码未跑 sanitizer；已限定收录[elect](../../../hw_kb/cuda/sm120/elect_one.md)、[wait编码](../../../hw_kb/cuda/sm120/mbarrier_wait_encoding.md)、[bulk gather](../../../hw_kb/cuda/sm120/cp_async_bulk_1d_mbarrier_gather.md)。无hint是所测ring最快的建议，不是所有SM120 wait必须使用的普适证明；tcgen05拒绝确立本工具链生成禁用边界，不能单凭编译失败声称完整物理TMEM能力盘点。原loader/lint CPU-only检查见[接入记录](../kb-integration.md)。
