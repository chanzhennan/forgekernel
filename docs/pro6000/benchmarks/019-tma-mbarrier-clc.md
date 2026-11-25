# 019：TMA 2D/3D 张量搬运、mbarrier Ring 循环形态与 CLC 动态工作队列在 SM120 上的实测

## 结论
对标原 [`hw_kb/cuda/sm100/tma_param_desc_inline_ptx.md`](../../../hw_kb/cuda/sm100/tma_param_desc_inline_ptx.md)、[`tma_flat_restage_box_rank.md`](../../../hw_kb/cuda/sm100/tma_flat_restage_box_rank.md)、[`mbarrier_ring_rolled_loop.md`](../../../hw_kb/cuda/sm100/mbarrier_ring_rolled_loop.md)、[`mbarrier_ring_unrolled_const_addr.md`](../../../hw_kb/cuda/sm100/mbarrier_ring_unrolled_const_addr.md) 与 [`cluster_launch_control_work_queue.md`](../../../hw_kb/cuda/sm100/cluster_launch_control_work_queue.md)，在 PRO6000 (`sm_120`) 上实测通过（compile/run/audit 退出码均为 `0`，原 `parse_probe_verdict(audit=True)` 通过，`overall_max_diff = 0.0`）：

1. **TMA 2D Tiled Load/Store（`CUtensorMap` + `UTMALDG.2D` / `UTMASTG.2D`）与 `.shared::cta` vs `.shared::cluster` 陷阱**：
   - `cuTensorMapEncodeTiled` 边界确认：2D `{256, 8}` (`uint16`) 返回 `CUDA_SUCCESS (0)`；box 维度超过 256 的 `{512, 1}` (`uint16` / `uint8`) 以及 SW128 内维超过 128 B 的 `{128, 16}` (`uint16`) 均确定性返回 `CUDA_ERROR_INVALID_VALUE (1)`。
   - 2D 往返（64×256 `uint16` = 16 个 16×64 tile，覆盖 `SWIZZLE_NONE` 与 `SWIZZLE_128B`）：三种路径均 `max_diff=0.0`，且 `SWIZZLE_128B` 在 shared memory 内确有 16B 块置换、经 TMA 写回全局后恢复恒等映射。
   - **关键 SM120 架构陷阱（与 015 1D bulk 完全一致且伴随栈帧）**：在 `-arch=sm_120` 下，`cp.async.bulk.tensor.2d.shared::cta...`（`kScope=0`）生成 **`0` 条 `CALL.ABS.NOINC`、`STACK=0`、`0 LDL/STL`、176 条静态指令（`1 MOV`）**，每 tile 中位耗时 **`915.63 ~ 915.69` cycles**；而写 `.shared::cluster`（`kScope=1`）会触发 **1 条 `CALL.ABS.NOINC`、`STACK=8` bytes（`1 STL`）、208 条静态指令（`11 MOV`）**，每 tile 中位耗时升至 **`1048.13 ~ 1048.19` cycles**（慢 **`132.5` cycles/tile，约 `1.145x`**）。
   - GMEM 描述符路径（`kScope=2`，`fence.proxy.tensormap::generic.acquire.gpu`）：原生生成 `UTMACCTL.IV`×1 + `UTMALDG.2D`×1 + `UTMASTG.2D`×1，`STACK=0`，`max_diff=0.0`。
   - **TMA 3D Flat Restage**：将单段 2,048 `uint16` 折叠为 3D box `(256, 8, 1)`，生成 `UTMALDG.3D`×1（`REG=10, STACK=0`，64 条静态指令），12 段（24,576 元素）全部 `max_diff=0.0`。
2. **`mbarrier` Ring Loop 形态对比（`S=3` 非 2 的幂 vs `S=4` 2 的幂，4 种循环形态，全 `0` spill）**：
   - 8 组配置全部 `max_diff=0.0`（可滚动形态均额外验证非整除 `K=23` 正确性）。
   - **`S=3`（非 2 的幂）**：`rolled_modulo`（`k % 3`）在 SASS 中引入 **`IMAD.HI`×1**；改用 `rolled_running_counter`（`(slot+1==S)?0:slot+1`）彻底消除 **`IMAD.HI`（降至 `0`）**，静态指令数维持 184 条、`REG=27, STACK=0`；`round_unrolled_by_S` 生成 6 条立即数偏移 `PHASECHK`（静态 296 条）；`fully_unrolled_const_K24` 消除 `IMAD.HI` 并生成 32 条立即数偏移 `PHASECHK`（静态 600 条，producer `205.96` / consumer `233.33` cyc/beat，为 `S=3` 最快）。
   - **`S=4`（2 的幂）**：4 种形态均 `IMAD.HI=0`，`rolled_running_counter`（producer `163.71` / consumer `188.75` cyc/beat）与 `fully_unrolled_const_K24`（`162.08 / 188.29` cyc/beat）明显快于 `S=3`（约快 `20%–22%`）。
3. **CLC (`clusterlaunchcontrol.try_cancel` / `query_cancel`) 运行期动态工作队列**：
   - 在 PRO6000（188 SM）上声明 grid = `2048` 个 work items、每 CTA 动态 shared memory = `65,536` bytes（每 SM 驻留 1 个 CTA）：
   - 无论每 item 自旋 `4000` cycles 还是 `0` cycles，4 次采样均稳定表现为：**实际物理启动 `188` 个 CTA**，通过 `UGETNEXTWORKID.SELFCAST`（`REG=18, STACK=0`, 120 条静态指令）动态取消并认领其余 **`1860` 个 work items**（单 CTA 最多认领 `11` 个），全部 `2048` 个 work items **精确处理 1 次、无重无漏（`max_diff=0.0`）**。

## SASS、`cuobjdump -res-usage` 与周期汇总表
源码见 [`tma_mbarrier_clc.cu`](../../../probes/pro6000/tma_mbarrier_clc.cu)，驱动见 [`run_tma_mbarrier_clc.py`](../../../probes/pro6000/run_tma_mbarrier_clc.py)，审计见 [`sass-counts.json`](../../../probes/pro6000/logs-019/sass-counts.json) 与 [`res-usage.log`](../../../probes/pro6000/logs-019/res-usage.log)：

| 模块 / Kernel 变体 | `REG` | `STACK` (B) | `LDL`/`STL` | 静态指令数 | 关键 SASS 指标 (`audit.log`) | 实测周期 / 运行期读数 |
|---|---|---|---|---|---|---|
| **1a. TMA 2D** `kScope=0` (`__grid_constant__` + `.shared::cta`) | 32 | **0** | 0 / 0 | **176** | `UTMALDG.2D`=1, `UTMASTG.2D`=1, **`CALL`=0, `MOV`=1** | **`915.69` (`NONE`) / `915.63` (`SW128`) cyc/tile** |
| **1a. TMA 2D** `kScope=1` (`__grid_constant__` + `.shared::cluster`) | 25 | **8** | 0 / **1** | 208 | `UTMALDG.2D`=1, `UTMASTG.2D`=1, **`CALL`=1, `MOV`=11** | **`1048.19` (`NONE`) / `1048.13` (`SW128`) cyc/tile** (慢 `1.145x`) |
| **1a. TMA 2D** `kScope=2` (`gmem desc` + `acquire fence`) | 32 | **0** | 0 / 0 | 176 | `UTMALDG.2D`=1, `UTMASTG.2D`=1, `UTMACCTL.IV`=1, `CALL`=0 | `max_diff=0.0` (2 swizzle 模式均通过) |
| **1b. TMA 3D** `tma_3d_flat_restage_k` (`box=(256,8,1)`) | 10 | **0** | 0 / 0 | 64 | `UTMALDG.3D`=1, `CALL`=0, `MOV`=1 | 12 段 (24,576 元素) `max_diff=0.0` |
| **2. Ring S=3** `shape=0` (`k % 3`) | 27 | 0 | 0 / 0 | 184 | **`IMAD.HI`=1**, `PHASECHK`=4 (`imm`=0) | prod `210.38` / cons `235.79` cyc/beat (`K=23` PASS) |
| **2. Ring S=3** `shape=1` (`running counter`) | 27 | 0 | 0 / 0 | 184 | **`IMAD.HI`=0**, `PHASECHK`=4 (`imm`=0) | prod `221.00` / cons `245.13` cyc/beat (`K=23` PASS) |
| **2. Ring S=3** `shape=2` (`unroll by S`) | 27 | 0 | 0 / 0 | 296 | `IMAD.HI`=1, `PHASECHK`=12 (`imm`=6) | prod `220.75` / cons `239.46` cyc/beat (`K=23` PASS) |
| **2. Ring S=3** `shape=3` (`full unroll K24`) | 27 | 0 | 0 / 0 | 600 | **`IMAD.HI`=0**, `PHASECHK`=50 (`imm`=32) | prod **`205.96`** / cons **`233.33`** cyc/beat |
| **2. Ring S=4** `shape=0` (`k % 4`) | 27 | 0 | 0 / 0 | 184 | `IMAD.HI`=0, `PHASECHK`=4 (`imm`=0) | prod `163.67` / cons `189.58` cyc/beat (`K=23` PASS) |
| **2. Ring S=4** `shape=1` (`running counter`) | 27 | 0 | 0 / 0 | 184 | `IMAD.HI`=0, `PHASECHK`=4 (`imm`=0) | prod `163.71` / cons `188.75` cyc/beat (`K=23` PASS) |
| **2. Ring S=4** `shape=2` (`unroll by S`) | 27 | 0 | 0 / 0 | 344 | `IMAD.HI`=0, `PHASECHK`=16 (`imm`=10) | prod `171.79` / cons `192.54` cyc/beat (`K=23` PASS) |
| **2. Ring S=4** `shape=3` (`full unroll K24`) | 27 | 0 | 0 / 0 | 600 | `IMAD.HI`=0, `PHASECHK`=50 (`imm`=36) | prod **`162.08`** / cons **`188.29`** cyc/beat |
| **3. CLC Queue** `clc_work_queue_k` (`2048` items) | 18 | **0** | 0 / 0 | 120 | **`UGETNEXTWORKID`=1**, `LDS.128`=1, `PHASECHK`=2 | `188` CTAs 启动，`1860` items 动态认领，全 `2048` 精确 1 次 (`max_diff=0.0`) |

## 环境、复现、历史排障与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-019-20261125T154500Z-r2`；编译 43.350s、运行 2.066s，退出码均为 `0`。前后 GPU0 均为 `0% util / 75467 MiB`（SM `2302 MHz`，mem `12481 MHz`），既有 `sgl_diffusion::scheduler_U0..U7`（PID 9639–9646）完好无损。
- **历史排障留档**：首轮 `r1`（[`execution-r1-fail.log`](../../../probes/pro6000/logs-019/execution-r1-fail.log)）中 `test_tma_box_limits()` 在调用 `cuTensorMapEncodeTiled` 前未初始化 CUDA 主上下文，返回 `CUDA_ERROR_INVALID_CONTEXT (201)`；补加 `cudaFree(0)` 后在 `r2` 全部 28 项一次通过。另外，审计脚本最初对全部函数断言 `STACK=0 / STL=0`，实测捕获了 `kScope=1`（`.shared::cluster`）因 `CALL.ABS.NOINC` 产生 `STACK=8B / STL=1` 的真实架构惩罚，已在 [`audit_tma_mbarrier_clc.py`](../../../probes/pro6000/audit_tma_mbarrier_clc.py) 中仅对 `kScope=1` 放行并如实记录。

```sh
R=/ssd1/zhennanc/pro6000-validation-019-20261125T154500Z-r2
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_tma_mbarrier_clc.py"
```

- [成功执行日志](../../../probes/pro6000/logs-019/execution.log)、[首轮失败日志](../../../probes/pro6000/logs-019/execution-r1-fail.log)、[完整结果 JSON](../../../probes/pro6000/logs-019/results.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-019/sass.log)、[`cuobjdump -res-usage` 日志](../../../probes/pro6000/logs-019/res-usage.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-019/sass-counts.json)、[审计日志](../../../probes/pro6000/logs-019/audit.log)、[原 parser 审计](../../../probes/pro6000/logs-019/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-019/artifact.json)、[本地哈希](../../../probes/pro6000/logs-019/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-019/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-019/environment-after.log)。
- 边界声明：本项为单卡 microbenchmark 与编译/运行期架构事实，未运行 sanitizer；已限定收录[TMA descriptor](../../../hw_kb/cuda/sm120/tma_param_desc_inline_ptx.md)、[box rank](../../../hw_kb/cuda/sm120/tma_flat_restage_box_rank.md)、[rolled ring](../../../hw_kb/cuda/sm120/mbarrier_ring_rolled_loop.md)、[unrolled ring](../../../hw_kb/cuda/sm120/mbarrier_ring_unrolled_const_addr.md)、[CLC](../../../hw_kb/cuda/sm120/cluster_launch_control_work_queue.md)，原CPU loader/lint见[接入记录](../kb-integration.md)。注意roundtrip实际输出input+1；S3 running counter虽消除IMAD.HI但实测比modulo慢；full K24未验K23；188启动CTA是此分配/调度观测，不是普适每SM启动保证。
