# 018：PDL (`griddepcontrol`)、Softmax 段级 ILP 与 Named-Barrier 交接、寄存器数组运行期下标 Local Frame Spill 及 BF16 瞬态拓宽实测

## 结论
对标原 [`hw_kb/cuda/sm100/pdl_griddepcontrol_launch.md`](../../../hw_kb/cuda/sm100/pdl_griddepcontrol_launch.md)、[`softmax_segment_ilp.md`](../../../hw_kb/cuda/sm100/softmax_segment_ilp.md)、[`rmem_array_runtime_index_local_frame.md`](../../../hw_kb/cuda/sm100/rmem_array_runtime_index_local_frame.md) 与 [`rmem_bf16_widen_transient.md`](../../../hw_kb/cuda/sm100/rmem_bf16_widen_transient.md)，在 PRO6000 (`sm_120`) 上实测通过（compile/run/audit 退出码均为 `0`，原 `parse_probe_verdict(audit=True)` 通过，`overall_max_diff = 3.236466e-05`）：

1. **PDL (`griddepcontrol.launch_dependents` / `griddepcontrol.wait`) 双 kernel 背靠背发射**：
   - **SASS 下降**：在 `-arch=sm_120` 下，`griddepcontrol.launch_dependents` 原生生成 **`PREEXIT`**（1 条），`griddepcontrol.wait` 原生生成 **`ACQBULK`**（1 条）。
   - **跨 kernel 可见性与 `%globaltimer` 启动重叠**：当 Producer A 在前半段写完后提前触发 `launch_dependents` 并自旋 `300,000` cycles（约 `130 μs`）再写后半段数据时，Consumer B（以 `cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization` 发射）的前导时间戳比 A 的结束时间戳**提前 `-129,856 ns`（约 `-129.9 μs`）**，且在 `griddepcontrol.wait` 之后读取 A 的全部 32,768 个元素误差为 **`0.0`**；而普通 `<<<>>>` 发射与 `numAttrs=0` 对照组的 B 前导时间戳均在 A 结束后 **`+2,240 ns`（`+2.24 μs`）**，尾触发（`pdl_end_trigger`）将启动间隙压缩至 **`+128 ns`（`+0.13 μs`）**。
   - **原 `timing.py` 配对计时（4,194,304 floats = 16 MiB/tensor，无自旋）**：`plain_launch` device 中位数 `116.74 ~ 116.81 μs` $\to$ `pdl_end_trigger` `115.00 ~ 115.09 μs`（加速 **`1.014x ~ 1.016x`**，节省约 `1.7 ~ 1.8 μs` 跨 kernel 间隙），`pdl_early_trigger` `113.35 ~ 114.91 μs`（加速 **`1.017x ~ 1.018x`**），两侧 `host_bound_ratio` `0.050 ~ 0.053 < 0.5`。
2. **Softmax 段级 ILP 与 Named-Barrier 交接（`softmax_segment_ilp`）**：
   - **`bar.arrive 1, 256` 对寄存器算术位置透明**：将 32 条缩放 `FMUL` 写在 `bar.arrive` 之前（`kOrder=1`）或之后（`kOrder=0`），生成的 SASS **完全一致**（均为 160 条静态指令，`REG=48`，`BAR.ARV` 均位于第 **#60** 条指令，且 `BAR.ARV` 之前均只有 `1` 条 `FMUL` 与 `1` 条 `MUFU`）。
   - **`fmaxf` (`FMNMX`) vs 三元运算符 (`FSETP` + `FSEL`)**：在 `-arch=sm_120` 下，三元 `v > m ? v : m` 编译为 **45 条 `FSETP` + 45 条 `FSEL`**（静态 336 条指令，耗时 **`323.95` cycles/iter**）；改为 `fmaxf` 后编译为 **48 条两输入 `FMNMX`**（注：SM120 此处生成两输入 `FMNMX` 而非 `FMNMX3`，`FSETP=0, FSEL=0`，静态降至 288 条指令），耗时降至 **`248.96` cycles/iter**（快 **`1.30x`，省 `75.0` cycles/iter**）。4 路独立累加器展开（`kVariant=2`）因 `REG` 从 35 增至 42 且单 warp 内 16 条 `MUFU.EX2` 已由硬件发射队列流水化，耗时为 `252.95` cycles/iter（与 1 链 `fmaxf` 持平，相对误差 `3.24e-5`）。
   - **Shared Memory 16 字节标志批量读取**：运行期偏移 `fs[tid*16 + dyn + c]` 退化为 **80 条 `LDS.U8` + 78 条 `PRMT`**（耗时 **`176.43` cycles/iter**）；而编译期可证 16B 对齐（`kFlagMode=1`）或显式 `uint4` 读取（`kFlagMode=2`）均消除全部 `LDS.U8`（`LDS.U8=0`，生成 `LDS.128`），耗时骤降至 **`11.74 / 11.78` cycles/iter**（加速 **`15.0x`**）！
3. **寄存器数组运行期下标导致 Local Frame Spill（`rmem_array_runtime_index_local_frame`）**：
   - **Lesion T（`kMode=0`，运行期下标 `tab[n]` 写 + `tab[it]` 读）**：尽管仅使用 `REG=21`（远低于上限），`cuobjdump -res-usage` 显示 **`STACK=48` bytes**，SASS 含 `6 LDL + 3 STL`，耗时 **`1638.05` cycles/iter**。
   - **Fix K（`kMode=1`，标量游标即产即消）**：**`STACK=0, REG=18, 0 LDL/STL`**，静态指令仅 64 条，耗时降至 **`1301.04` cycles/iter**（快 **`1.26x`**，位级输出与 Lesion T 完全一致）。
   - **Fix U（`kMode=2`，读写双侧 `#pragma unroll` 常量下标 + 谓词守卫）**：**`STACK=0, REG=78, 0 LDL/STL`**，耗时降至 **`1429.43` cycles/iter**（快 **`1.15x`**，位级输出完全一致）。
   - **Fact P（`kMode=3`，16 元素常量下标写 + 单次运行期下标 `arr[idx]` 读）**：`ptxas` 自动将其转换为寄存器选择树，**`STACK=0, REG=34, 0 LDL/STL`**，耗时仅 **`78.34` cycles/iter**。
4. **寄存器 BF16 瞬态拓宽与 `ptxas` 跨站点合并 / 循环外提（`rmem_bf16_widen_transient`）**：
   - 4 种写法在 6,016 行 × 1,024 列 BF16 RMSNorm-scale 写出（含 `cvt.rn.bf16x2.f32` `F2FP`×16）上**位级输出 100% 完全一致**：
   - **`kWidenMode=0` (`naive`)**：两处使用点均用 C++ 拓宽、循环不变量 `w` 在循环前用 C++ 拓宽 $\to$ NVVM 外提 `w` 的 32 个 FP32 副本并合并 `x` 的两次拓宽，导致 **`REG=95, STACK=0`**，拓宽指令 `80` 条（`SHF=45, LOP3=35, PRMT=0`），每行 **`3271.25` cycles**。
   - **`kWidenMode=1` (`opaque`)**：两处使用点改写相同的 `asm volatile("shl.b32/and.b32")`，且 `w` 在使用点用 `asm volatile` 拓宽 $\to$ 阻止了 `w` 的循环外提使寄存器从 `95` 降至 **`REG=71`**，但 **`ptxas` 依然合并了两处文本相同的 `x` 拓宽**（拓宽指令仍为 `80` 条，`PRMT=0`），每行 `3517.13` cycles。
   - **`kWidenMode=2` (`split`)**：使用点 1 改用 `prmt.b32`、使用点 2 用 `shl/and` 打破 `ptxas` 合并，拓宽指令从 `80` 增至 **`112` 条（新增 `32` 条 `PRMT`）**，`STACK=0, REG=80`，每行 `3427.38` cycles。
   - **`kWidenMode=3` (`capped`)**：对 `naive` 强加 `__launch_bounds__(128, 12)` 寄存器上限 $\to$ `ptxas` **不会切换为重算拓宽**（拓宽指令 83 条，`PRMT=0`），而是将驻留的 FP32 副本溢出到栈帧：**`REG=40, STACK=184` bytes，`46 LDL + 46 STL`**，每行耗时暴增至 **`4428.50` cycles**（比未溢出慢 **`1.35x`**）。

## 四项机制的 SASS、`cuobjdump -res-usage` 与周期汇总表
源码见 [`pdl_ilp_rmem.cu`](../../../probes/pro6000/pdl_ilp_rmem.cu)，驱动见 [`run_pdl_ilp_rmem.py`](../../../probes/pro6000/run_pdl_ilp_rmem.py)，审计见 [`sass-counts.json`](../../../probes/pro6000/logs-018/sass-counts.json) 与 [`res-usage.log`](../../../probes/pro6000/logs-018/res-usage.log)：

| 模块 / Kernel 变体 | `REG` | `STACK` (B) | `LDL` / `STL` | 静态总指令数 | 关键指令统计 (`all_histogram`) | 实测周期 / 性能读数 |
|---|---|---|---|---|---|---|
| **1. PDL** `pdl_producer_k<0>` (plain) | 39 | 0 | 0 / 0 | 376 | `PREEXIT`=0 | plain gap: **`+2,240 ns`**; paired device: `116.74–116.81 μs` |
| **1. PDL** `pdl_producer_k<1>` (end trigger) | 39 | 0 | 0 / 0 | 376 | `PREEXIT`=1 | end gap: **`+128 ns`**; paired device: **`115.00–115.09 μs` (`1.015x`)** |
| **1. PDL** `pdl_producer_k<2>` (early trigger) | 39 | 0 | 0 / 0 | 376 | `PREEXIT`=1 | early gap: **`-129,856 ns`**; paired device: **`113.35–114.91 μs` (`1.018x`)** |
| **1. PDL** `pdl_consumer_k<1>` (wait) | 24 | 0 | 0 / 0 | 144 | `ACQBULK`=1 | `numAttrs=0` control gap: **`+2,240 ns`** (`max_diff=0.0`) |
| **2a. Softmax Handoff** `kOrder=0` (after `bar.arrive`) | 48 | 0 | 0 / 0 | **160** | `BAR.ARV` @ **#60**, `fmul_before`=1, `mufu_before`=1 | 与 `kOrder=1` 逐指令完全同构，`max_diff=0.0` |
| **2a. Softmax Handoff** `kOrder=1` (before `bar.arrive`) | 48 | 0 | 0 / 0 | **160** | `BAR.ARV` @ **#60**, `fmul_before`=1, `mufu_before`=1 | 与 `kOrder=0` 逐指令完全同构，`max_diff=0.0` |
| **2b. Softmax Max/ILP** `kVariant=0` (ternary max) | 35 | 0 | 0 / 0 | 336 | `FSETP`=45, `FSEL`=45, `FMNMX`=3, `MUFU`=51 | **`323.95` cyc/iter** [323.93, 324.01] |
| **2b. Softmax Max/ILP** `kVariant=1` (`fmaxf` 1-chain) | 35 | 0 | 0 / 0 | **288** | `FSETP`=0, `FSEL`=0, **`FMNMX`=48**, `MUFU`=51 | **`248.96` cyc/iter** [248.93, 248.98] (**快 `1.30x`**) |
| **2b. Softmax Max/ILP** `kVariant=2` (`fmaxf` 4-chain) | 42 | 0 | 0 / 0 | 288 | `FSETP`=0, `FSEL`=0, `FMNMX`=48, `MUFU`=51 | **`252.95` cyc/iter** (`rel_diff = 3.24e-5`) |
| **2c. Byte Flags** `kFlagMode=0` (runtime offset) | 33 | 0 | 0 / 0 | 336 | **`LDS.U8`=80**, `LDS.128`=0, `PRMT`=78 | **`176.43` cyc/iter** [176.40, 176.47] |
| **2c. Byte Flags** `kFlagMode=1` (aligned const) | 18 | 0 | 0 / 0 | **152** | `LDS.U8`=0, **`LDS.128`=3**, `PRMT`=21 | **`11.74` cyc/iter** [11.71, 11.74] (**快 `15.0x`**) |
| **2c. Byte Flags** `kFlagMode=2` (explicit `uint4`) | 27 | 0 | 0 / 0 | 224 | `LDS.U8`=0, **`LDS.128`=1**, `SHF`=37 | **`11.78` cyc/iter** [11.74, 11.79] (**快 `15.0x`**) |
| **3. Local Frame** `kMode=0` (Lesion T runtime table) | 21 | **48** | **6 / 3** | 112 | runtime `tab[n]`/`tab[it]` $\to$ stack frame | **`1638.05` cyc/iter** [1636.87, 1638.48] |
| **3. Local Frame** `kMode=1` (Fix K scalar cursor) | **18** | **0** | **0 / 0** | **64** | consume on the fly | **`1301.04` cyc/iter** [1298.84, 1301.22] (**快 `1.26x`**) |
| **3. Local Frame** `kMode=2` (Fix U unrolled + guard) | 78 | **0** | **0 / 0** | 664 | constant indices in registers | **`1429.43` cyc/iter** [1427.42, 1431.22] (**快 `1.15x`**) |
| **3. Local Frame** `kMode=3` (Fact P peek-16 1 read) | 34 | **0** | **0 / 0** | 480 | register selection tree | **`78.34` cyc/iter** [78.16, 78.44] |
| **4. BF16 Widen** `kWidenMode=0` (`naive` C++) | **95** | 0 | 0 / 0 | 328 | `widen_ops`=80 (`PRMT`=0, `SHF`=45, `LOP3`=35, `F2FP`=16) | **`3271.25` cyc/row** (bitwise exact) |
| **4. BF16 Widen** `kWidenMode=1` (`opaque` same asm) | **71** | 0 | 0 / 0 | 328 | `widen_ops`=80 (`PRMT`=0, `SHF`=45, `LOP3`=35, `F2FP`=16) | **`3517.13` cyc/row** (stops `w` hoist, `x` still merged) |
| **4. BF16 Widen** `kWidenMode=2` (`split` `prmt`+`shl`) | 80 | 0 | 0 / 0 | 360 | `widen_ops`=`112` (**`PRMT`=32**, `SHF`=30, `LOP3`=35) | **`3427.38` cyc/row** (breaks `ptxas` merge) |
| **4. BF16 Widen** `kWidenMode=3` (`capped` LB 128,12) | 40 | **184** | **46 / 46** | 424 | `widen_ops`=83 (`PRMT`=0), spills instead of recomputing | **`4428.50` cyc/row** (**慢 `1.35x`**) |

## 收录审核限定

已收录[PDL](../../../hw_kb/cuda/sm120/pdl_griddepcontrol_launch.md)、[softmax段](../../../hw_kb/cuda/sm120/softmax_segment_ilp.md)、[local frame](../../../hw_kb/cuda/sm120/rmem_array_runtime_index_local_frame.md)、[BF16拓宽](../../../hw_kb/cuda/sm120/rmem_bf16_widen_transient.md)，原CPU-only loader/lint见[接入记录](../kb-integration.md)。
- PDL early repeat1的同对plain device为115.39712μs，不能统一套用116.74–116.81；KB逐paired保留分母与比值。
- ILP四链绝对差.0529785、相对3.236466e-5按r2相对容差通过；非bitwise等价，整体max_diff字段不是全输出绝对误差上限。
- Fact P为不同工作负载，不能与T/K/U当等工作量加速。
- widen_ops包含SHF/LOP3/PRMT及IMAD.U32/IMAD.SHL.U32；split112含IMAD15，不等于112个独立语义拓宽。cycle范围和最终packed BF16相等不证明中间FP32逐值等价。
- 无sanitizer或NCU动态pipe/occupancy归因；四链近似持平的硬件队列解释未单独验证。

## 环境、复现、历史排障与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-018-20261125T150000Z-r2`；编译 43.163s、运行 19.085s，退出码均为 `0`。前后 GPU0 均为 `0% util / 75467 MiB`，既有 `sgl_diffusion` 服务 PID 9639–9646 完好。
- **历史排障留档**：首轮 `r1`（[`execution-r1-fail.log`](../../../probes/pro6000/logs-018/execution-r1-fail.log)）中 `softmax_ilp_k` 在循环末尾用 `s0` 的低位与 `z_zero` 相与，且对累计达 `~1637.0` 的 `s0+s1+s2+s3` 使用绝对误差阈值 `1e-4` 检查 1 链与 4 链 FP32 加法重排差异（绝对差 `0.05298`，相对误差仅 `3.236e-5`）；在 `r2` 中统一用总和 `s` 做防优化反馈并记录相对误差（`max_rel_diff = 3.236466e-05 <= 1e-4`），全部 20 项测试一次通过。

```sh
R=/ssd1/zhennanc/pro6000-validation-018-20261125T150000Z-r2
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_pdl_ilp_rmem.py"
```

- [成功执行日志](../../../probes/pro6000/logs-018/execution.log)、[首轮失败日志](../../../probes/pro6000/logs-018/execution-r1-fail.log)、[完整结果 JSON](../../../probes/pro6000/logs-018/results.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-018/sass.log)、[`cuobjdump -res-usage` 日志](../../../probes/pro6000/logs-018/res-usage.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-018/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-018/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-018/artifact.json)、[本地哈希](../../../probes/pro6000/logs-018/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-018/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-018/environment-after.log)。
