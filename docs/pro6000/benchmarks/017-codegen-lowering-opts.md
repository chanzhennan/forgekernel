# 017：SM120 编译器 Lowering 与代码生成三项实测（Dynamic Shared 寻址、LDG Prologue 钳位消除清零、无分支条件选择掩码）

## 结论
对标原 [`hw_kb/cuda/sm100/smem_shared_window_lds_addressing.md`](../../../hw_kb/cuda/sm100/smem_shared_window_lds_addressing.md)、[`ldg_prologue_mov_cctl.md`](../../../hw_kb/cuda/sm100/ldg_prologue_mov_cctl.md) 与 [`branch_free_select_mask.md`](../../../hw_kb/cuda/sm100/branch_free_select_mask.md)，在 PRO6000 (`sm_120`) 上实测通过（compile/run/audit 退出码均为 `0`，全部 16 个编译函数 `0 LDL/STL` spill）：

1. **Dynamic Shared Memory 寻址：禁止 `uintptr_t` 64-bit 整型对齐往返（`smem_shared_window_lds_addressing`）**：
   - 在 `-arch=sm_120` 下，将 `extern __shared__` 基址强转为 `uintptr_t` 做向上取整再转回指针（Anti-pattern `kMode=0`）会彻底打断编译器的 `__shared__` 状态空间追踪，导致所有派生数组读写退化为通用寻址 **`LD.E` / `LD.E.128`（9 条）與 `ST.E`（2 条）**（仅静态 `__shared__` 数组保留 1 条 `LDS`/`STS`），全函数静态指令 128 条；
   - 改为 **Spelling A**（用 32-bit `smem_u32(dyn) & (ALIGN-1)` 算偏移并加在原指针上）、**Spelling B**（`extern __shared__ __align__(1024)`，实测即使前面存在 148 B 静态 shared 数组，`rem1024` 仍为 `0`）或 **Spelling C**（内联 PTX `ld.shared`/`st.shared`）后，通用寻址 `LD.E`/`ST.E` 全部降为 **`0` 条**，100% 恢复为原生 **`LDS`（10 条，含 1 条 `LDS.128`）与 `STS`（3 条）**，静态指令降至 104 条；
   - 单线程指针追逐（4,096 hops，10 launches 中位数）：通用寻址 `LD.E` 为 **`38.01` cycles/hop**，原生 `LDS` 为 **`33.61` cycles/hop**（每跳快 **`4.41` cycles / `1.13x`**，且避免了与全局访存争用 `long_scoreboard`）。
2. **寄存器喂数 MMA 前导段（Segment P）：Predicated Zero-Fill `LDG` vs 索引钳位（`ldg_prologue_mov_cctl`）**：
   - 8 条 `ld.global.nc.v8.b32` 直接喂 16 条 `mma.sync.m16n8k16`（`__launch_bounds__(256, 1)`，在 `M = 64, 96, 128` 下有效输出行与 zero-fill 完全一致，`max_diff=0.0`）：
   - **SASS 结构事实**：Predicated zero-fill（`kClamp=0`）在首条 `HMMA` 之前（Segment P）留下 **52 个零写入寄存器操作**，首条 `HMMA` 位于第 **59** 条指令，全函数静态指令 **192** 条；改为算术索引钳位 `rc = row - (row >= M) * (row - (M - 1))`（`kClamp=1`）后，Segment P 零写入降至 **`0`**，首条 `HMMA` 提前至第 **42** 条指令，全函数静态指令降至 **160** 条；
   - **SM120 重要负结果 / 反触发器（Anti-trigger）**：当 `M = 64` 或 `96`（存在大量越界 warp/lane）时，predicated `@p ld.global.nc.v8.b32` 对越界线程**不发起硬件内存事务**（耗时 **`961.0 / 1359.3` cycles**），而索引钳位会让所有越界线程真实发起指向行 `M-1` 的 256-bit 全局加载，导致在 `M = 64` 下耗时反升至 **`1434.5` cycles**（慢 `1.49x`；在全部行有效的 `M = 128` 下两者相当：`1449.5 vs 1473.8` cycles）。因此，只有在越界线程比例极小或 `Segment P` 确定被寄存器零写指令发射槽卡住时才考虑钳位，切勿在大量越界 warp 存在时盲目用钳位替代谓词加载。
3. **条件选择掩码：C++ 三元 / PTX `selp.f32` / 位掩码 vs 浮点乘加转换（`branch_free_select_mask`）**：
   - 4 种写法在 2 种下游（FMA 绑定与 ALU `FMNMX` 绑定）× 128/256 线程下数值完全一致（`max_diff=0.0`），全部 `BSSY=0`（无分支）；
   - **SM120 关键编译器发现**：在 `-arch=sm_120` 下，内联 PTX `setp.ne.u32 + selp.f32`（`kForm=1`）使 `ptxas` 将下游常量乘加链折叠优化，在 128 / 256 线程下仅需 **`66.59 / 110.56` cycles/iter**（最快）；C++ 三元运算符 `b ? x : park`（`kForm=0`）与位掩码 `LOP3`（`kForm=2`）生成完全相同的 SASS（`FSEL`×16，静态 312 条指令），耗时均为 **`83.43 / 146.33` cycles/iter**（FMA 下游）与 **`82.43 / 144.34` cycles/iter**（ALU 下游）；
   - 反模式浮点转换 `(float)b * x + (1 - (float)b) * park`（`kForm=3`）额外引入 20 条 FMA 管道指令（FMA 管道指令从 64 增至 84 条，或从 32 增至 52 条），在全部 4 种组合下均为最慢（FMA 下游 **`91.38 / 155.30` cycles/iter**，ALU 下游 **`88.38 / 151.31` cycles/iter**）。

## 三项实验的 SASS 与周期汇总表
源码见 [`codegen_lowering_opts.cu`](../../../probes/pro6000/codegen_lowering_opts.cu)，驱动见 [`run_codegen_lowering_opts.py`](../../../probes/pro6000/run_codegen_lowering_opts.py)，审计见 [`sass-counts.json`](../../../probes/pro6000/logs-017/sass-counts.json)：

### (1) Dynamic Shared Memory 寻址（256 线程，含 148 B 静态 shared 数组）

| 变体 | 动态基址 `rem1024` | 通用 `LD.E*` / `ST.E*` 数量 | Shared `LDS*` (含 `LDS.128`) / `STS*` 数量 | 静态总指令数 | 单线程指针追逐 (4096 hops) cycles/hop |
|---|---|---|---|---|---|
| `kMode=0`: Anti-pattern `uintptr_t` 向上取整 | 160 | **`9 / 2`** (退化为通用寻址) | `1 (0) / 1` (仅静态数组) | 128 | **38.01** [38.01, 38.02] |
| `kMode=1`: Spelling A (`dyn + align_pad_from_smem_u32`) | 160 | **`0 / 0`** | **`10 (1) / 3`** | 104 | **33.61** [33.61, 33.61] |
| `kMode=2`: Spelling B (`extern __shared__ __align__(1024)`) | **0** | **`0 / 0`** | **`10 (1) / 3`** | 104 | — |
| `kMode=3`: Spelling C (内联 PTX `ld.shared` / `st.shared`) | 160 | **`0 / 0`** | **`10 (1) / 3`** | 112 | — |

### (2) `LDG` Prologue 零填充 vs 索引钳位（8×256-bit `LDG` $\to$ 16×`HMMA.16816.F32`）

| 变体 | 首条 `HMMA` 位置 | Segment P 零写入计数 | 静态总指令数 | `M=64` 中位周期 | `M=96` 中位周期 | `M=128` (全有效) 中位周期 |
|---|---|---|---|---|---|---|
| `kClamp=0`: Predicated Zero-Fill (`mov 0` + `@p ld.v8`) | #59 | **52** | 192 | **961.0** | **1359.25** | **1449.5** |
| `kClamp=1`: Arithmetic Clamped (`rc = min(row, M-1)`) | **#42** | **0** | **160** | 1434.5 | 1466.25 | 1473.75 |

### (3) 条件选择掩码（`iters=512`，15 launches 中位数，16 列/iter）

| 形式 | 静态指令数 (FMA/ALU) | `FSEL` / `I2F` / FMA-pipe 指令数 (FMA 下游) | FMA 下游 128T / 256T cycles/iter | ALU (`FMNMX`) 下游 128T / 256T cycles/iter |
|---|---|---|---|---|
| `kForm=0`: C++ 三元 `b ? x : park` | 312 / 312 | `16 / 16 / 64` | **83.43 / 146.33** | **82.43 / 144.34** |
| `kForm=1`: PTX `setp.ne.u32 + selp.f32` | 432 / 432 | `47 / 16 / 128` | **66.59 / 110.56** | **66.58 / 110.49** |
| `kForm=2`: 位掩码 `(xb & mask) \| (pb & ~mask)` | 312 / 312 | `16 / 16 / 64` (编译器等价化为 `FSEL`) | **83.43 / 146.33** | **82.43 / 144.34** |
| `kForm=3`: 反模式 `(float)b * x + (1-f) * park` | 320 / 320 | `0 / 16 / 84` (+20 条 FMA 管道指令) | 91.38 / 155.30 (最慢) | 88.38 / 151.31 (最慢) |

## 收录与审核范围

已限定收录[shared寻址](../../../hw_kb/cuda/sm120/smem_shared_window_lds_addressing.md)、[LDG prologue](../../../hw_kb/cuda/sm120/ldg_prologue_mov_cctl.md)、[选择掩码](../../../hw_kb/cuda/sm120/branch_free_select_mask.md)。原loader/lint独立CPU-only复验通过；首次表头`iter 128T`被原lint判作历史iteration叙事，改成完整单位表头后通过，失败日志保留，原lint未改。

静态计数不是动态管道利用率：无NCU long_scoreboard证据；BSSY0不等于没有loop branch。选择输出核对为每线程16列最终sum与三元版本相等，非任意中间值/特殊FP语义证明。52零写入为寄存器目标计数，不一定52条指令。SMEM Spelling C静态总数112而非104。详见[接入记录](../kb-integration.md)。

## 环境、复现、历史排障与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-017-20261125T122500Z-r2`；编译 11.727s、运行 1.816s，退出码均为 `0`。前后 GPU0 均为 `0% util / 75467 MiB`，既有 `sgl_diffusion` 服务 PID 9639–9646 完好。
- **历史排障留档**：首轮 `r1`（[`execution-r1-fail.log`](../../../probes/pro6000/logs-017/execution-r1-fail.log)）中 `ldg_prologue_mma_k` 将同一个含越界行的 `w[b]` 同时作为 `mma.sync` 的 B 操作数传入，导致越界行读取的非零钳位数据污染了有效行的内积结果（`diff=160.0`），直观验证了 Gotcha 1：“只有当越界加载仅影响最终被存储守卫丢弃的输出行、且不参与有效行的 K 维规约或 B 操作数时，索引钳位才数值等价”；修复为 B 操作数取自有效权重后在 `r2` 完全精确匹配（`max_diff=0.0`）。

```sh
R=/ssd1/zhennanc/pro6000-validation-017-20261125T122500Z-r2
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_codegen_lowering_opts.py"
```

- [成功执行日志](../../../probes/pro6000/logs-017/execution.log)、[首轮失败日志](../../../probes/pro6000/logs-017/execution-r1-fail.log)、[完整结果 JSON](../../../probes/pro6000/logs-017/results.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-017/sass.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-017/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-017/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-017/artifact.json)、[本地哈希](../../../probes/pro6000/logs-017/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-017/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-017/environment-after.log)。
