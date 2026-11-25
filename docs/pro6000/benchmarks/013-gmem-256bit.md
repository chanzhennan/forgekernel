# 013：256-bit 全局访存（`LDG/STG.*.256`）vs `2×128-bit` 的 SASS、对齐与配对计时

## 结论
对标原 [`hw_kb/cuda/sm100/gmem_256bit_ldg_stg.md`](../../../hw_kb/cuda/sm100/gmem_256bit_ldg_stg.md)，在 PRO6000 (`sm_120`) 上实测通过：
1. **指令可用性与 SASS 下降（Lowering）完全原生支持**：在 `-arch=sm_120` 下，PTX `ld.global.nc.v8.b32` / `st.global.v8.b32`、带 cache hint 的 `.L1::no_allocate` / `.L1::evict_first`、C++ `alignas(32)` 结构体以及 CUDA 13 `ulonglong4_32a` **全部原生生成单条 256-bit 指令（`LDG.E.*.256` / `STG.E.*.256`）**，未被拆为 2 条 `.128`；全函数静态指令数（含尾部/NOP，并非仅主路径）从 `2×128-bit` 对照版的 48 条降至 40 条，且全部 6 个 kernel 均 `0 LDL/STL` spill。
2. **正确性与 32B 对齐边界**：114 组 32B 对齐固定样本（19 种尺寸 × 6 种模式）+ 28 组非 32B 对齐偏移测试（共 206,371 个元素）全部 PASS，`max_diff=0.0`，前后 32B guard 完好；直接 256-bit 模式对非 32B 对齐指针显式报错拒绝，受保护模式（`copy_guarded_256_k`）在 16B 对齐时回退 `.128`、其余偏移回退标量。
3. **同线程归属（32B/thread）下的原口径配对性能（`measure_paired`）**：
   - **16 MiB/tensor（48 MiB 总显存 < 128 MB L2 热缓存）**：`2×128-bit` 对照 device 中位数 `10.278 ~ 10.289 μs` → 256-bit `8.209 ~ 8.210 μs`，同窗口加速比 **`1.252x ~ 1.253x`**（两侧 `host_bound_ratio` `0.20 ~ 0.27 < 0.5`）。
   - **56 MiB/tensor（单次读+写 112 MiB，三缓冲共 168 MiB <= 192 MiB 预算）**：`2×128-bit` 对照 device 中位数 `28.733 ~ 28.744 μs` → 256-bit `18.482 ~ 18.506 μs`，同窗口加速比 **`1.553x ~ 1.555x`**（两侧 `host_bound_ratio` `0.076 ~ 0.119 < 0.5`）。

## 五种写法的静态 SASS 审计（原 `parse_sass` / `opcode_histogram`）
源码见 [`gmem_256bit.cu`](../../../probes/pro6000/gmem_256bit.cu)，审计脚本见 [`audit_gmem_256bit.py`](../../../probes/pro6000/audit_gmem_256bit.py)，完整统计见 [`sass-counts.json`](../../../probes/pro6000/logs-013/sass-counts.json)。每个线程负责连续 32 B（8 个 `float`），尾部 `n % 8` 由标量分支处理：

| 模式 / 写法 | 主路径 Read SASS | 主路径 Write SASS | 静态总指令数 (含标量尾部与 NOP) | Spill (`LDL`/`STL`) |
|---|---|---|---|---|
| Mode 0: 两次 `uint4` (`copy_2x128_k`, 128-bit 对照) | `LDG.E.128` ×2 | `STG.E.128` ×2 | 48 (`LDG.E.128`×2, `STG.E.128`×2, 尾部 `LDG.E`/`STG.E`×1) | 0 |
| Mode 1: PTX `ld.global.nc.v8.b32` / `st.global.v8.b32` | `LDG.E.ENL2.256.CONSTANT` ×1 | `STG.E.ENL2.256` ×1 | 40 (`LDG.E.ENL2.256.CONSTANT`×1, `STG.E.ENL2.256`×1, 尾部×1) | 0 |
| Mode 2: PTX `.nc.L1::no_allocate` / `.L1::evict_first` | `LDG.E.NA.ENL2.256.CONSTANT` ×1 | `STG.E.EF.ENL2.256` ×1 | 40 (`LDG.E.NA.ENL2.256.CONSTANT`×1, `STG.E.EF.ENL2.256`×1, 尾部×1) | 0 |
| Mode 3: C++ `struct alignas(32) V32 { uint4 a, b; }` | `LDG.E.ENL2.256` ×1 | `STG.E.ENL2.256` ×1 | 40 (`LDG.E.ENL2.256`×1, `STG.E.ENL2.256`×1, 尾部×1) | 0 |
| Mode 4: CUDA 13 `ulonglong4_32a` | `LDG.E.ENL2.256` ×1 | `STG.E.ENL2.256` ×1 | 40 (`LDG.E.ENL2.256`×1, `STG.E.ENL2.256`×1, 尾部×1) | 0 |
| Mode 5: 运行时对齐分支 (`copy_guarded_256_k`) | 32B: `.256.CONSTANT` / 16B: `.128` / 其余: `LDG.E` | 32B: `.256` / 16B: `.128` / 其余: `STG.E` | 88 (含 32B / 16B / 标量三分支) | 0 |

## 正确性与对齐测试
- 固定 seed `20261125`；19 种尺寸 `[1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 257, 2047, 2048, 2049, 8191, 8192, 8193]`，覆盖不足 8 元素、8 的整数倍、多 warp 与跨 CTA 尾部。
- 32B 对齐验证：在 `cudaMalloc` 基址偏移 8 个 `float`（32 B）处切片，前后各留 8 个 `float` sentinel（`-16384.0`），6 种模式 × 19 尺寸 = 114 组测试全部 `max_diff=0.0`，sentinel 未被覆写。
- 非 32B 对齐验证：在偏移 `1..7` 个 `float`（4..28 B）× 4 种尺寸（`8, 33, 257, 2049`）= 28 组测试中，确认直接 256-bit 模式（Mode 1）在 host 检查处确定性抛出 `32B alignment required`，而受保护模式（Mode 5）在全部 28 组偏移下均 `max_diff=0.0` 且 guard 完好。
- 原 `parse_probe_verdict(..., audit=True)` 审计通过：`passed=True, max_diff=0.0`。

## 原 `timing.py` 配对性能对照（`measure_paired` / `paired_performance`）
使用未修改的原 `timing.py`（4 秒 burn-in + ABBA 镜像顺序，每尺寸 × 每候选重复 3 次独立 paired 测量）。对照基线（`ref`）与候选（`kernel`）具有**完全相同的线程元素归属（每线程连续 32 B，相同的 grid/block 尺寸）**，主要差异是每线程发出 2 条 128-bit 指令还是 1 条 256-bit 指令；但还包含`.nc`/NA/EF缓存语义和地址/控制指令变化，不能当作仅改变宽度的单一因果实验：

| 规模 (`n` floats) | 候选 vs 基线 (`2x128_uint4`) | 基线 e2e (μs) | 候选 e2e (μs) | 基线 device 中位数 [min, max] (μs) | 候选 device 中位数 [min, max] (μs) | `vs_ref_device` 中位数 [min, max] | `host_bound_ratio` (ref / cand) |
|---|---|---|---|---|---|---|---|
| `4,194,304` (16 MiB/tensor, 总 48 MiB) | `ptx256_nc` | 12.640 [12.352, 14.320] | 8.736 [8.672, 8.864] | 10.278 [10.270, 10.884] | 8.209 [8.204, 8.215] | **1.2521x** [1.2518, 1.3249] | 0.203–0.215 / 0.270–0.271 (有效) |
| `4,194,304` (16 MiB/tensor, 总 48 MiB) | `ptx256_na_ef` | 12.080 [12.064, 12.080] | 8.704 [8.592, 9.216] | 10.289 [10.278, 10.294] | 8.210 [8.208, 8.211] | **1.2530x** [1.2519, 1.2542] | 0.212–0.224 / 0.267–0.267 (有效) |
| `14,680,064` (56 MiB/tensor, 总 168 MiB) | `ptx256_nc` | 32.480 [32.208, 32.480] | 22.048 [21.984, 22.144] | 28.744 [28.743, 28.744] | 18.506 [18.505, 18.507] | **1.5532x** [1.5531, 1.5533] | 0.076–0.080 / 0.117–0.119 (有效) |
| `14,680,064` (56 MiB/tensor, 总 168 MiB) | `ptx256_na_ef` | 32.512 [32.496, 32.576] | 22.096 [22.048, 22.112] | 28.733 [28.730, 28.761] | 18.482 [18.480, 18.484] | **1.5545x** [1.5545, 1.5563] | 0.076–0.077 / 0.118–0.118 (有效) |

## 环境、复现与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-013-20261125T112800Z`；编译限时 180s（实测 42.713s），运行限时 90s（实测 50.521s），compile/run/remote/kubectl 退出码均为 0。单次最大显式分配为 `3 × 56 MiB = 168 MiB <= 192 MiB`，并在大尺寸测量后显式释放。
- 前后 GPU0 均为 `0% util / 75467 MiB`，既有 `sgl_diffusion::scheduler_U0..U7`（PID 9639–9646）完好无损。

```sh
R=/ssd1/zhennanc/pro6000-validation-013-20261125T112800Z
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_gmem_256bit.py"
```

- [执行日志](../../../probes/pro6000/logs-013/execution.log)、[完整配对计时与正确性 JSON](../../../probes/pro6000/logs-013/results.json)。
- [SASS 反汇编](../../../probes/pro6000/logs-013/sass.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-013/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-013/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-013/artifact.json)、[本地哈希](../../../probes/pro6000/logs-013/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-013/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-013/environment-after.log)。
- 边界声明：本项证明在相同每线程 32B 连续归属与 32B 对齐前提下，SM120 原生 `.256` 访存指令的生成与同窗口配对收益；若算子需重排线程归属才能凑齐 32B，仍需在具体算子中同任务实测。本轮新增源码未跑 sanitizer；已审核收录[SM120条目](../../../hw_kb/cuda/sm120/gmem_256bit_ldg_stg.md)，独立CPU-only原loader/lint复验exit0。56MiB单call读写112MiB仍可能命中缓存，总分配168MiB不证明DRAM-only；无flush/轮换缓存实验。详见[接入记录](../kb-integration.md)。
