# 020：基于 SM120 知识库的端到端高性能算子验收（Fused BF16 RMSNorm 与 Tensor Core BF16 GEMM）

## 结论
基于已补齐的 [`hw_kb/cuda/sm120/`](../../../hw_kb/cuda/sm120/index.md) 硬件知识库，在 PRO6000 (`sm_120`) 上编写并实测验收了两个代表性高性能算子，使用 ForgeKernel 原 `load_cuda_entry`（`-arch=sm_120 -lineinfo`）、原 `timing.py`（`measure_paired` / `paired_performance`）、原 `parse_sass` / `opcode_histogram` 与原 `parse_probe_verdict(audit=True)` 全部一次通过（compile/run/audit 退出码均为 `0`，全部 4 个编译 kernel 均 `STACK=0, LOCAL=0, 0 LDL/STL`）：

1. **(A) Fused BF16 RMSNorm**（直接应用 256-bit 全局访存 `LDG/STG.*.256`、`cvt.rn.bf16x2.f32` `F2FP`、full-mask `warp_shuffle`、静态寄存器展开无 spill）：
   - **正确性**：8 组固定测试（含 LLM 常见尺寸 `(64,4096)`、`(4096,4096)`、`(4096,8192)`，非 16 对齐尾部 `(17,15)`、`(33,129)`、`(64,1027)`、`(128,4099)`，以及 2B 偏移非 32B 对齐指针回退）与 PyTorch FP32-stat 参考实现（[`tasks/rmsnorm/reference/run.py`](../../../tasks/rmsnorm/reference/run.py)）**全部 `max_abs = 0.0, max_rel = 0.0`**（位级一致）。
   - **原 `timing.py` 配对性能**：
     - **`(4096, 4096)`**（有效窗口 `hbr <= 0.46 < 0.5`，显式缓冲 64 MiB < 128 MB L2 热缓存）：device 中位数 **`12.36 μs`**，对比 PyTorch unfused 参考（`230.12 μs`）加速 **`18.62x`**，对比 `torch.nn.functional.rms_norm`（`16.56 μs`）加速 **`1.340x`**（有效热缓存带宽 ~5.43 TB/s）。
     - **`(4096, 8192)`**（有效窗口 `hbr <= 0.23 < 0.5`，显式缓冲 128 MiB）：device 中位数 **`23.70 μs`**，对比 PyTorch unfused（`858.54 μs`）加速 **`36.24x`**，对比 `torch.nn.functional.rms_norm`（`33.03 μs`）加速 **`1.393x`**（有效热缓存带宽 ~5.66 TB/s）。
     - **`(64, 4096)`**（decode 小批量）：device `3.93–4.10 μs`（e2e `8.50–8.54 μs` vs `F.rms_norm` `14.34 μs` / unfused `58.91 μs`），因两侧 `host_bound_ratio` 为 `0.60–0.99 >= 0.5`，按原口径不将 device 比值作为纯 kernel 收益。
2. **(B) Tensor Core BF16 GEMM (`C = A @ B^T`)**（严格遵守 SM120 边界：禁用 `tcgen05`/TMEM，采用 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` + 3-stage `cp.async.cg` + SW128 XOR swizzle + `ldmatrix.x4` 零 `MOV` 喂数 + `D>=4` 累加器交错 + `F2FP` epilogue）：
   - **正确性**：3 组精确小整数矩阵 `(128,128,64)`、`(256,256,128)`、`(512,512,256)` 误差全部 **`0.0`**；3 组随机大矩阵 `(2048,2048,2048)`、`(2048,2048,4096)`、`(4096,4096,2048)` 相对 L2 误差 `1.02e-4 ~ 1.48e-4`，与 PyTorch cuBLAS (`torch.matmul`) 最大绝对差 `0.0 ~ 0.0039`（1 ULP）。
   - **原 `timing.py` 配对性能（对比 PyTorch `torch.mm` / cuBLAS，全部有效窗口 `hbr <= 0.11 < 0.5`）**：
     - **`2048×2048×2048`**：device **`81.98 μs`（`209.6 TFLOPS`）** vs cuBLAS `59.64 μs`（`288.1 TFLOPS`），达 cuBLAS 的 **`72.7%`**（`0.727x`）。
     - **`2048×2048×4096`**：device **`153.49 μs`（`223.8 TFLOPS`）** vs cuBLAS `104.78 μs`（`327.9 TFLOPS`），达 cuBLAS 的 **`68.3%`**（`0.683x`）。
     - **`4096×4096×2048`**：device **`235.63 μs`（`291.6 TFLOPS`）** vs cuBLAS `180.65 μs`（`380.4 TFLOPS`），达 cuBLAS 的 **`76.7%`**（`0.767x`）。
   - **差距与瓶颈分析（如实记录）**：当前单文件手写首版 GEMM 仅使用 128×128×64 固定 tile、单阶段双 `__syncthreads()`（每次 K-tile 两次全块同步）及逐 `uint32_t` 直接写出 epilogue，未做 split-K（`2048×2048` 仅 256 个 CTA，在 188 SM 的 PRO6000 上存在明显 wave quantization：第二波仅占 68/188 SM，因此 `4096×4096` 1024 CTA 时立刻提升至 `291.6 TFLOPS / 76.7% cuBLAS`）、未做 TMA 2D 异步加载或 warp-specialized 流水线。这直观指明了后续在 SM120 上逼近/超越 cuBLAS 的具体优化杠杆（Split-K / Persistent CTA / TMA 2D + `mbarrier` + 向量化 `stmatrix` epilogue）。

## 静态 SASS 与资源占用审计（原 `parse_sass` / `cuobjdump -res-usage`）
源码见 [`op_e2e_acceptance.cu`](../../../probes/pro6000/op_e2e_acceptance.cu)，驱动见 [`run_op_e2e_acceptance.py`](../../../probes/pro6000/run_op_e2e_acceptance.py)，审计见 [`sass-counts.json`](../../../probes/pro6000/logs-020/sass-counts.json) 与 [`res-usage.log`](../../../probes/pro6000/logs-020/res-usage.log)：

| Kernel | `REG` | `STACK` / `LOCAL` | `LDL` / `STL` | 静态总指令数 | 关键 KB 机制指令计数 (`all_histogram`) |
|---|---|---|---|---|---|
| `rmsnorm_bf16_fast_k<1>` (`N=4096`) | 40 | 0 / 0 | 0 / 0 | 216 | `LDG_256`=2, `STG_256`=1, `F2FP`=8, `SHFL`=15 |
| `rmsnorm_bf16_fast_k<2>` (`N=8192`) | 62 | 0 / 0 | 0 / 0 | 304 | `LDG_256`=4, `STG_256`=2, `F2FP`=16, `SHFL`=15 |
| `rmsnorm_bf16_generic_k` (任意 `N` / 尾部) | 56 | 0 / 0 | 0 / 0 | 584 | `LDG_256`=5, `STG_256`=1, `F2FP`=13, `SHFL`=15 |
| `gemm_bf16_sm120_k` (`128×128×64`, 3-stage) | 156 | 0 / 0 | 0 / 0 | 848 | `HMMA.16816.F32.BF16`=64, `LDSM`=24, `LDGSTS`=24, `F2FP`=32 |

## 原 `timing.py` 配对性能完整汇总表
使用未修改的原 `timing.py`（4 秒 burn-in + ABBA 镜像顺序，同预分配输入输出张量，RMSNorm 每组 2 次独立 paired 重复、GEMM 每组 3 次独立 paired 重复）：

| 算子 & 尺寸 | 参考基线 | 候选 e2e (μs) | 基线 e2e (μs) | 候选 device 中位数 [min, max] (μs) | 基线 device 中位数 [min, max] (μs) | `vs_ref_device` 中位数 | 有效吞吐 | `host_bound_ratio` (ker / ref) |
|---|---|---|---|---|---|---|---|---|
| **RMSNorm** `64×4096` | `pytorch_unfused` | 8.496 | 58.912 | 4.100 [4.097, 4.102] | 50.891 [50.839, 50.942] | 12.413x (host-bound) | 257.8 GB/s | 0.626 / 0.997 (无效) |
| **RMSNorm** `64×4096` | `torch.F.rms_norm` | 8.544 | 14.336 | 3.932 [3.767, 4.096] | 7.789 [7.784, 7.795] | 1.984x (host-bound) | 269.2 GB/s | 0.647 / 0.989 (无效) |
| **RMSNorm** `4096×4096` | `pytorch_unfused` | 16.336 | 225.520 | **12.362** [12.359, 12.365] | 230.124 [230.083, 230.166] | **18.615x** | 5429.1 GB/s | 0.213 / 0.218 (有效) |
| **RMSNorm** `4096×4096` | `torch.F.rms_norm` | 16.000 | 24.264 | **12.356** [12.355, 12.357] | 16.557 [16.555, 16.559] | **1.340x** | 5432.0 GB/s | 0.200 / 0.462 (有效) |
| **RMSNorm** `4096×8192` | `pytorch_unfused` | 25.728 | 855.464 | **23.693** [23.690, 23.697] | 858.539 [858.525, 858.553] | **36.236x** | 5665.5 GB/s | 0.105 / 0.059 (有效) |
| **RMSNorm** `4096×8192` | `torch.F.rms_norm` | 25.712 | 40.632 | **23.708** [23.692, 23.724] | 33.032 [33.032, 33.033] | **1.393x** | 5662.0 GB/s | 0.106 / 0.235 (有效) |
| **GEMM** `2048×2048×2048` | `torch.mm` (cuBLAS) | 84.208 | 68.256 | **81.979** [81.975, 81.992] | 59.638 [59.634, 59.642] | **0.727x** | **209.6** vs 288.1 TFLOPS | 0.030 / 0.113 (有效) |
| **GEMM** `2048×2048×4096` | `torch.mm` (cuBLAS) | 155.728 | 113.552 | **153.492** [153.445, 153.519] | 104.780 [104.762, 104.784] | **0.683x** | **223.8** vs 327.9 TFLOPS | 0.016 / 0.079 (有效) |
| **GEMM** `4096×4096×2048` | `torch.mm` (cuBLAS) | 240.384 | 193.184 | **235.632** [235.615, 235.653] | 180.645 [180.623, 180.650] | **0.767x** | **291.6** vs 380.4 TFLOPS | 0.010 / 0.037 (有效) |

## 环境、复现与证据
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-020-20261125T155500Z`；编译 43.262s、运行 90.568s，退出码均为 `0`；单次显式张量分配最高约 128 MiB（RMSNorm `4096×8192` 的 `x`/`y` + PyTorch 参考输出，或 GEMM `4096×4096×2048` 的 `A`/`B`/`C_ker`/`C_ref` 共 96 MiB）。
- 前后 GPU0 均为 `0% util / 75467 MiB`（SM `2302 -> 2295 MHz`，mem `12481 MHz`），既有 `sgl_diffusion::scheduler_U0..U7`（PID 9639–9646）完好无损。
- 边界声明：RMSNorm 5.4–5.6 TB/s 有效带宽来自 L2 热缓存工作负载（非流式 DRAM 带宽）；GEMM 首版为固定 tile 验收实现，用于验证 SM120 KB 机制闭环与定位瓶颈，未跑 sanitizer，也不作为算子算法写入硬件知识库。

```sh
R=/ssd1/zhennanc/pro6000-validation-020-20261125T155500Z
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_op_e2e_acceptance.py"
```

- [执行日志](../../../probes/pro6000/logs-020/execution.log)、[完整配对计时与误差 JSON](../../../probes/pro6000/logs-020/results.json)、[审计摘要](../../../probes/pro6000/logs-020/audit.log)。
- [SASS 反汇编](../../../probes/pro6000/logs-020/sass.log)、[`cuobjdump -res-usage` 日志](../../../probes/pro6000/logs-020/res-usage.log)、[原工具 SASS 统计 JSON](../../../probes/pro6000/logs-020/sass-counts.json)、[原 parser 审计](../../../probes/pro6000/logs-020/parser-audit.log)。
- [产物 manifest](../../../probes/pro6000/logs-020/artifact.json)、[本地哈希](../../../probes/pro6000/logs-020/local-hashes.json)、[前置环境](../../../probes/pro6000/logs-020/environment-before.log)、[后置环境与远端哈希](../../../probes/pro6000/logs-020/environment-after.log)。
