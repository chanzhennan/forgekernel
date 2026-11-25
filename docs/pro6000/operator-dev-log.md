# PRO 6000 (SM120) 算子开发日志

目标：基于已实测认证的 33 文件 [`hw_kb/cuda/sm120/`](../../hw_kb/cuda/sm120/index.md) 硬件知识库，为 `/ssd3/zhennanc/baidu/hac-aiacc/aiak_sglang` 开发并验证 PRO 6000 高性能算子与融合算子；严格保持框架接口，在授权 Pod `yanghanshuo-dev`（`/ssd1/zhennanc`）上用 ForgeKernel 原 `timing.py`（`measure_paired`）实测验收。

> 进度摘要见 [`next.md`](../../next.md)；问题与排障记录见 [`repair.md`](../../repair.md)。

## 开发队列（先易后难：JIT 算子 → TileLang/Triton 融合 → DeepGEMM/FlashInfer）

1. **Op-01A：FP8 `gather_index_k_scale_prefix_into`（SM120 256-bit CUDA JIT 替代原 Triton kernel）**
   - 框架入口：`python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py:31`
   - 接口：`gather_index_k_scale_prefix_into(buf[num_pages, page_size*(128+4)] u8, page_indices[num_pages_req] i32/i64, seq_len: int, k_out[>=seq_len, 128] u8, scale_out[>=seq_len] f32)`
   - 源码与证据：[`fp8_gather_index_k.cu`](../../probes/pro6000/ops/fp8_gather_index_k.cu)、[`run_fp8_gather_index_k.py`](../../probes/pro6000/ops/run_fp8_gather_index_k.py)、[`audit_fp8_gather_index_k.py`](../../probes/pro6000/ops/audit_fp8_gather_index_k.py)、[`logs-op01a/`](../../probes/pro6000/ops/logs-op01a/audit.log)。
   - 架构设计（应用 `gmem_256bit_ldg_stg.md`）：1 CTA (256 threads) 负责 1 个 page（64 tokens）；每 token 128B FP8 K 由 4 个连续线程各发 1 条 256-bit 访存（`LDG.E.NA.ENL2.256.CONSTANT` + `STG.E.EF.ENL2.256`，或对照普通 `.nc` 版 `LDG.E.ENL2.256.CONSTANT` + `STG.E.ENL2.256`）；满页 64 个 FP32 scale（256B）由 threads `0..7` 发 8 条 256-bit 向量一次搬完，非 64 整除尾页标量安全搬运。全 4 个实例化 kernel 均 `REG=26, STACK=0, SHARED=0, LOCAL=0, 0 LDL/STL`，静态仅 72 条指令。
   - 正确性（Pod `yanghanshuo-dev` / `dev`，GPU0 `GPU-2c5d213e-219e-a207-4cba-39179b84b601`）：36 组测试（`seq_len ∈ {0, 1, 63, 64, 65, 255, 2048, 8192, 65536}` × `int32`/`int64` 乱序 `page_indices` × NA/EF 与 NC 两变体，累计 304,896 tokens，含 `k_out`/`scale_out` 尾保护区检查）与原 Triton kernel **位级 100% 一致（`max_diff=0.0`）**，原 `parse_probe_verdict(audit=True)` PASS。
   - 原 `timing.py`（`measure_paired`, `burn_in_s=1.0`, 各 3 次独立配对）性能实测（vs 原框架 Triton `_gather_index_k_scale_prefix_into_kernel`）：

| `seq_len` | 有效搬运字节 | 变体 | 原 Triton e2e / device (μs) | SM120 CUDA e2e / device (μs) | `vs_ref_device` 中位数 [min, max] | 有效带宽 (GB/s) | `host_bound_ratio` (ref / cand) | 窗口判定 |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 0.54 MB | `cuda_256_na_ef` | 25.26 / 17.266 | 9.06 / 2.672 | 6.454x [6.452, 6.464] | 31.3 → 202.4 | 0.99 / 0.97 | 两侧 host-bound |
| 8,192 | 2.16 MB | `cuda_256_na_ef` | 25.30 / 17.273 | 9.15 / 3.090 | 5.568x [5.553, 5.590] | 125.2 → 699.9 | 0.99 / 0.83 | 两侧 host-bound |
| 32,768 | 8.65 MB | `cuda_256_na_ef` | 36.94 / 20.776 | 9.12 / 4.123 | 5.039x [5.038, 5.046] | 416.4 → 2098.2 | 0.83 / 0.63 | 两侧 host-bound |
| **65,536** | **17.30 MB** | **`cuda_256_na_ef`** | **54.05 / 37.238** | **9.41 / 6.186** | **6.020x** [6.019, 6.024] | **464.6 → 2797.1** | **0.46 / 0.41 (<0.5)** | **有效** |
| **65,536** | **17.30 MB** | **`cuda_256_nc`** | **54.06 / 37.246** | **9.52 / 6.190** | **6.017x** [6.015, 6.019] | **464.5 → 2795.2** | **0.46 / 0.41 (<0.5)** | **有效** |
| **131,072** | **34.60 MB** | **`cuda_256_na_ef`** | **88.83 / 72.050** | **10.64 / 8.253** | **8.731x** [8.718, 8.731] | **480.3 → 4192.7** | **0.24 / 0.31 (<0.5)** | **有效** |
| **131,072** | **34.60 MB** | **`cuda_256_nc`** | **88.82 / 72.061** | **10.66 / 8.254** | **8.730x** [8.718, 8.732] | **480.2 → 4192.2** | **0.24 / 0.31 (<0.5)** | **有效** |

   - 观察结论：在有效窗口下（`seq_len = 65536 / 131072`，总分配 ~56 MB < 128 MB L2 属热缓存工作集），SM120 256-bit CUDA 算子比原 Triton（每 token 1 CTA、大量启动与非合并 1-token 访问）快 **`6.02x / 8.73x`**（e2e 亦从 `54.1 / 88.8 μs` 降至 `9.4 / 10.6 μs`）；在 L2 热缓存工作集内 `NA/EF` cache hint 与普通 `.nc` 持平（差值 < 0.01 μs）。
   - 状态：**已完成并通过验收**（远端独立目录 `/ssd1/zhennanc/pro6000-op01a-fp8-gather-20261125`，compile 41.9s / run 34.7s，exit 0）。

2. **Op-01B：SM120 `topk_ragged_kernel` + 升序/槽位映射后处理融合**
   - 框架入口：`python/sglang/kernels/ops/attention/dsv4/topk.py:238` (`topk_transform_ragged_v2`) + `srt/layers/attention/deepseek_v4_backend.py:3327–3336`
   - 状态：待启动。

3. **Op-02：`mhc_post_tilelang` + `_hc_mix_reduce_sinkhorn` + `sm120_tf32_hc_prenorm_gemm` 融合**
   - 框架入口：`kernels/ops/layernorm/mhc.py:1198/:2310/:1054`、`srt/layers/fused_hc_boundary.py:28`
   - 状态：待启动。

4. **Op-03：MoE PrefixSum + `expandInputRows` + `computeStridesTma` 5-kernel 融合**
   - 框架入口：`srt/layers/moe/moe_runner/flashinfer_cutlass.py:115/:316/:348`
   - 状态：待启动。
