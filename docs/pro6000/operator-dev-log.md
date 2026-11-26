# PRO 6000 (SM120) 算子开发日志

目标：基于已实测认证的 33 文件 [`hw_kb/cuda/sm120/`](../../hw_kb/cuda/sm120/index.md) 硬件知识库，为 `/ssd3/zhennanc/baidu/hac-aiacc/aiak_sglang` 开发并验证 PRO 6000 高性能算子与融合算子；严格保持框架接口，在授权 Pod `yanghanshuo-dev`（`/ssd1/zhennanc`）上用 ForgeKernel 原 `timing.py`（`measure_paired`）实测验收。

> 进度摘要见 [`next.md`](../../next.md)；问题与排障记录见 [`repair.md`](../../repair.md)。

## 开发队列（先易后难：JIT 算子 → TileLang/Triton 融合 → DeepGEMM/FlashInfer）

1. **Op-01A：FP8 `gather_index_k_scale_prefix_into`（SM120 256-bit CUDA JIT 替代原 Triton kernel）**
   - 框架入口：`python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py:31`
   - 接口：`gather_index_k_scale_prefix_into(buf[num_pages, page_size*(128+4)] u8, page_indices[num_pages_req] i32/i64, seq_len: int, k_out[>=seq_len, 128] u8, scale_out[>=seq_len] f32)`
   - 源码与证据：[`fp8_gather_index_k.cu`](../../probes/pro6000/ops/fp8_gather_index_k.cu)、[`run_fp8_gather_cold_dram.py`](../../probes/pro6000/ops/run_fp8_gather_cold_dram.py)（冷 DRAM 轮换基准）、[`run_fp8_gather_index_k.py`](../../probes/pro6000/ops/run_fp8_gather_index_k.py)（L2 热缓存对照）、[`audit_fp8_gather_index_k.py`](../../probes/pro6000/ops/audit_fp8_gather_index_k.py)、[`logs-op01a-cold/`](../../probes/pro6000/ops/logs-op01a-cold/execution.log)、[`logs-op01a/`](../../probes/pro6000/ops/logs-op01a/audit.log)。
   - 架构设计（应用 `gmem_256bit_ldg_stg.md`）：1 CTA (256 threads) 负责 1 个 page（64 tokens）；每 token 128B FP8 K 由 4 个连续线程各发 1 条 256-bit 访存（`LDG.E.NA.ENL2.256.CONSTANT` + `STG.E.EF.ENL2.256`，或对照普通 `.nc` 版 `LDG.E.ENL2.256.CONSTANT` + `STG.E.ENL2.256`）；满页 64 个 FP32 scale（256B）由 threads `0..7` 发 8 条 256-bit 向量一次搬完，非 64 整除尾页标量安全搬运。全 4 个实例化 kernel 均 `REG=26, STACK=0, SHARED=0, LOCAL=0, 0 LDL/STL`，静态仅 72 条指令。
   - 正确性（Pod `yanghanshuo-dev` / `dev`，GPU0 `GPU-2c5d213e-219e-a207-4cba-39179b84b601`）：36 组固定测试（`seq_len ∈ {0, 1, 63, 64, 65, 255, 2048, 8192, 65536}` × `int32`/`int64` 乱序 `page_indices` × NA/EF 与 NC 两变体，累计 304,896 tokens，含尾保护区检查）及 1.031 GiB 轮换池下各尺寸抽检，与原 Triton kernel **位级 100% 一致（`max_diff=0.0`）**，原 `parse_probe_verdict(audit=True)` PASS。
   - **(1) 真实冷 GDDR7 DRAM 性能实测（1.0312 GiB KV Pool `num_pages=131,072` + 不重叠乱序 `page_indices` 切片轮换 + >=512 MiB 输出 ring buffer，彻底击穿 128 MB L2；镜像 ABBA 各 3 次独立配对，峰值参考 `1792 GB/s ≈ 1.79 TB/s`）**：

| `seq_len` | 有效搬运字节 | 对比组合 | 基线 e2e / device (μs) | 候选 e2e / device (μs) | `vs_base_device` 中位数 [min, max] | 有效冷 DRAM 带宽 (GB/s) | 占 `1.79 TB/s` 峰值比例 | `host_bound_ratio` (base / cand) | 窗口判定 |
|---|---|---|---|---|---|---|---|---|---|
| 2,048 | 0.54 MB | `cuda_256_na_ef` vs Triton | 24.03 / 15.563 | 13.19 / 5.863 | 2.655x [2.568, 2.705] | 34.7 → 92.2 | 5.2% | 1.00 / 0.98 | 两侧 host-bound |
| 8,192 | 2.16 MB | `cuda_256_na_ef` vs Triton | 24.54 / 15.652 | 13.44 / 5.683 | 2.758x [2.702, 2.767] | 138.2 → 380.5 | 21.2% | 1.00 / 0.99 | 两侧 host-bound |
| 32,768 | 8.65 MB | `cuda_256_na_ef` vs Triton | 38.10 / 23.156 | 15.45 / 10.184 | 2.274x [2.255, 2.279] | 373.6 → 849.5 | 47.4% | 0.67 / 0.56 | 接近阈值 |
| **65,536** | **17.30 MB** | **`cuda_256_na_ef` vs Triton** | **58.29 / 43.508** | **21.60 / 15.584** | **2.791x** [2.771, 2.794] | **397.7 → 1110.2** | **62.0%** | **0.36 / 0.37 (<0.5)** | **有效** |
| **65,536** | **17.30 MB** | **`cuda_256_nc` vs Triton** | **58.23 / 43.461** | **21.56 / 15.526** | **2.799x** [2.778, 2.804] | **398.1 → 1114.4** | **62.2%** | **0.36 / 0.37 (<0.5)** | **有效** |
| **65,536** | **17.30 MB** | **`cuda_256_na_ef` vs `nc`** | **21.58 / 15.622** | **21.64 / 15.600** | **1.000x** [0.999, 1.007] | **1107.5 → 1109.1** | **61.9%** | **0.36 / 0.37 (<0.5)** | **有效 (持平)** |
| **131,072** | **34.60 MB** | **`cuda_256_na_ef` vs Triton** | **97.92 / 83.362** | **30.82 / 25.203** | **3.308x** [3.306, 3.309] | **415.1 → 1372.9** | **76.6%** | **0.19 / 0.23 (<0.5)** | **有效** |
| **131,072** | **34.60 MB** | **`cuda_256_nc` vs Triton** | **98.18 / 83.309** | **30.74 / 25.138** | **3.314x** [3.307, 3.324] | **415.4 → 1376.5** | **76.8%** | **0.19 / 0.23 (<0.5)** | **有效** |
| **131,072** | **34.60 MB** | **`cuda_256_na_ef` vs `nc`** | **31.39 / 25.197** | **31.33 / 25.199** | **1.000x** [1.000, 1.000] | **1373.3 → 1373.2** | **76.6%** | **0.24 / 0.24 (<0.5)** | **有效 (持平)** |

   - **(2) L2 热缓存重复调用对照（56 MB 总工作集 < 128 MB L2，原 `timing.py` `measure_paired` 固定缓冲背靠背调用，仅作 L2 命中对照，不可当作 DRAM 带宽）**：

| `seq_len` | 有效搬运字节 | 变体 | 原 Triton e2e / device (μs) | SM120 CUDA e2e / device (μs) | `vs_ref_device` 中位数 [min, max] | 热 L2 表观带宽 (GB/s) | `host_bound_ratio` (ref / cand) | 窗口判定 |
|---|---|---|---|---|---|---|---|---|
| 2,048 | 0.54 MB | `cuda_256_na_ef` | 25.26 / 17.266 | 9.06 / 2.672 | 6.454x [6.452, 6.464] | 31.3 → 202.4 | 0.99 / 0.97 | 两侧 host-bound |
| 8,192 | 2.16 MB | `cuda_256_na_ef` | 25.30 / 17.273 | 9.15 / 3.090 | 5.568x [5.553, 5.590] | 125.2 → 699.9 | 0.99 / 0.83 | 两侧 host-bound |
| 32,768 | 8.65 MB | `cuda_256_na_ef` | 36.94 / 20.776 | 9.12 / 4.123 | 5.039x [5.038, 5.046] | 416.4 → 2098.2 | 0.83 / 0.63 | 两侧 host-bound |
| 65,536 | 17.30 MB | `cuda_256_na_ef` | 54.05 / 37.238 | 9.41 / 6.186 | 6.020x [6.019, 6.024] | 464.6 → 2797.1 | 0.46 / 0.41 (<0.5) | 热 L2 |
| 65,536 | 17.30 MB | `cuda_256_nc` | 54.06 / 37.246 | 9.52 / 6.190 | 6.017x [6.015, 6.019] | 464.5 → 2795.2 | 0.46 / 0.41 (<0.5) | 热 L2 |
| 131,072 | 34.60 MB | `cuda_256_na_ef` | 88.83 / 72.050 | 10.64 / 8.253 | 8.731x [8.718, 8.731] | 480.3 → 4192.7 | 0.24 / 0.31 (<0.5) | 热 L2 |
| 131,072 | 34.60 MB | `cuda_256_nc` | 88.82 / 72.061 | 10.66 / 8.254 | 8.730x [8.718, 8.732] | 480.2 → 4192.2 | 0.24 / 0.31 (<0.5) | 热 L2 |

   - 观察结论：
     - **冷 GDDR7 DRAM 真实收益**：在 1.03 GiB 池随机乱序页收集下，原框架 Triton kernel（1 token/CTA，每页 64 次分散页表加载与细粒度访存）带宽卡在 **`398–415 GB/s`（仅占峰值 22%–23%）**；SM120 256-bit CUDA 算子（1 CTA/page 合并 256-bit 读写）在 `seq_len = 65536 / 131072` 下达到 **`1110–1114 GB/s`（占 `1.79 TB/s` 峰值的 `62.0%–62.2%`）** 与 **`1373–1377 GB/s`（占峰值的 `76.6%–76.8%`）**，真实冷 DRAM 加速比为 **`2.79x / 3.31x`**（单次 e2e 延迟亦从 `58.3 / 97.9 μs` 降至 `21.6 / 30.8 μs`）。
     - **Cache Hint 对比（`NA/EF` vs `plain NC`）**：直接头对头 ABBA 配对证实，在纯流式无重用 gather 中，`.nc.L1::no_allocate` + `.L1::evict_first` 与普通 `.nc` 在 `seq_len=32768/65536/131072` 下完全持平（`1.000x`，仅在 `seq_len=8192` 快约 `1.020x`），说明瓶颈已纯由 GDDR7 DRAM 控制器吞吐决定，而保留 `NA/EF` 可在不损失任何吞吐的前提下避免污染同流相邻算子的 L1/L2 数据。
   - 状态：**已完成并通过冷 DRAM + 热 L2 双重验收**（冷 DRAM 远端目录 `/ssd1/zhennanc/pro6000-op01a-cold-dram-20261125`，compile 41.7s / run 52.6s，exit 0）。
   - **CR 提交（`aiak_sglang` `ds-dev-community-v41-pro6000`，commit `eb31f69e97`，基于 `3c3192b0e3`）**：
     - 新增 `python/sglang/kernels/jit/csrc/dsa/gather_index_k_cache.cuh`：TVM-FFI JIT kernel，与 `fused_store_index_cache.cuh` 同一 132×64 字节页布局；1 CTA/page，K 区按连续字节以 `kMaxVecBytes`（SM120 为 32 B）向量拷贝，满页 scale 用向量拷贝、尾页逐个 float；`int32`/`int64` 页表、PDL、`seq_len=0`；主机侧校验 shape/stride/对齐。
     - 新增 `python/sglang/kernels/ops/attention/gather_index_k_cache.py`：`load_jit` 封装与仅读元数据的可用性检查（HIP、非 132×64 页、指针未 32 B 对齐时返回 False）。
     - 修改 `srt/layers/attention/dsa/kpool_fp8_index.py`：`gather_index_k_scale_prefix_into` 签名不变，满足条件时调用 JIT，否则沿用原 Triton kernel；`srt/environ.py` 新增 `SGLANG_DSA_JIT_GATHER_INDEX_K`（默认 True）。
     - 新增 `test/registered/kernels/ops/attention/test_gather_index_k_cache.py`：`seq_len ∈ {1,63,64,65,255,2048,8191,65536}` × `int32/int64`，与 Triton 逐字节比对（scale 按位比较）、尾部行不被改写、`seq_len=0`、未对齐回退。
     - 镜像内验证（`yanghanshuo-dev` `/sgl-workspace/sglang` 同为 `3c3192b0e3`，独立副本 `/ssd1/zhennanc/aiak_sglang_cr1_gather` + `PYTHONPATH`）：单测 **18 passed**；经框架入口函数、1.03 GiB 冷池 8 组轮换、开关 env 对比：

| `seq_len` | Triton (μs) | JIT (μs) | 加速 | JIT 有效带宽 |
|---|---|---|---|---|
| 2,048 | 16.50 | 8.02 | 2.06x | 67 GB/s（launch 主导） |
| 8,192 | 16.39 | 7.99 | 2.05x | 271 GB/s（launch 主导） |
| 32,768 | 20.56 | 7.93 | 2.59x | 1090 GB/s |
| 65,536 | 39.24 | 9.88 | 3.97x | 1751 GB/s |
| 131,072 | 81.95 | 23.39 | 3.50x | 1479 GB/s |

     - 注：该表为单流 200 次背靠背的平均值，小尺寸被 launch 开销主导；`65536` 档 1751 GB/s 接近 1.79 TB/s 峰值，可能受轮换页部分落入 L2 影响，以上一节 ABBA 配对表为准。

2. **Op-01B-FP4：SM120 256-bit CUDA JIT `DSATokenToKVPool.get_index_k_fp4`（替换 8-kernel PyTorch 高级索引）**
   - 框架入口：`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:648` (`get_index_k_fp4`)，由 `deepseek_v4_backend.py:3282` (`get_low_ratio_index_k_fp4`) 调用。
   - **CR 提交（`aiak_sglang` `ds-dev-community-v41-pro6000`，commit `dc829a559c`，基于 `da015422fe`）**：
     - 新增 `python/sglang/kernels/jit/csrc/deepseek_v4/gather_fp4_index_k.cuh`：每 token 64 B payload（Blackwell 上 2 线程 × 32 B `LDG/STG.256`，低架构 4 线程 × 16 B）+ lane 0 拷贝 4 B `int32` scale；支持 `int32`/`int64` `slots`、2 的幂 `page_size` 位移优化与 PDL。
     - 新增 `python/sglang/kernels/ops/attention/dsv4/gather_fp4_index_k.py`：`load_jit` 封装与仅读元数据的对齐/布局守卫。
     - 修改 `python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py` 与 `python/sglang/srt/environ.py`（新增 `SGLANG_DSV4_JIT_GATHER_FP4_INDEX_K`，默认 True；设为 0 或布局不满足时回退原 PyTorch 路径，签名不变）。
     - 新增 `test/registered/kernels/ops/attention/test_gather_fp4_index_k.py`：在 `yanghanshuo-dev` 独立副本 `/ssd1/zhennanc/aiak_sglang_cr2_gather_fp4` 实测 **34 passed**（`num_tokens ∈ {1,7,63,64,65,255,2048,32768}` × `page_size ∈ {16,64}` × `int32/int64` + 0-token + fallback，位级精确一致）。
     - 镜像内 1.06 GiB 冷池（`num_pool_pages=262144, page_size=64, ring=8`，ABBA 100 次均值）配对性能：

| `num_tokens` | PyTorch 索引 (μs) | SM120 JIT (μs) | 加速 | JIT 有效带宽 |
|---|---|---|---|---|
| 2,048 | 101.89 | 9.92 | **10.27x** | 28.9 GB/s（launch 主导） |
| 8,192 | 100.12 | 10.00 | **10.01x** | 114.6 GB/s（launch 主导） |
| 32,768 | 101.24 | 9.94 | **10.19x** | 461.6 GB/s |
| 65,536 | 101.74 | 9.97 | **10.21x** | 920.4 GB/s |
| 131,072 | 205.42 | 14.60 | **14.07x** | **1256.9 GB/s**（70.1% of 1.79 TB/s） |

   - 状态：**已完成并提交单算子 CR（`dc829a559c`）**。

3. **Op-01B-TopK：SM120 `topk_ragged_kernel` + 升序/槽位映射后处理单 CTA 融合**
   - 框架入口：`python/sglang/kernels/ops/attention/dsv4/topk.py` (`topk_transform_ragged_fused_v2`) + `srt/layers/attention/dsv4/dense_prefill_indexer.py` (`plain_prefill_topk_fused`) + `srt/layers/attention/deepseek_v4_backend.py:3313–3340`
   - 实现与架构：
     - 在 `python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh` 中保留原 `topk_ragged_kernel` 100% 不变，新增 `topk_ragged_fused_kernel<kPDL, SlotT, kWriteRaw>`：
       - `seq_len <= topk` 快速路径跳过排序直接映射 `k_slots` 与减 `ks`；
       - 通用路径（`Register2` / `Register4` / `Streaming`）先将选中的 `topk` 索引写入 `s_topk_stage[2048]`，在 `forward()` 结束后复用已死亡的 `smem.storage`（16 KB+ union 空间）执行 1024 线程块内无分支升序 Bitonic Sort（`n_pad = next_pow2(topk) <= 2048`），单遍写出 `page_indices`（`k_slots[min(sel, num_slots-1)]`）与可选 `raw_indices`（`sel - ks[bx]`）。
     - 资源审计（`cuobjdump -res-usage`，`sm_120f`）：4 个融合变体均 **`REG:38–39, STACK:0, LOCAL:0, SHARED:27952`**（寄存器比原 `topk_ragged_kernel` 的 `REG:45` 还低，`27952 B` 支持 SM120 2 CTA/SM 满占用）。
     - `srt/environ.py` 新增 `SGLANG_DSV4_FUSED_TOPK_POSTPROCESS = EnvBool(True)`；`deepseek_v4_backend.py` 在 `plain_prefill_topk` 路径默认走融合实现（`publish_prefill`/`select_prefill`/XPU/设为 0 时保持原路径）。
   - 镜像内测试（`yanghanshuo-dev` 独立副本 `/ssd1/zhennanc/aiak_sglang_cr2_topk_fused`）：
     - 新增 `test/registered/kernels/ops/attention/test_topk_ragged_fused.py`：**61 passed**（`K ∈ {512, 1024, 2048}` × `L ∈ {256, 2048, 4096, 12000, 32768}` × `int32/int64` × `raw_indices` 开关 + 非对齐 `row_starts` + 重度 tie 分数）；
     - 原单测 `test/registered/kernels/ops/attention/test_topk_v2.py`：**288 passed**（零回归）。
   - 镜像内 ABBA 配对实测（`K=2048`，原 `topk_transform_ragged_v2` + PyTorch 5 步后处理 vs 融合单 kernel，40 次均值，GPU0 运行后 `0% / 0 MiB`）：

| `(B, L, K)` | 原分离路径 (μs) | 融合单 kernel (μs) | 节省 (μs) | 加速 |
|---|---|---|---|---|
| `(64, 4096, 2048)` | 118.03 | 15.81 | 102.21 | **7.46x** |
| `(256, 4096, 2048)` | 115.13 | 31.04 | 84.09 | **3.71x** |
| `(1024, 4096, 2048)` | 149.74 | 90.33 | 59.41 | **1.66x** |
| `(2048, 4096, 2048)` | 280.35 | 164.20 | 116.16 | **1.71x** |
| `(64, 12000, 2048)` | 115.24 | 17.78 | 97.47 | **6.48x** |
| `(256, 12000, 2048)` | 115.46 | 35.79 | 79.67 | **3.23x** |
| `(1024, 12000, 2048)` | 163.39 | 105.51 | 57.88 | **1.55x** |
| `(64, 32768, 2048)` | 114.83 | 23.09 | 91.74 | **4.97x** |
| `(256, 32768, 2048)` | 114.85 | 48.23 | 66.62 | **2.38x** |
| `(1024, 32768, 2048)` | 283.47 | 189.25 | 94.21 | **1.50x** |
| `(64, 65536, 2048)` | 115.14 | 28.38 | 86.77 | **4.06x** |
| `(256, 65536, 2048)` | 114.49 | 61.60 | 52.89 | **1.86x** |

   - 状态：**已实现并通过全部单测与性能验收，待主代理审核后在 `aiak_sglang` 统一 commit**。

4. **Op-02A：SM120 CUDA JIT 寄存器常驻 `_hc_mix_reduce_sinkhorn`（替换 Triton `hc_mix_stats_sinkhorn` 归约与 Sinkhorn 阶段）**
   - 框架入口：`python/sglang/kernels/ops/layernorm/mhc.py:2310`（`_hc_mix_reduce_sinkhorn_kernel`） / `:2368`（`hc_mix_stats_sinkhorn`）
   - 改动文件（5 个，基于 `afacdf4f33`，未 commit）：
     - 新增 `python/sglang/kernels/jit/csrc/layernorm/hc_mix_reduce_sinkhorn.cuh`：针对 `hc=4, MIX=24` 的寄存器常驻实现，16 lanes（半 warp）负责 1 行、1 CTA (128 threads) 并发处理 8 行，全部 20 轮 Sinkhorn 仅用 `__shfl_xor_sync`（`xor 1/2` 行规约、`xor 4/8` 列规约）驻留寄存器，支持 PDL；
     - 新增 `python/sglang/kernels/ops/layernorm/hc_mix_reduce_sinkhorn_jit.py`：`load_jit` 封装与元数据级 `is_jit_hc_mix_reduce_sinkhorn_supported` 检查；
     - 修改 `python/sglang/srt/environ.py`：新增 `SGLANG_MHC_JIT_SINKHORN = EnvBool(True)`；
     - 修改 `python/sglang/kernels/ops/layernorm/mhc.py`：`hc_mix_stats_sinkhorn` 签名 100% 不变，CUDA/contiguous/`hc==4`/`SGLANG_MHC_JIT_SINKHORN=1` 时走 JIT，其余回退原 Triton；
     - 新增 `test/registered/kernels/ops/layernorm/test_hc_mix_reduce_sinkhorn.py`。
   - 验证（`yanghanshuo-dev` 隔离副本 `/ssd1/zhennanc/aiak_sglang_cr4_sinkhorn`，`CUDA_VISIBLE_DEVICES=0`）：
     - `test_hc_mix_reduce_sinkhorn.py` + 既有 `test_mhc_kernels.py`：**108 passed**（84 新单测 + 24 既有单测，零回归）；
     - 数值误差：`M ∈ {1..8192}`, `num_slices ∈ {1,2,4,8,16}`, `iters ∈ {1,20}` 及极端大值/负值/近零输入下，`pre` `max_abs <= 1.79e-7`、`post` `max_abs <= 3.58e-7`、`comb` `max_abs <= 2.21e-6`（均远小于 `1e-5` 门槛）；
     - 资源与 SASS（`cuobjdump -res-usage`）：`REG:40, STACK:0, SHARED:0, LOCAL:0, 0 LDL/STL`。
   - ABBA 镜像配对性能（`hc=4, iters=20`, 200 次均值，原 Triton vs SM120 CUDA JIT）：

| `(M, num_slices)` | 原 Triton (μs) | SM120 JIT (μs) | 加速比 | `comb` 最大绝对误差 |
|---|---|---|---|---|
| `(1, 4)` | 14.48 | 4.88 | **2.97x** | `8.94e-08` |
| `(16, 4)` | 14.29 | 4.96 | **2.88x** | `2.09e-07` |
| `(64, 4)` | 14.29 | 5.21 | **2.74x** | `3.58e-07` |
| `(256, 4)` | 14.20 | 5.20 | **2.73x** | `3.58e-07` |
| `(1024, 4)` | 14.50 | 5.21 | **2.78x** | `7.75e-07` |
| `(4096, 4)` | 14.50 | 5.47 | **2.65x** | `7.15e-07` |
| `(8192, 4)` | 14.49 | 6.12 | **2.37x** | `2.21e-06` |
| `(1, 8)` | 14.12 | 5.91 | **2.39x** | `5.96e-08` |
| `(64, 8)` | 14.15 | 6.42 | **2.20x** | `1.79e-07` |
| `(1024, 8)` | 14.13 | 6.45 | **2.19x** | `1.01e-06` |
| `(4096, 8)` | 14.16 | 6.71 | **2.11x** | `9.24e-07` |
| `(8192, 8)` | 14.27 | 7.33 | **1.95x** | `1.19e-06` |

   - 状态：**已实现并通过全部单测与性能验收，待主代理审核后在 `aiak_sglang` 统一 commit**。

5. **Op-02B：SM120 256-bit 零共享内存 `mhc_post` CUDA JIT（替换 `mhc_post_tilelang`，暂存待合入）**
   - 框架入口：`python/sglang/kernels/ops/layernorm/mhc.py:1247`（`mhc_post`，默认通过 `SGLANG_MHC_JIT_POST=True` 启用，不满足或置 0 时回退 `mhc_post_tilelang`）
   - 暂存位置（保持 `aiak_sglang` 干净 `ahead 1` commit `73aac70f16`）：[`probes/pro6000/ops/wip-mhc-post/`](../../probes/pro6000/ops/wip-mhc-post/)（含 `mhc_post_jit.cuh`、`mhc_post_jit.py`、`test_mhc_post_jit.py`、`mhc_post_wiring.patch`）
   - 架构设计（应用 `gmem_256bit_ldg_stg.md` & `mufu_f2fp_ffma2_issue_overlap.md`）：特化 `hc=4, H%16==0`，2D Grid `(ceil_div(H/16, 128), N)`，零 shared memory 搬运；每线程 5 次 `LDG.E.ENL2.256` 读入 `x` 和 4 路 `residual`、显式 `__fmaf_rn(..., __fmaf_rn(p, x, __fmul_rn(a0, r0)))` 锁定与 TileLang 逐 bit 一致的累加顺序、32 次 `F2FP` (`cvt.rn.bf16x2.f32`) 打包、4 次 `STG.E.ENL2.256` 直接写出。
   - 验证（`yanghanshuo-dev` 隔离副本 `/ssd1/zhennanc/aiak_sglang_cr5_mhc_post_fix`，`CUDA_VISIBLE_DEVICES=0`）：
     - 单测：`test_mhc_post_jit.py` + 既有 `test_mhc_kernels.py`（含 `atol=0, rtol=0` 的 `test_mhc_fused_post_pre_matches_unfused`）**60 passed, 0 failed**，与 `mhc_post_tilelang` 逐 bit 100% 一致；
     - 资源与 SASS（`cuobjdump -res-usage` / `--dump-sass`）：`REG:72, STACK:0, SHARED:0, LOCAL:0, 0 LDL/STL`，`LDG.256=5, STG.256=4, F2FP=32`；
     - 冷 GDDR7 DRAM 轮换 ABBA 配对性能（`H=5120, hc=4`，工作集 `336–1511 MB > 128 MB L2`，3 次独立 ABBA 中位数，峰值参考 `1792 GB/s ≈ 1.79 TB/s`）：

| `N` | 轮换工作集 | 原 `mhc_post_tilelang` (μs / GB/s) | SM120 JIT (μs / GB/s / 峰值占比) | 加速比 | 3 次 ABBA 波动范围 (μs) |
|---|---|---|---|---|---|
| 64 | 336.5 MB (57 槽) | 20.94 / 281.9 | **5.70 / 1035.8 (57.8%)** | **3.674x** | TL `[20.33,21.65]` vs JIT `[5.51,5.85]` |
| 384 | 354.2 MB (10 槽) | 25.25 / 1402.7 | **23.98 / 1477.2 (82.4%)** | **1.053x** | TL `[24.82,25.27]` vs JIT `[23.91,24.05]` |
| 512 | 377.8 MB (8 槽) | 32.23 / 1465.1 | **31.70 / 1489.8 (83.1%)** | **1.017x** | TL `[32.21,32.52]` vs JIT `[31.68,31.71]` |
| 1024 | 377.8 MB (4 槽) | 64.92 / 1454.9 | **64.14 / 1472.7 (82.2%)** | **1.012x** | TL `[64.78,65.10]` vs JIT `[63.98,64.15]` |
| 4096 | 755.6 MB (2 槽) | 259.18 / 1457.7 | **257.28 / 1468.5 (81.9%)** | **1.007x** | TL `[259.07,259.69]` vs JIT `[257.04,257.31]` |
| 8192 | 1511.3 MB (2 槽) | 517.65 / 1459.7 | **515.73 / 1465.2 (81.8%)** | **1.004x** | TL `[517.47,517.71]` vs JIT `[514.91,515.86]` |

   - 观察：小 batch（`N=64`）因 2D Grid 铺满 188 SM 且消除 smem staging，加速达 **`3.67x`**（`20.94 → 5.70 μs`）；大 batch（`N >= 512`）两者均已贴近 GDDR7 有效带宽上限，SM120 JIT 稳定达 **`1465–1490 GB/s`（`81.8%–83.1%` 物理峰值）**，稳赢 `mhc_post_tilelang` 约 `0.4%–1.7%` 且 0 shared memory。
   - 状态：**已修复并通过全量 60 项单测与冷 DRAM 验收（暂存于 `wip-mhc-post/`，待当前 CR `f11c012539` 合入后再合入 `aiak_sglang`）**。

6. **Op-02C：SM120 Split-D `fused_hc_boundary` + JIT `hc_mix_reduce_sinkhorn` 端到端边界融合**
   - 框架入口：`python/sglang/srt/layers/fused_hc_boundary.py:28/:262`、`python/sglang/srt/models/deepseek_v4.py:3126–3175`
   - 暂存目录（未改动 `aiak_sglang`）：[`probes/pro6000/ops/wip-fused-hc-boundary/`](../../probes/pro6000/ops/wip-fused-hc-boundary/)（含 `fused_hc_boundary_sm120.py`、`bench_fused_hc_sm120.py`、`logs/execution-r2.log`、`logs/results_op02c.json`）。
   - 架构设计：
     - 将原 1D Grid `(cdiv(T, 16),)` 升级为 2D Grid `(cdiv(T, BLOCK_M), SPLIT_D)`，按 `T` 在 PRO 6000（188 SM）上自适应选 `SPLIT_D`（`T<=128 -> 20`、`T<=512 -> 10`、`T<=1536 -> 8`、`T>1536 -> 2`，`BLOCK_M=16, BLOCK_D=64, num_warps=4, num_stages=3`）；
     - 每个 D-slice 在片内直接把 `hi + lo` 合并为 1 份 `part_mix[SPLIT_D, T, 24]` 与 `part_sq[SPLIT_D, T]`，零改动直接喂给已验证的 SM120 寄存器常驻 JIT `hc_mix_reduce_sinkhorn_jit`；
     - `SPLIT_D > 1` 时后接轻量 `_rmsnorm_finalize_split_d_kernel` 规约 `part_ysq[SPLIT_D, T]` 并原地完成 `y` 的 RMSNorm。
   - 精度验证（`yanghanshuo-dev` 隔离目录 `/ssd1/zhennanc/pro6000-op02c-fused-hc-splitd`，`CUDA_VISIBLE_DEVICES=0`，`H=5120, hc=4, MIX=24, iters=20`，`T ∈ {1, 17, 64, 384, 1024, 4096, 8192}`）：
     - `h` 与分离路径 **逐 bit 100% 一致（`max_abs = 0.0`）**；
     - `y`（BF16）最大绝对误差 `0.0 ~ 1.56e-2`（`max_rel <= 7.81e-3`，<= 1 BF16 ULP）；
     - `pre / post / comb`（FP32）最大绝对误差 `pre <= 2.53e-6, post <= 3.64e-6, comb <= 3.46e-6`（全部 `<= 1e-5`）。
   - ABBA 配对绝对耗时对比（3 次独立 ABBA 中位数，单位 μs，vs 分离 4 步基线 & 原版无 split-D Triton `fused_hc_boundary`）：

| `T` | 最优配置 `(sd, bm, bd, w, s)` | 分离 4 步基线 (μs) | 原版 `fused_hc_boundary` (μs) | **SM120 Split-D + JIT Sinkhorn (μs)** | **vs 分离 4 步** | **vs 原版 fused** |
|---|---|---|---|---|---|---|
| 64 | `(20, 16, 64, 4, 3)` | 152.80 | 227.44 | **91.35** | **1.67x** | **2.49x** |
| 384 | `(10, 16, 64, 4, 3)` | 151.27 | 228.47 | **91.46** | **1.65x** | **2.50x** |
| 1024 | `(8, 16, 64, 4, 3)` | 151.22 | 230.28 | **104.14** | **1.45x** | **2.21x** |
| 4096 | `(2, 16, 64, 4, 3)` | 519.06 | 531.31 | **386.53** | **1.34x** | **1.37x** |
| 8192 | `(2, 16, 64, 4, 3)` | 1114.21 | 812.22 | **798.50** | **1.40x** | **1.02x** |

   - 状态：**全 `T` 区间（`T=64..8192`）均显著快于分离 4 步路径（`1.34x–1.67x`）与原版融合路径（`1.02x–2.50x`），精度全部达标；暂存于 `wip-fused-hc-boundary/`，待当前 CR 合入后再落入 `aiak_sglang`**。

7. **Op-03：FlashInfer `cutlass_fused_moe` 5-kernel Prologue 融合实测评估**
   - 框架入口：`srt/layers/moe/moe_runner/flashinfer_cutlass.py:115/:316/:348` → FlashInfer `0.6.18` JIT 源码 `csrc/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh`（`:664` `blockExpertPrefixSumKernel`、`:750/:797` `globalExpertPrefixSum[Large]Kernel`、`:876` `mergeExpertPrefixSumKernel`、`:1574` `expandInputRowsKernel`、`:1392` `computeStridesTmaWarpSpecializedKernel`）。
   - 实验与日志（未改动 `aiak_sglang` 及 Pod 系统 `flashinfer`）：[`probes/pro6000/ops/wip-flashinfer-moe/`](../../probes/pro6000/ops/wip-flashinfer-moe/)（`profile_baseline_moe.py`、`moe_prologue_fused.cu`、`run_moe_prologue_fused.py`、`logs/baseline_profile.log`、`logs/proto_execution.log`、`logs/proto_results.json`）。
   - **(1) 端到端 `cutlass_fused_moe` 基线剖析（`yanghanshuo-dev`, PRO 6000 SM120, `top_k=8, H=5120, inter=1536`, BF16）**：

| `(E, T)` | `cutlass_fused_moe` 总耗时 (μs) | 5-kernel Prologue 总计 (μs / 占比) | 各 kernel 拆分 (μs) |
|---|---|---|---|
| `(64, 64)` | 2095.59 | 9.70 (0.5%) | `fusedBuildExpertMaps=6.09`, `expandInputRows=3.62` |
| `(64, 512)` | 2457.59 | 26.12 (1.1%) | `block=6.99`, `global=1.63`, `merge=1.69`, `expand=15.81` |
| `(64, 2048)` | 4835.11 | 104.12 (2.2%) | `block=7.96`, `global=1.64`, `merge=1.64`, `expand=92.88` |
| `(64, 4096)` | 9313.68 | 274.55 (2.9%) | `block=8.58`, `global=1.74`, `merge=2.04`, `expand=262.19` |
| `(256, 64)` | 6893.56 | 11.53 (0.2%) | `fusedBuildExpertMaps=7.81`, `expandInputRows=3.72` |
| `(256, 512)` | 8319.51 | 26.43 (0.3%) | `block=7.57`, `global=1.65`, `merge=1.68`, `expand=15.52` |
| `(256, 2048)` | 9528.53 | 112.13 (1.2%) | `block=12.34`, `global=1.72`, `merge=3.37`, `expand=94.71` |
| `(256, 4096)` | 10923.43 | 288.83 (2.6%) | `block=18.96`, `global=1.94`, `merge=5.57`, `expand=262.36` |

   - **(2) 独立 SM120 融合原型实测（`moe_prologue_fused.cu`，30 组配置全部 8 项输出逐 bit 一致 `max_diff=0.0`，3 次 ABBA 中位数，μs）**：
     - `fused_3k`：合并 `globalExpertPrefixSum + computeStridesTma` 与 `mergeExpertPrefixSum + 256-bit expandInputRows`（5 核 → 3 核）；
     - `fused_4k_256`：合并 `globalExpertPrefixSum + computeStridesTma` + 独立 256-bit `expandInputRows`（5 核 → 4 核）。

| `(E, T)` | 基线 5-kernel (μs) | `fused_3k` (μs / 倍率) | `fused_4k_256` (μs / 倍率) |
|---|---|---|---|
| `(32, 64)` | 12.67 | 23.17 (0.55x) | 13.30 (0.95x) |
| `(32, 1024)` | 42.63 | 65.06 (0.66x) | 41.32 (1.03x) |
| `(32, 4096)` | 286.68 | 292.19 (0.98x) | 283.70 (1.01x) |
| `(64, 1024)` | 41.44 | 51.50 (0.81x) | 41.09 (1.01x) |
| `(64, 4096)` | 289.22 | 289.09 (1.00x) | 283.29 (1.02x) |
| `(256, 1024)` | 43.56 | 50.36 (0.86x) | 43.23 (1.00x) |
| `(256, 4096)` | 298.94 | 298.63 (1.00x) | 293.72 (1.02x) |

   - **结论与负结果记录**：
     1. FlashInfer 在 `T <= 256` 已内置单核 `fusedBuildExpertMapsSortFirstToken`（仅 6–8 μs）；在 `T >= 512` 走 3 步 prefix sum，但 3 步总计仅 `10–26 μs`（占整次 MoE 不到 **0.3%–1.1%**），真正的大头是 `expandInputRows`（`T=4096` 时 `262 μs`）；
     2. 强行将 `mergeExpertPrefixSum` 与 `expandInputRows` 融合成 `fused_3k`（按 `[E, num_blocks_per_seq]` 起 grid）在 `T=64..1024` 反慢 **`0.55x–0.88x`**，根因是每个 `(expert, block)` 分配的行数负载不均且 CTA 并行度远低于独立 `expandInputRows`（1 CTA/row）；
     3. 仅合并 `global + computeStridesTma` 并把 `expandInputRows` 升级为 256-bit（`fused_4k_256`）在 `T=4096` 也仅省 **`3–6 μs`（1.01x–1.02x，占整次 MoE 约 0.05%）**，因为 `expandInputRows` 在 `T=4096` 时需搬运 `32768 × 10KB ≈ 335 MB` 已被 GDDR7 带宽打满；
     4. 因此 **Op-03 收益极微且需改动第三方 FlashInfer 仓库，投入产出比低，实测证伪后不建议强推合入**。
   - 状态：**已完成实测与融合原型验证（负结果证伪，不建议改 FlashInfer）**。

8. **Op-03B：FlashInfer `0.6.18` 真实 `fused_moe_120` 在线 JIT 编译与端到端负载均衡 5→3 融合实测**
   - 隔离验证环境：`yanghanshuo-dev` 独立副本 `/ssd1/zhennanc/pro6000-op03b-flashinfer-e2e`（通过 `FLASHINFER_FORCE_JIT=1` + 独立 `FLASHINFER_WORKSPACE_BASE` 绕过 `flashinfer_jit_cache`，`-O3` 真实编译出 60 MB `fused_moe_120.so`，未改动系统 `/opt/sglang/.../flashinfer`、`/ssd3/zhennanc/flashinfer` 或 `aiak_sglang`）。
   - 证据归档：[`wip-flashinfer-moe-e2e/`](../../probes/pro6000/ops/wip-flashinfer-moe-e2e/)（[`cutlass_fused_moe_kernels.cuh.patch`](../../probes/pro6000/ops/wip-flashinfer-moe-e2e/cutlass_fused_moe_kernels.cuh.patch)、[`eval_flashinfer_moe_e2e.py`](../../probes/pro6000/ops/wip-flashinfer-moe-e2e/eval_flashinfer_moe_e2e.py)、[`logs/execution_bf16_fp8.log`](../../probes/pro6000/ops/wip-flashinfer-moe-e2e/logs/execution_bf16_fp8.log)、[`logs/nvfp4_e2e_r2.log`](../../probes/pro6000/ops/wip-flashinfer-moe-e2e/logs/nvfp4_e2e_r2.log)、[`logs/results_bf16_fp8.json`](../../probes/pro6000/ops/wip-flashinfer-moe-e2e/logs/results_bf16_fp8.json)、[`logs/results_nvfp4_r2.json`](../../probes/pro6000/ops/wip-flashinfer-moe-e2e/logs/results_nvfp4_r2.json)）。
   - **架构实现（`FLASHINFER_PRO6000_FUSED_PROLOGUE=1/0` 动态切换）**：
     1. 融合点 1：`globalExpertPrefixSum` + `computeStridesTmaWarpSpecialized` → `globalExpertPrefixSumAndStridesTmaKernel<512>`（`REG=80, STACK=0`, `512 × 80 = 40960 <= 65536` regs/block，确保 launch 成功；在 `TMA-WS` 路径即 NVFP4 下真实命中）；
     2. 融合点 2：`mergeExpertPrefixSum` + `expandInputRows` → 保持 1 CTA/row 负载均衡，在每 CTA 线程 0 对 `blocked_expert_counts_cumsum` 做二分查表还原 `expert_id` 与 `unpermuted_row` 并写回映射表（NVFP4 下顺带省去原 `expandInputRowsKernel` 里的 `findTotalEltsLessThanTarget` 二分查找），普通拷贝路径在 32B 对齐时启用 SM120 256-bit `ld/st.global.v8.b32`。
   - **端到端 `cutlass_fused_moe` 实测结果（`top_k=8, H=5120, inter=1536`, 3 次 ABBA 中位数；全部 30 组 BF16/FP8/NVFP4 均 `exact=True, max_diff=0.0`）**：

| 精度 & `(E, T)` | Prologue 核数变化 | Prologue CUDA 时间 (μs) | 端到端 `cutlass_fused_moe` (μs) | 端到端差值 / 倍率 |
|---|---|---|---|---|
| **NVFP4 `(64, 512)`** | **5k → 3k** | 24.4 → 23.7 | 750.52 → 750.68 | -0.16 μs (0.9998x) |
| **NVFP4 `(64, 2048)`** | **5k → 3k** | 75.4 → 74.7 | 1236.04 → 1234.27 | +1.77 μs (1.0014x) |
| **NVFP4 `(64, 4096)`** | **5k → 3k** | 138.7 → 136.1 | 2095.05 → 2090.49 | +4.56 μs (1.0022x) |
| **NVFP4 `(256, 512)`** | **5k → 3k** | 26.1 → 27.2 | 2547.32 → 2570.53 | -23.21 μs (0.9910x) |
| **NVFP4 `(256, 2048)`** | **5k → 3k** | 85.7 → 80.4 | 2946.35 → 2941.47 | +4.89 μs (1.0017x) |
| **NVFP4 `(256, 4096)`** | **5k → 3k** | 149.4 → 152.5 | 3442.57 → 3444.45 | -1.88 μs (0.9995x) |
| **BF16 `(64, 4096)`** | **4k → 3k** | 266.6 → 260.9 | 9002.65 → 8994.64 | +8.01 μs (1.0009x) |
| **FP8 `(256, 4096)`** | **4k → 3k** | 118.1 → 120.1 | 6879.00 → 6873.44 | +5.57 μs (1.0008x) |

   - **核心结论**：`torch.profiler` 明确证实 NVFP4 TMA-WS 路径已真实从 **5 个 kernel 降至 3 个 kernel**（`blockExpertPrefixSum` → `globalExpertPrefixSumAndStridesTmaKernel<512>` → `expandInputRowsKernel`，`global+strides` 从 `1.35+6.88=8.23 μs` 降至 `2.88 μs` 省了 `5.35 μs`），且全部 30 组测试逐 bit 相等（`max_diff=0.0`）；但由于 `expandInputRows` 内嵌 `merge` 引入 CTA 内二分查找和同步，且原 5-kernel 间已开启 PDL 隐藏了 launch 间隙，端到端 `cutlass_fused_moe` 净变化仅 **`-23 ~ +8 μs`（`0.991x–1.002x`，占总耗时 <0.25%）**，证实该融合在 FlashInfer 真实端到端中无显著收益。
   - 状态：**已完成真实 FlashInfer `fused_moe_120` 在线 JIT 编译与端到端 5→3 融合验证（30 组 `max_diff=0.0`，端到端净收益 <0.25%，确认不值得维护 FlashInfer fork）**。
