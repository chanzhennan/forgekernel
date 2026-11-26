# 问题与修复记录（Repair Log）

本文件专门记录 SM120 知识库构建与 PRO 6000 算子开发过程中遇到的问题、根因与修复方案；`next.md` 仅记录已完成事项。

## 2026-11-25

### R001：原测试 Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` 释放，切换至 `yanghanshuo-dev`
- **现象**：021 启动时 `kubectl exec` 返回 `NotFound`。
- **修复**：用户授权切换至 `yanghanshuo-dev`（容器 `dev`，8 卡 PRO 6000 空闲，工作目录 `/ssd1/zhennanc`），021 及后续算子均在此 Pod 验证。

### R002：CUDA 13.0 `-arch=sm_120a` 默认降级为 `.target sm_120`
- **现象**：021 首轮 `r1` 中 `setmaxnreg` 与 MXFP8/NVFP4 block-scaled `mma.sync` 编译报错 `not supported on .target 'sm_120'`；NVFP4 `.scale_vec::2X` 报错 `Illegal modifier`。
- **修复**：改用 `-gencode=arch=compute_120a,code=sm_120a`（原 `cuda_kernel_flags` 白名单已放行），NVFP4 改用 `.scale_vec::4X`，并同步修正 `ws_mbarrier_bulk_ring_k` 中 `empty_parity[2]` 初值 `{1u,1u} -> {0u,0u}`，`r3` 全量通过。

### R003：`aiak_sglang` 中未搜到精确符号 `_gather_fp4_index_k_kernel`
- **现象**：在宿主机 `/ssd3/zhennanc/baidu/hac-aiacc/aiak_sglang` 及 `yanghanshuo-dev` 容器内检索，未找到名为 `_gather_fp4_index_k_kernel` 的定义；实际框架中 FP4 prefill 使用 `pool.get_low_ratio_index_k_fp4`（`deepseek_v4_memory_pool.py:648`），FP8 使用 `gather_index_k_scale_prefix_into`（`kpool_fp8_index.py:31`）与 `_get_k_and_s_triton_kernel`（`index_buf_accessor.py:638`）。
- **处理**：按用户要求先从 FP8 路径切入，严格保持 `gather_index_k_scale_prefix_into` 与 `topk_transform_ragged_v2` 的框架接口。

### R004：小工作集复测命中 128MB L2 导致虚高带宽（>1.79 TB/s），补建 >1GiB 轮换冷 DRAM 基准口径
- **现象**：PRO 6000 物理 GDDR7 峰值带宽约 `1.79 TB/s`（`1792 GB/s`）；Op-01A 首轮 `run_fp8_gather_index_k.py` 使用 `num_pool_pages=2560`（约 `21.6 MB`）与固定输出缓冲（总工作集约 `56 MB < 128 MB L2`）背靠背重复调用，导致 `seq_len=131072` 测得约 `4.19 TB/s` 的 L2 热缓存带宽，不能代表真实大模型数 GB KV Pool 下的冷 DRAM 性能。
- **修复**：新增 [`run_fp8_gather_cold_dram.py`](probes/pro6000/ops/run_fp8_gather_cold_dram.py)（日志保存在 [`logs-op01a-cold/`](probes/pro6000/ops/logs-op01a-cold/execution.log)，保留原热缓存日志作对照），分配 `num_pages=131072`（`1.0312 GiB` KV Pool）+ 64–4096 组不重叠乱序 `page_indices` 切片 + `512 MiB` 输出 ring buffer，在相同轮换序列与镜像 ABBA 口径下重测：冷 DRAM 下有效带宽严格低于 `1792 GB/s`（`seq_len=65536 / 131072` 分别为 `1110–1114 GB/s` 占峰值 `62.0%–62.2%`、`1373–1377 GB/s` 占峰值 `76.6%–76.8%`，较原 Triton 的 `398 / 415 GB/s` 快 **`2.79x / 3.31x`**）。后续所有访存密集型算子统一要求建立 >128MB L2 轮换冷 DRAM 基准。

### R005：Op-01B-TopK `topk_v2.cuh` 首轮编译报错 `LaunchKernel` 拷贝构造已删除
- **现象**：`auto launch = LaunchKernel(...).config(...);` 触发 `sglang::host::LaunchKernel` 拷贝构造函数已删除的编译错误。
- **修复**：改为先通过三元表达式选出目标函数指针 `kernel`，再以右值链式调用 `LaunchKernel(...).config({.use_pdl = kUsePDL}).launch(kernel, params)`；复测编译通过，新单测 61 passed、原 `test_topk_v2.py` 288 passed。

### R006：Op-02A 单测对 20 轮 Sinkhorn 行和收敛容差假设过严
- **现象**：`test_hc_mix_reduce_sinkhorn.py` 首轮中 JIT 与 Triton 逐元素 `max_abs <= 1e-5` 全通过，但测试里额外断言 `(row_sums - 1.0).abs().max() < 1e-3` 失败（部分随机矩阵 20 轮有限迭代后行和与 1.0 差约 `0.038`，与原 Triton 行为一致）。
- **修复**：改为验证最终列归一化 `(col_sums - 1.0).abs().max() < 1e-4` 以及行和与原 Triton 参考严格一致 `(row_sums - ref_row_sums).abs().max() <= 4e-5`，复测 `test_hc_mix_reduce_sinkhorn.py` + `test_mhc_kernels.py` 共 **108 passed**。

### R007：Op-02B `mhc_post_jit.cuh` 与 `test_mhc_fused_post_pre_matches_unfused`（`atol=0, rtol=0`）存在 1-ULP 差异
- **现象**：在 `yanghanshuo-dev` 上测试 `mhc_post_jit.cuh` 时，`test_mhc_kernels.py::test_mhc_fused_post_pre_matches_unfused`（断言 `residual_out` 与 `residual_ref` `atol=0, rtol=0` 位级相等）出现 20 项失败（如 `N=32, H=4096` 下 `8 / 524288` 个元素差 1 ULP）。
- **根因**：TileLang 生成的 `mhc_post_tilelang`（以及小 batch `mhc_fused_post_pre_fma_tilelang`）虽然源码写为 `x_local = c * d; x_local += a[0] * b[0];`，但 `nvcc` 将第一项合并为 `fma(p, x, a0 * r0)`（即先算 `a0 * r0` 再与 `p * x` 做 FMA），而 `mhc_post_jit.cuh` 原先写的是 `fmaf(a0, r0, p * x)`（先算 `p * x` 再与 `a0 * r0` 做 FMA），在极少数处于 BF16 舍入中点附近的样本上差 1 ULP。
- **修复**：在 [`wip-mhc-post/mhc_post_jit.cuh`](probes/pro6000/ops/wip-mhc-post/mhc_post_jit.cuh) 中改为显式 `__fmaf_rn(a3, r3, __fmaf_rn(a2, r2, __fmaf_rn(a1, r1, __fmaf_rn(p, x, __fmul_rn(a0, r0)))))` 锁定与 TileLang 完全一致的 FMA 收缩顺序（不受 `--use_fast_math` 重排影响）；在隔离目录 `/ssd1/zhennanc/aiak_sglang_cr5_mhc_post_fix` 复测 `test_mhc_post_jit.py` + `test_mhc_kernels.py` **60 passed (0 failed)**，与 TileLang 逐 bit 100% 一致。

### R008：Op-02C `fused_hc_boundary_sm120.py` 首轮手写展开 4 路系数导致 Triton 共享内存超限（172 KB > 101 KB）
- **现象**：首轮（`logs/execution-r1.log`）在循环外预加载全部 24 个标量系数并手写展开 4 路 `k=0..3` `tl.dot` 时，Triton 在 `num_stages=3` 下把 4 份 `w2` tile 同时做软件流水线缓存，触发 `OutOfResources: shared memory, Required: 172032, Hardware limit: 101376`。
- **修复**：恢复为 `for k in tl.static_range(4):` 循环体（让 Triton 复用单个 `w2` 流水线缓冲），同时保留 2D `(M_blocks, SPLIT_D)` Grid 与片内 `hi+lo` 归约输出 `[SPLIT_D, M, 24]`；`r2` 全部配置编译运行成功，无共享内存超限。

## 2026-11-26

### R009：Op-03B FlashInfer `fused_moe_120` 在线 JIT 编译排障（Debug 触发、重载冲突与 1024 线程寄存器超限）
- **现象 1**：设置 `FLASHINFER_JIT_VERBOSE=1` 时，`flashinfer/jit/core.py` 将其视为 debug 开关，传入 `-g -O0 --device-debug` 导致 97 个 CUTLASS 源文件编译卡死超时。
  - **修复**：改为 `FLASHINFER_JIT_DEBUG=0 FLASHINFER_JIT_VERBOSE=0`（`-O3 -DNDEBUG`），增量重编 `cutlass_fused_moe_instantiation.cu` 仅需 ~141 秒。
- **现象 2**：给 `expandInputRowsKernelLauncher` 追加带默认参数的新参数与 `moe_util_kernels.h:60` 的 22 参数声明构成重载二义性，编译报错 `more than one instance of overloaded function matches`。
  - **修复**：将融合版命名为独立函数 `expandInputRowsKernelLauncherFused`，原 `expandInputRowsKernelLauncher` 保持 22 参数签名并转发调用。
- **现象 3**：`globalExpertPrefixSumAndStridesTmaKernel<1024>` 实测 `REG=80`，`1024 × 80 = 81920 > 65536` regs/block 导致 NVFP4 下 launch 静默失败（`torch.profiler` 缺失该 kernel，且 `E=64, T=512` 出现数值误差）。
  - **修复**：改为 `512` 线程（`512 × 80 = 40960 <= 65536`），并在 `expandInputRowsKernel` 的 NVFP4 分支直接复用已查出的 `s_expert_id` 避免二次二分查找；重编后 NVFP4 全部 10 组 `exact=True, max_diff=0.0`，`torch.profiler` 证实 5 核真实降为 3 核。
