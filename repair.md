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
