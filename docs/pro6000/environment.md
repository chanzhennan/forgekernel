# 环境观测

[进度](../../next.md) · [计划](plan.md)

2026-11-24 初次只读查询记录；当时未运行 microbenchmark。下表是 API 观测，不是性能认证；后续测试独立记录在验证索引。

| 项目 | 观测 |
|---|---|
| Pod / 容器 | `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3` |
| 可见 GPU | 8 |
| GPU 报告名称 | `CF-NG-RPBZZZ6-P`；精确商品 SKU 待验 |
| Compute Capability | 第 0 张卡为 12.0（SM120） |
| SM 数 / L2 | 第 0 张卡为 188 / 128 MB（PyTorch 报告） |
| 显存（nvidia-smi） | 每卡 97,887 MiB |
| 显存（PyTorch） | 第 0 张卡 `101974081536` bytes；与上项查询口径不同，差异原因待验 |
| 功率上限 | 每卡 600 W；不是实测耗电 |
| 驱动 | 580.105.08 |
| nvcc | 13.0.88 |
| PyTorch / CUDA 构建 | 2.14.1+cu130 / 13.0 |
| Triton | 3.8.0 |

## 查询口径

通过 `kubectl exec` 在上述容器执行以下查询，均成功：

```sh
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
nvcc --version
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.device_count()); print(torch.cuda.get_device_properties(0))'
python -c 'import importlib.metadata as m; print(m.version("triton"))'
```

PyTorch 属性查询发生过 CUDA 初始化，但未运行测试 kernel、训练或压测。

## 开测授权与设备绑定

后续查询 8 张卡均有 `sgl_diffusion::scheduler` 驻留，每卡约 75 GB 显存。
用户明确确认服务已 sleep、Pod 供测试使用，允许单卡 probe，但禁止 kill、重启或修改既有服务。
GPU0 当前 nvidia-smi UUID 为 `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`。
早期 PyTorch 报告的 UUID 与之不同，原因未确认；每次测试以当次设备绑定与日志为准，不假定环境从未变化。
`nvcc`、`ptxas`、`cuobjdump`、`ncu`、`compute-sanitizer` 和 `timeout` 均能找到；工具存在不等于 profiling 权限已验证。

## 待验

- 商品 SKU 与官方规格来源；各卡一致性及可用的专用测试卡。
- shared memory、寄存器、线程块和 occupancy 限制；频率与运行时负载。
- 合法编译目标、CUTLASS/CuTe DSL 版本与兼容性。
- Nsight Compute、compute-sanitizer 的版本、权限和实际可用性。
- 各硬件接口的官方支持范围与最小编译/运行证据。
- 实测带宽、吞吐、延迟：目前没有数据，不沿用 B200 数字。
