# 仓库现有 probe 骨架与工具

[返回进度](../../next.md)

本页记录最初的只读源码摸底，不作为 GPU 认证结果。仓库提供可复用的结构与工具，但当次检索未发现独立的完整 SM120 microbenchmark 工程模板；后续实现和测试状态见验证索引。

## 1. Probe 结构示例

[CUDA gpu_probe_ladder](../../hw_kb/cuda/sm100/gpu_probe_ladder.md) 给出 Python 驱动结构：
- 每个验证阶段独立子进程、单独超时，防止一个 CUDA 错误污染后续阶段。
- 区分事实与 verdict，最后输出自包含摘要。
- CUDA 模式调用 builder 加载单独的 `.cu`；编译和运行分开判断。
- 使用可辨识输入核对布局；不能只判断有没有报错。

它是结构片段和方法说明，不是开箱即用的完整 kernel；方法可借鉴，但不能继承 B200 硬件结论。

## 2. CUDA 构建入口

[leaderboard.py](../../src/forgekernel/card_template/eval/leaderboard.py) 的 `load_cuda_entry(path, entry)` 使用 PyTorch C++ extension 编译单文件 CUDA，要求文件自带 `PYBIND11_MODULE` 导出。

`cuda_kernel_flags` 默认使用 SM100a；SM120 必须显式覆盖目标，例如：

```cpp
// fk-cuda-cflags: -arch=sm_120 -lineinfo
```

参数白名单和默认目标行为已做静态检查；编译、加载和 GPU 执行以[验证索引](validation-log.md)的独立记录为准。

## 3. 计时基础设施

[timing.py](../../src/forgekernel/card_template/eval/timing.py) 提供算子级双窗口计时、host-bound 检查和 paired 对照方法。
用于机制 microbenchmark 时须明确实际测量对象；指令延迟/吞吐不等于整个算子计时，仍需要专门 kernel。

## 4. 后续拟补齐

拟新增目标明确的 `.cu` kernel + Python probe driver，详细记录使用 [验证模板](benchmark-template.md)。
首轮独立验证：编译目标、launch/readback 正确性、边界输入；性能另测。
用户已确认服务 sleep 并授权测试；仅限量单卡执行，不 kill、重启或修改同事服务。
