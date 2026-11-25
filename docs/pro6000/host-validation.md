# 本地回归测试环境检查

当前本地 Python 为 3.10.12，而 [项目元数据](../../pyproject.toml)要求 Python >=3.11。

执行：

```sh
PYTHONPATH=src python3 -m pytest tests/test_kb_arch.py -q
```

结果：退出码 4，conftest 导入时 `ModuleNotFoundError: No module named 'tomllib'`。
测试未执行，不代表架构隔离逻辑失败。系统未找到 python3.11/3.12/3.13 或 uv，未安装或修改全局环境。

下一步：使用已有的 Python >=3.11 环境运行该组回归；与 GPU probe 分开记账。

## CUDA 目标参数静态检查

从原 `card_template/eval/leaderboard.py` 用 Python AST 取出原样的 `cuda_kernel_flags` 及其常量执行，未导入 GPU 运行库。

- 默认参数：`-O3 --use_fast_math -gencode=arch=compute_100a,code=sm_100a`。
- 显式注释 `// fk-cuda-cflags: -arch=sm_120 -lineinfo` 后：`-O3 --use_fast_math -arch=sm_120 -lineinfo`。
- 断言 SM120 参数通过白名单且不再追加 SM100a：通过，退出码 0。

此结果仅验证原 builder 的参数选择逻辑，不是 nvcc 编译或 GPU 认证。
