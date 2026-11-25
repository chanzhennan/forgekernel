# 009：CUDA SM120 任务配置到生成入口的离线验证

## 结论：配置目标传递 FAIL，缺口已复现

真实任务 `language="cuda", arch="sm120"` 能加载，并生成 `cuda-sol`、`kb_arch="sm120"`、`kernel.cu` 和正确的 CUDA/SM120 student prompt；但原 CUDA stub 没有编译目标注释，原 builder 返回 `compute_100a/sm_100a`。因此不能声称实际生成算子链路已支持SM120。

复现程序退出0表示**缺口被成功复现**，不是目标验收通过。没有GPU编译/执行，没有调用LLM或付费backend，没有读取local.env或API密钥。

## 真实入口与调用链

- [README](../../README.md) 的 `forge new tasks/<op>` → [launch.cmd_new](../../src/forgekernel/launch.py#L185-L205)：加载task、machine、检查provider、创建run；它不直接生成算子。
- [task.load_task](../../src/forgekernel/task.py#L228-L295)：task语言只接受 `cuda/cutedsl`，CUDA映射到 `cuda-sol`，架构校验KB目录。语言映射见同文件82–84行。
- [runs.new_run](../../src/forgekernel/runs.py#L101-L130)：snapshot任务，不生成kernel。
- `forge run` 后续才生成judge/card并调用agent；本次没有启动此过程。为禁止内部git commit，未调用会commit的 [write_card](../../src/forgekernel/taskcard.py#L123-L164)，改为直接调用其**未改写的组成API**：`scaffold.new_operator`、`render_kernel_stub`、`card_problem`、`write_loop_toml`、`write_submit`。
- [write_loop_toml](../../src/forgekernel/taskcard.py#L290-L305)正确写入 `language=cuda-sol`、`kb_arch=sm120`；[write_submit](../../src/forgekernel/taskcard.py#L272-L287)写入 `CUTE_DSL_ARCH=sm_120a`，但这不是CUDA builder读取的目标参数。
- 原 `lang_mode.prompt_path`、driver `_meta_prompt/_bindings/render_prompt` 实际选取 `meta/cuda/student_prompt.md`；渲染产物包含 `kernel.cu` 及绝对 `hw_kb/cuda/sm120` 路径，未留KB占位符。

## 最小复现

[独立检查脚本](../../probes/pro6000/check_task_pipeline.py)在Pod已有Python3.12、`CUDA_VISIBLE_DEVICES=`条件运行；使用原测试`FakeBackend`仅构造context，`backend.calls=[]`，没有模拟出模型生成成功。

```sh
R=/ssd1/zhennanc/pro6000-task-integration-009-20261124
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- \
  env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python \
  "$R/probes/pro6000/check_task_pipeline.py" "$R" "$R/generated"
```

独立目录创建前检查不存在；snapshot只同步代码、模板、测试、知识库及无凭据的models/loop配置，未同步local.env/backends配置。未安装依赖，未改原代码。通过原API生成的任务、run快照、stub、loop/submit配置和prompt均保留在[generated证据目录](../../probes/pro6000/logs-009/generated/results.json)旁。

[原执行日志](../../probes/pro6000/logs-009/task-check.log)关键结果：

```text
task language=cuda -> loop language=cuda-sol
kb_arch=sm120, kernel_file=kernel.cu, prompt_render=PASS
submit CUTE_DSL_ARCH=sm_120a
原stub flags: -O3 --use_fast_math -gencode=arch=compute_100a,code=sm_100a
显式注释对照: -O3 --use_fast_math -arch=sm_120
cuda_arch_propagation=FAIL
```

## 根因与修复建议（本任务未修）

- [render_kernel_stub](../../src/forgekernel/taskcard.py#L370-L392) CUDA分支完全未使用 `task.arch`，没有 `fk-cuda-cflags`。
- [原builder参数函数](../../src/forgekernel/card_template/eval/leaderboard.py#L420-L445)在源码没有 `-arch/-gencode` 时追加SM100a默认值。
- `CUTE_DSL_ARCH` 不参与该函数，不能补上缺口。显式 `// fk-cuda-cflags: -arch=sm_120` 对照已通过原函数验证，但未修改生成stub。

建议下一唯一任务：最小修改taskcard CUDA stub，为 `task.arch == "sm120"` 写经过实测的 `-arch=sm_120`；保持SM100原默认行为和其他架构现状，**不要直接复用CUTE_ARCH的sm_120a，也不要为其他未验证架构猜映射**。长期可设计独立CUDA arch映射/未知架构失败关闭，但不是本次窄修复范围。

回归用例：SM120任务stub经原builder和导出参数函数均只含SM120；SM100保持旧默认SM100a；原builder手写显式`-arch/-gencode`优先且不追加默认；DSL不变。生成stub中的默认注释与用户后续显式参数覆盖策略应单独测试，避免简单追加第二个`-arch`。

## 原测试执行

先读test_kb_arch、test_leaderboard_cuda_student及测试fixture，选不运行真实GPU/LLM且使用no-git scaffolding的最小集。Pod已有pytest，无安装：

```sh
# $R 是上面的独立快照
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/src" python -m pytest -q -p no:cacheprovider \
  "$R/tests/test_kb_arch.py::test_bindings_render_the_runs_tree_from_the_same_function_the_gates_use" \
  "$R/tests/test_kb_arch.py::test_every_kb_prompt_renders_the_runs_tree_and_leaves_no_token_behind" \
  "$R/tests/test_leaderboard_cuda_student.py::test_the_card_builds_with_the_flags_export_writes"
```

[pytest原日志](../../probes/pro6000/logs-009/pytest.log)：**9 passed in 1.98s，exit0**。这些既有测试未覆盖SM120 task→CUDA stub目标传播，因此它们通过不抵消本项FAIL。

## 验证边界

这是CPU-only配置/模板检查，不是microbenchmark认证或模型生成验收。未运行完整write_card/forge run/LLM；没有新生成算子的正确性和性能结论。原生产服务、GPU状态和仓库核心源码均未修改；无安装、删除或提交。后续仍需修复后重做配置集成，再在授权backend下验证实际生成闭环。
