# 010：修复 CUDA SM120 task → stub 编译目标传递

## 结果

009 的缺口已修复：真实 `cuda/sm120` task 经原 API 生成的 CUDA stub，现在由原 builder 解析为 `-O3 --use_fast_math -arch=sm_120`；CUDA prompt 和 SM120 KB 选择仍正确。
CPU-only 回归 **23 passed, 2 deselected，exit0**；原加载/lint复验 PASS、0 issues。不是实际模型生成，也没有GPU编译/执行。

## 最小修改与范围

仅核心文件 [taskcard.py](../../src/forgekernel/taskcard.py) 的 `render_kernel_stub` CUDA分支增加SM120初始目标行：

```cpp
// fk-cuda-cflags: -arch=sm_120
```

- 仅 `task.language == "cuda"` 且 `task.arch == "sm120"` 生效。
- SM100仍通过原builder默认SM100a；其他arch行为不变（本次不认证其他arch适配）。DSL输出不变。
- 不改全局builder/export参数函数，不使用 `CUTE_DSL_ARCH=sm_120a` 来推导CUDA目标；submit中的该变量保留原行为。
- 这是新stub的初始配置。用户之后要改目标，应**替换该行**，不能简单再追加第二个arch/gencode行；原builder支持显式arch/gencode但不处理相互矛盾的多个目标，本次不扩大其行为。
- 旧任务stub不自动迁移；需检查并手动替换目标行。回退仅撤销上述窄修改，既有知识库/probes不受影响。

## 回归与真实API离线检查

新增 [test_taskcard_cuda_target.py](../../tests/test_taskcard_cuda_target.py) 六个case：SM120/SM100/SM90保持行为、原builder与实际export_solution compile_options一致、替换显式arch/gencode优先且不加默认、DSL完全相同。

新增 [check_task_pipeline_fixed.py](../../probes/pro6000/check_task_pipeline_fixed.py)：原 `load_task → new_run → new_operator → render_kernel_stub/write_loop_toml/write_submit`，再原prompt渲染和builder/export参数解析。`FakeBackend.calls=[]`，没有LLM调用；没有调用会git commit的write_card。009原脚本和失败快照全部保留，不覆盖其历史断言。

独立快照 `/ssd1/zhennanc/pro6000-target-fix-010-20261124-r2`，Pod已有Python3.12.15，环境 `CUDA_VISIBLE_DEVICES=`，未安装。
仅同步src/tests/skills/meta/hw_kb、pyproject、models/loop配置及检查脚本；未同步local.env/backends或凭据。

```sh
R=/ssd1/zhennanc/pro6000-target-fix-010-20261124-r2
# 以下命令均通过 kubectl exec 在原Pod/h3执行：
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python \
  "$R/probes/pro6000/check_task_pipeline_fixed.py" "$R" "$R/generated"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R/src" python -m pytest \
  -q -p no:cacheprovider --basetemp="$R/pytest-temp" \
  "$R/tests/test_taskcard_cuda_target.py" "$R/tests/test_leaderboard_cuda_student.py" \
  -k 'not cmd_guard and not sealed_card'
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python \
  "$R/probes/pro6000/check_kb_integration.py" "$R"
```

新测试文件完整运行；旧文件剔除2项cmd/sealed guard测试，前者会unlink临时probe，后者不属于本修复，避免删除与不必要副作用。其余使用原no-git fixture；builder load测试替换extension为fake，不运行GPU。

- [真实API日志](../../probes/pro6000/logs-010/task-check-r2.log)：exit0，SM120 flag、正确prompt、无backend调用。
- [pytest日志](../../probes/pro6000/logs-010/pytest-r2.log)：23 passed, 2 deselected in 1.77s，exit0。
- [原加载/lint日志](../../probes/pro6000/logs-010/kb-check-r2.log)：exit0、0 issues，SM120精确文件集、没有选SM100。
- [生成产物结果](../../probes/pro6000/logs-010/generated/results.json)：旁边保留task、run snapshot、配置、stub和渲染prompt。

## 首轮失败与修正历史

首次真实任务集成已PASS，但新增5个export测试失败：复用了RMS卡fixture，其problem要求 `run(hidden_states, weight, output)`，而新task stub是`run(x)`。这是测试fixture签名不一致，不是目标修复失败。
[首次pytest日志](../../probes/pro6000/logs-010/pytest.log)保留：5 failed, 18 passed, 2 deselected，exit1。修正测试fixture为匹配task的value-returning定义，未修改生产export检查，然后用全新-r2快照通过23项。未覆盖首次快照/日志。

## 下一唯一项

评估实际任务生成闭环的最小需求：选择一个代表算子、现成可授权backend与明确预算，确认运行方式后做真实生成/正确性/性能验收。不要将本次CPU配置通过当成模型生成成功，也不继续无边界追加基础probe。

无GPU、无服务kill/restart/修改、无安装/删除/提交；所有后台job已收集。核心diff仅上述5行局部修改；新增测试/离线脚本和证据独立保存。
