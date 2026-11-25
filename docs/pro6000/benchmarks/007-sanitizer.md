# 007：002–006 既有 probe 的 compute-sanitizer 补验

## 一句话结果
2026-11-24：指定11项串行检查全部通过，工具退出码均0，memcheck/synccheck均 `ERROR SUMMARY: 0 errors`，racecheck均 `0 hazards (0 errors, 0 warnings)`；原probe均误差0。补验执行时未编译、未改原driver；后续已审核并将真实工具覆盖补写5个KB条目，无性能主张。

## 工具与执行边界
- Compute Sanitizer 2025.3.1.0（build36400806），Pod已有工具，无安装；root身份。实际11项执行无权限/SM120不支持提示。
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，`CUDA_VISIBLE_DEVICES=0`，GPU UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`。
- 新输出目录 `/ssd1/zhennanc/pro6000-validation-007-20261124T105000Z/logs`，创建前确认不存在；旧probe目录、二进制、源码、driver、原日志均保留。
- 严格串行，一项完成后才开始下一项；每项独立进程组、45秒timeout，工具 `--error-exitcode 86`。无超时，未发送kill信号；若超时，代码仅结束自己新建的probe进程组。
- 使用原driver的 `run` 分支和既有 `.so`，不执行compile分支、不重新build；`PYTHONDONTWRITEBYTECODE=1`避免新增缓存。
- 后置GPU0为1%/75467MiB，前置0%/75467MiB；PID1及scheduler9639–9646前后存在，未kill/restart或修改服务。即时util不是性能结论。

## 检查矩阵
每项同时要求：工具退出0、对应summary零错误/零hazard、原probe数值PASS。不能仅凭原probe打印PASS认定sanitizer通过。

| Probe | Tool | 退出码 | 错误/风险数 | 已测范围 | 日志 |
|---|---|---|---|---|---|
| 002 | memcheck | 0 | 0 errors | 304样本；对齐float4/标量回退/尾部 | [日志](../../../probes/pro6000/logs-007/002-memcheck.log) |
| 003 | memcheck | 0 | 0 errors | 132样本；两shared布局/三置换 | [日志](../../../probes/pro6000/logs-007/003-memcheck.log) |
| 003 | racecheck | 0 | 0 hazards，0 errors/0 warnings | 同上，含partial block | [日志](../../../probes/pro6000/logs-007/003-racecheck.log) |
| 003 | synccheck | 0 | 0 errors | 同上，无条件CTA barrier | [日志](../../../probes/pro6000/logs-007/003-synccheck.log) |
| 004 | synccheck | 0 | 0 errors | 66样本；full-mask shuffle/zero padding | [日志](../../../probes/pro6000/logs-007/004-synccheck.log) |
| 004 | memcheck | 0 | 0 errors | 同上，包括warp sum | [日志](../../../probes/pro6000/logs-007/004-memcheck.log) |
| 005 | memcheck | 0 | 0 errors | 10样本；整tile cp.async | [日志](../../../probes/pro6000/logs-007/005-memcheck.log) |
| 005 | racecheck | 0 | 0 hazards，0 errors/0 warnings | 同上，commit/wait0后CTA consumer | [日志](../../../probes/pro6000/logs-007/005-racecheck.log) |
| 005 | synccheck | 0 | 0 errors | 同上 | [日志](../../../probes/pro6000/logs-007/005-synccheck.log) |
| 006 | memcheck | 0 | 0 errors | 23样本；单warp WMMA FP16+FP32 | [日志](../../../probes/pro6000/logs-007/006-memcheck.log) |
| 006 | synccheck | 0 | 0 errors | 同上，ldm16/固定layout | [日志](../../../probes/pro6000/logs-007/006-synccheck.log) |

全部11项均实际运行，没有待运行/超时项。进程wall时间1.866–2.973秒仅用于timeout核对，非kernel性能。

## 可复现命令与绑定
[串行执行器](../../../probes/pro6000/run_sanitizer_matrix.py)和[矩阵配置](../../../probes/pro6000/sanitizer-matrix.json)记录完整来源目录及预期源码/driver/builder哈希。执行器逐项读取原artifact，检查与本地历史manifest完全一致、源码sha等于manifest，并检查本地/远端源码、driver和原builder哈希一致。
[bindings.json](../../../probes/pro6000/logs-007/bindings.json)记录每个既有binary的完整路径和SHA256；源码/driver/builder/binary在该probe所有工具运行后再次校验未改变。binary哈希为本次补验绑定，不冒称历史日志已有该哈希。

每项实际形式（完整展开argv在results中）：
```sh
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=1 \
compute-sanitizer --tool <memcheck|racecheck|synccheck> \
  --error-exitcode 86 --target-processes application-only \
  /opt/sglang/bin/python -u <原probe目录>/run_<probe>.py run
```

外层实际调用：
```sh
R=/ssd1/zhennanc/pro6000-validation-007-20261124T105000Z
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- \
  python -u "$R/run_sanitizer_matrix.py" "$R/logs" "$R/matrix.json"
```
运行/收集退出码均0；外层runner串行完整结束。每工具真实退出码、summary、时间和binary/source hash见[results.json](../../../probes/pro6000/logs-007/results.json)。

## 证据及边界
- [前置环境](../../../probes/pro6000/logs-007/environment-before.log)、[后置环境/服务](../../../probes/pro6000/logs-007/environment-after.log)。
- [003 racecheck](../../../probes/pro6000/logs-007/003-racecheck.log)、[005 racecheck](../../../probes/pro6000/logs-007/005-racecheck.log)均明确0 warnings，不把warning当通过。
- 这是指定工具对既有固定样本的动态检查，不证明任意程序、尺寸、布局、竞争调度均安全；未跑initcheck，不引入性能、吞吐或bank conflict结论。
- 原002–006报告里的“未跑sanitizer”是当时认证状态；本次补验证据独立保留。主代理审核后已按矩阵补写002–006条目，旧报告保留“原轮未运行”的历史限定。
- 未修改原driver/builder/kernel或生产代码，不需要生产回退；仅增加补验脚本、配置、日志与报告。

各工具summary、results与bindings一致性、源码/driver/builder本地hash及历史artifact核对通过；5个KB条目已补写，新独立CPU-only快照原loader/lint复验exit0。详见[接入记录](../kb-integration.md)。下一唯一任务：确定008机制与验收范围；未启动008。
