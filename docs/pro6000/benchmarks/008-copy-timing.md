# 008：按原 timing.py 测量 scalar copy vs aligned float4 copy

## 结论

原 builder 编译及原 `measure_paired` / `paired_performance` 性能链路实际运行通过。4Ki/256Ki float 的普通device窗口host-bound，不得由其比值判断kernel优劣；4Mi float当前热缓存环境中，scalar→float4 device耗时约12.335→8.241 μs，三次paired比值1.4963–1.4971x。不是DRAM峰值带宽，不推广通用最优；已审核限定收录至[独立paired观察小节](../../../hw_kb/cuda/sm120/vectorized_global_copy.md#independent-paired-timing-observation)，与002/007源码和安全覆盖分开。

## 实现、正确性及SASS

- [独立CUDA源码](../../../probes/pro6000/copy_timing.cu)：同一个PyTorch Tensor binding `copy(a,b,vector)`，输入输出预分配，计时调用内无分配/JIT/CPU列表传输；使用PyTorch当前stream。
- scalar每线程拷1 float；vector每线程拷float4，尾部0–3元素标量处理。两者256线程/block，grid按各自工作量选择；不是只替换单条指令的实验，减少线程/CTA数量也属于此实现差异。
- 源/目标均16B对齐、连续FP32、不同buffers；相同输入。计时包括双方相同的binding参数检查、launch及错误查询，不含额外device同步（同步由原timing管理）。
- [SASS](../../../probes/pro6000/logs-008/sass.log)：scalar函数只有 `LDG.E` / `STG.E`，没有自动生成128位访存；vector主体 `LDG.E.128` / `STG.E.128`，尾部有标量访存。cubin为sm_120。
- 固定seed=20261124；sizes `[1,3,4,5,31,32,33,255,256,257,4095,4096,4097]` ×两版本=26 cases，共26330元素；[-1024,1024]整数FP32，最大绝对误差0、非零点相对误差0，零点精确；finite及前后guard通过。
- 三个计时尺寸也在测量前后以 `torch.equal` 核对两输出与输入完全一致。小样本不代替性能测量；本轮新源码尚未sanitizer。
- [原parser审核](../../../probes/pro6000/logs-008/parser-audit.log) `parse_probe_verdict(audit=True)` passed/found/numeric=True，max_diff=0。

## 原工具口径与预算

直接复制未修改的 [timing.py](../../../src/forgekernel/card_template/eval/timing.py) 和 [builder](../../../src/forgekernel/card_template/eval/leaderboard.py)。原调用示例参见 [paired timing测试](../../../tests/test_template_paired_timing.py) `test_a_faster_kernel_reads_above_one`。

- `measure_paired(vector, scalar)` 使用全部原默认值：burn-in=4秒（vector，每round20调用），warmup20，e2e50次，device50 calls×5 windows，host enqueue50次；顺序scalar/vector/vector/scalar（ABBA）。
- 原 `_mirrored` 将每侧两次device中位值取均值；e2e保留第一次窗口的中位数；完整两次device读数保留，未声称它们是原始单次kernel samples。
- 每尺寸重复3次paired，三尺寸共9次。每侧每paired `(20+50 +20+50*5 +20+50)*2=820` 次。scalar共7380次，vector共10974540次（含实际burn-in rounds×20）；另26次小样本+6次大尺寸预验证，总copy kernel调用10981952次。不是手工固定burn-in次数，实际rounds在原paired结果中。
- 计时stage包含36秒burn-in，整个run进程实测38.158秒，限时90秒；编译41.512秒，限时180秒。compile/run/remote/kubectl均exit0，无超时。
- 使用原 `paired_performance(...,e2e_key="copy_median_ms",ndigits=8)` 防止微秒级数值过度舍入。函数未改写。
- 原 `HOST_BOUND_RATIO_WARN=0.5`（timing.py中的原常量）。任一侧ratio>=0.5即不将device读数解释为纯kernel性能。本轮未测graph，不混用窗口；已阅读原 `time_device_graph`，其注释也不允许用graph代替student gate读数。

## 测量结果

单位μs；每格为3次独立paired结果的中位值 `[min,max]`，由原工具输出计算，不是置信区间。完整每次ABBA读数与host比例见JSON。

| float数 | scalar e2e | float4 e2e | scalar device | float4 device | scalar/float4 host_bound_ratio范围 | device判断 |
|---|---|---|---|---|---|---|
| 4096 | 8.704 [8.608,8.720] | 8.592 [8.480,8.608] | 2.26784 [2.26272,2.26880] | 2.28224 [2.28064,2.29120] | 0.949–0.955 / 0.951–0.955 | 两侧host-bound，不判kernel收益 |
| 262144 | 8.656 [8.576,8.672] | 8.560 [8.544,8.608] | 2.33952 [2.33216,2.34912] | 2.34720 [2.34368,2.35424] | 0.947–0.951 / 0.943–0.954 | 两侧host-bound，不判kernel收益 |
| 4194304 | 14.288 [13.968,14.496] | 8.912 [8.832,8.960] | 12.33536 [12.33248,12.33600] | 8.24128 [8.24000,8.24192] | 0.179–0.190 / 0.274–0.277 | 原阈值检查通过；同窗口比值1.4963–1.4971x |

小尺寸e2e差异是包含host的调用延迟读数，不能据此认为128bit访存更快。4Mi float每tensor16MiB，输入+两输出48MiB，小于之前报告的128MB L2；同指针反复访问、没有flush/rotating。数据是热缓存工作负载，不是流式DRAM带宽，没有报告GB/s或峰值。

## 环境、复现与证据

GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`，同前CUDA13/PyTorch2.14.1+cu130。用户授权的sleep服务驻留，前后显存75467MiB、util0%；SM时钟2302→2295MHz，显存时钟12481MHz，温度33→36°C。没有锁频；只采样前后，不声称测量期间无负载干扰。PID1和9639–9646均保留，无kill/restart/服务修改。

`CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`；显式计时buffers峰值48MiB，远低于128MiB预算。Torch allocator保留内存/context开销不算这三个buffers；未实测进程总显存峰值。CPU创建随机输入后传GPU在计时外。

```sh
R=/ssd1/zhennanc/pro6000-validation-008-20261124T110000Z
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- bash -c \
  'export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$1/build"; python -u "$1/run_copy_timing.py"; rc=$?; echo REMOTE_EXIT=$rc; exit "$rc"' bash "$R"
```

独立目录预先同步[driver](../../../probes/pro6000/run_copy_timing.py)、CUDA源码、原builder和timing。driver分进程执行compile/run，run只加载同一已有so；日志使用exclusive create，复测需新目录。超时仅结束自建probe进程组。

- [完整执行日志](../../../probes/pro6000/logs-008/execution.log)、[JSON原paired/performance结果](../../../probes/pro6000/logs-008/results.json)、[manifest及binary哈希](../../../probes/pro6000/logs-008/artifact.json)。
- [前置环境](../../../probes/pro6000/logs-008/environment-before.log)、[后置环境/远端哈希/cubin](../../../probes/pro6000/logs-008/environment-after.log)、[本地哈希](../../../probes/pro6000/logs-008/local-hashes.log)。
- 原timing SHA256 `7496d5996f0c5cdb5a4afc2fe8e33a61f4d101df5ad4c2d82ed71cc9e56bd4a5`，原builder `f4ba6921a1568f8af7dacc6980802a5ff8760ade9575beb8cfd775943598d228`，本远端一致。

## 下一项与回退

主代理审核后限定收录为现有vectorized_global_copy条目的独立测量观察；原002/007认证与008未sanitizer源码不混同。原paired结果/源码与工具hash核对通过，新独立CPU-only快照原loader/lint通过，见[接入记录](../kb-integration.md)。未修改原probe源码/工具或生产代码，可继续使用scalar路径；无安装、删除、提交。下一唯一项为确定009机制和验收范围，未启动009。
