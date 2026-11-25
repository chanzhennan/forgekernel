# 011：FP32 FMA 依赖链与独立链的 clock64 / SASS 读数

## 结论
原builder在SM120实际编译运行成功；192次调用（含warmup）、245760输出误差0。SASS每个计算loop均为16 FFMA + 4条反馈/控制指令，无LDL/STL。依赖链与4/16独立累加链的每round周期明显不同；这是含控制开销的probe事实，不是纯FFMA延迟或全SM峰值。

## 来源与实现
沿用[原SM100寄存器链条目](../../../hw_kb/cuda/sm100/reg_chain_latency_vs_issue.md)59–67/98–101行的单asm、`%%clock64`、`.pragma "nounroll"`及runtime-zero反馈方法。原完整probe未随release发布，因此本项是该骨架的独立scalar FP32实现，不是原B200探针逐字移植；未复制B200周期结论。

[reg_chain.cu](../../../probes/pro6000/reg_chain.cu)：一个CTA，32或128线程，每thread16个输入/输出；每round16个`fma.rn.f32`，分别使用1/4/16个累加器。运行时参数a=b=1，初值`i%16-8`，round后用x0位模式与runtime z=0相与并反馈到a，防止跨round自由提升/重排。最大结果65535，整数和FP32完全精确。所有16个结果写出，逐thread核对，不只看一个防优化checksum。

[driver](../../../probes/pro6000/run_reg_chain.py)：threads={32,128}、reps={256,1024,4096}、chains={0,1,4,16}，每条件1次warmup+7次测量，交替变体顺序。每warp lane0保存t1−t0；每launch取warp周期中位数，再对7launch取中位数和min/max。`cycles/round=(t1-t0)/reps`，每round含16FMA；没有跨SM时钟相减、没有kernel time→cycles推算。

## SASS核对与空计时
[原工具审计](../../../probes/pro6000/audit_reg_chain.py)直接调用原`parse_sass/opcode_histogram`和原`parse_probe_verdict(audit=True)`。

- 计算loop：16 FFMA、1 UIADD3、1 ISETP、1 LOP3反馈、1 BRA，共20静态指令。三变体FFMA数量相同，依赖图不同。
- 两clock读取之间另有一次性LDC.64、LDCU.64；所以短reps读数不能当稳态纯指令延迟。
- 开始是CS2UR、结束CS2R读取SR_CLOCKLO，loop回跳目标位于两次读取之间；0 LDL/STL，数值输出及反汇编均确认计算未消除。
- **空control原来写了无FMA loop，ptxas消掉该loop**；实际是两条相邻clock读取。它只测空timestamp读数，不是同构loop overhead，不可从计算结果中直接扣除。
- 空timestamp在32线程下4096设置为9cycles（7次均9），128线程下warp中位数85–89cycles；其他reps的原值见JSON。它不随reps增长，不能误标为每round开销。
- 这些是静态指令数；未运行NCU，不冒充动态executed instruction计数。独立累加器也保留round间共同反馈，不能称完全无依赖的全SM吞吐测量。

## 周期读数
reps=4096，单位cycles/round；中位数[min,max]是7次launch的warp中位数分布，不是置信区间。其它reps和每warp原值全部保留。

| 线程/CTA | 1链 | 4链 | 16链 |
|---|---|---|---|
| 32 | 76.1548 [76.1545,76.1558] | 31.1548 [31.1543,31.1560] | 30.1545 [30.1538,30.1555] |
| 128 | 76.3083 [76.3032,76.3284] | 31.3237 [31.3087,31.3262] | 30.3091 [30.3071,30.3303] |

除以16可以得到本probe含开销的摊销cycles/FMA，但不是去除控制开销的指令固有延迟。没有假设warp到SMSP映射，没有全SM饱和或实际算子加速结论。

## 时钟、环境与复现
GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`；同现有CUDA13/PyTorch2.14.1+cu130；单卡`CUDA_VISIBLE_DEVICES=0`，编译180秒/run60秒上限，显式设备buffer最大16416bytes（不含CUDA context）。
运行时独立host线程采样nvidia-smi clock，实际仅获得1个样本：SM2302MHz、memory12481MHz、util0%。probe序列很短，无法将此host样本严格绑定到任一GPU计时区间；仅记录环境，不换算ns、不声称时钟全程稳定。未使用结束idle时钟换算。

```sh
R=/ssd1/zhennanc/pro6000-validation-011-20261124T123000Z
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$R/build" python -u "$R/run_reg_chain.py"
```

通过kubectl exec在既有Pod/h3执行上述命令，原load_cuda_entry/flags `-O3 --use_fast_math -arch=sm_120 -lineinfo`，run加载同一so；compile=0/run=0/remote=0，阶段wall10.526s/1.866s不是kernel性能。前后0%/75467MiB/2302MHz，PID1及9639–9646均保留，没有kill/restart/服务修改、安装、提交、push或remote改动。

## 证据
- [执行日志](../../../probes/pro6000/logs-011/execution.log)、[数值与全部周期JSON](../../../probes/pro6000/logs-011/results.json)。
- [SASS](../../../probes/pro6000/logs-011/sass.log)、[原计数结果](../../../probes/pro6000/logs-011/sass-counts.json)、[parser审计](../../../probes/pro6000/logs-011/parser-audit.log)。
- [manifest](../../../probes/pro6000/logs-011/artifact.json)、[本地哈希](../../../probes/pro6000/logs-011/local-hashes.json)、[后置环境/远端哈希](../../../probes/pro6000/logs-011/environment-after.log)。

仅固定小整数输入正确性认证；未sanitizer、未测任意FP数值、未NCU动态计数。已按原模板限定收录[SM120 recipe](../../../hw_kb/cuda/sm120/reg_chain_latency_vs_issue.md)，原loader/lint独立CPU-only复验通过，详见[接入记录](../kb-integration.md)。下一唯一项：规划实际模型生成验收；不启动新机制probe。
