# PRO 6000 / SM120 进度

目标：补齐可用于算子生成的 SM120 硬件知识库，保留现有 SM100 内容。

## 当前
- 已完成：仓库知识库结构与 Pod 环境的只读摸底；建立进度文档。
- 已完成：001 原 builder SM120 编译、launch/readback 正确性验证；无性能结论。
- 已完成：002 float4 对齐路径、非对齐回退和尾部正确性；SASS确认128位访存。
- 已完成：002 收录 CUDA SM120 KB；原加载路径检查与 lint 通过（CPU-only，非完整生成运行）。
- 已完成：003共享内存两布局/块内同步正确性及KB收录；原加载/lint复验通过，无性能主张。
- 已完成：004 warp shuffle/全mask尾部规约正确性及KB收录，原加载/lint复验通过；无性能主张。
- 已完成：005 cp.async 16B整tile commit/wait+CTA consumer正确性及KB收录，原加载/lint复验通过；无性能主张。
- 已完成：006公共WMMA FP16+FP32正确性及KB收录，原加载/lint通过；首次引用格式lint失败已留档，无性能主张。
- 已完成：007的11项sanitizer均exit0、零错误/零hazard，已按实际工具覆盖补写5个KB；原加载/lint复验通过。
- 已完成：008原paired timing实测；4Ki/256Ki host-bound不判kernel收益，4Mi热缓存copy约1.497x；非DRAM带宽，已限定收录为独立测量观察，原加载/lint通过。
- 009曾复现CUDA stub回落SM100a；010仅为CUDA/SM120新stub加目标flag，23项回归和真实API离线集成/原lint通过，历史失败保留。
- 已完成：011限定寄存器链条目收录，原loader/lint复验通过；含控制周期不作纯FMA延迟。
- 已完成：012实测MUFU.EX2、F2FP、HFMA2(bf16x2)与fma.f32x2(SM120拆为2×FFMA)周期/重叠/SASS及位级pack，已收录SM120 KB并通过原loader/lint复验。
- 已完成：013实测256-bit全局访存(LDG/STG.*.256)原生指令生成、32B对齐边界与paired性能（16MiB/56MiB较2×128-bit快1.25x/1.55x）；待收录SM120 KB。
- 未完成：实际模型生成验收；本次配置通过不等于生成成功。
- 当前分支 `feat/pro6000-sm120`；已配置远端 `origin -> https://github.com/chanzhennan/forgekernel.git`（原上游保留为 `upstream`）；既有服务保留。

## 下一项
收录013 (256-bit全局访存) 至SM120 KB，并继续执行014 (mma.sync.aligned.m16n8k16 + ldmatrix.x4寄存器喂数周期与SASS计数) 及015 (SM100专有指令支持边界探针)。
用户已确认服务 sleep、允许测试；绝不 kill/restart/修改服务。008单卡计时阶段限90秒、显式buffers≤128MiB，实际48MiB；编译限180秒。
已查到 probe 结构示例、CUDA builder 和计时工具；builder 默认 SM100a，SM120 须显式指定目标。
官方网页获取失败，硬件能力原文核验待完成。

## 验证摘要
按 ForgeKernel 原有 probe、计时及 KB 认证规则测试和写入，不另建验收口径。
每完成一项仅新增或更新一行；细节放独立记录，失败也记录。

| ID / 详情 | 验证内容 | 编译 | 正确性 | 性能结论 |
|---|---|---|---|---|
| [001](docs/pro6000/benchmarks/001-cuda-smoke.md) | 原 builder SM120 copy；首轮驱动错误已修复并留档 | PASS | PASS：7 样本/5920 元素，误差 0 | 不测性能 |
| [002](docs/pro6000/benchmarks/002-vector-copy.md) | float4/对齐回退/尾部；SASS含128位LDG/STG | PASS | PASS：304样本/265936元素，误差0 | 不测性能 |
| [003](docs/pro6000/benchmarks/003-shared-exchange.md) | shared两布局/三置换/partial block；STS/BAR/LDS保留 | PASS | PASS：132样本/100878元素，误差0 | 不测性能 |
| [004](docs/pro6000/benchmarks/004-warp-shuffle.md) | 全mask+zero padding shuffle/warp sum；SHFL保留 | PASS | PASS：66样本，50439输入/34161输出，误差0 | 不测性能 |
| [005](docs/pro6000/benchmarks/005-cp-async.md) | cp.async16B/commit/wait0/CTA consumer；LDGSTS/DEPBAR/BAR保留 | PASS | PASS：10样本/31744元素，误差0 | 不测性能 |
| [006](docs/pro6000/benchmarks/006-wmma-fp16.md) | 公共WMMA FP16+FP32；HMMA.16816.F32保留 | PASS | PASS：23样本/5888输出，误差0 | 不测性能 |
| [007](docs/pro6000/benchmarks/007-sanitizer.md) | 002–006指定memcheck/racecheck/synccheck矩阵 | 复用既有产物 | PASS：11/11，工具exit0，零错误/零hazard | 不测性能 |
| [008](docs/pro6000/benchmarks/008-copy-timing.md) | 原paired timing：scalar vs float4，3尺寸×3重复 | PASS | PASS：26小case+大尺寸前后exact | 4Mi device 12.335→8.241μs；小尺寸host-bound，非DRAM结论 |

| [011](docs/pro6000/benchmarks/011-register-chain.md) | 单asm clock64：1/4/16 FMA链，loop16 FFMA+4控制，无spill | PASS | PASS：192调用/245760输出，误差0 | 32线程4096轮：76.155/31.155/30.155cycles/round；含控制，非纯指令延迟 |
| [012](docs/pro6000/benchmarks/012-mufu-f2fp.md) | MUFU.EX2/F2FP/HFMA2/f32x2(拆为2×FFMA)周期、重叠与SASS计数 | PASS | PASS：240调用/737280元素(max_diff 5.96e-8)+8组pack位精确 | 1/2w/SMSP MUFU 156.3/281.1、F2FP 43.3/66.0、HFMA2 42.0/70.0、f32x2 53.0/88.0；MUFU+F2FP重叠1.00/1.03 |
| [013](docs/pro6000/benchmarks/013-gmem-256bit.md) | 256-bit全局访存(PTX v8.b32/alignas32/ulonglong4_32a) vs 2×128-bit；SASS原生.256 | PASS | PASS：114对齐+28非对齐共206371元素，误差0 | 同32B/thread归属paired：16MiB/tensor 10.28→8.21μs(1.25x)，56MiB/tensor 28.74→18.48μs(1.55x) |

## 配置集成（非 microbenchmark）
- [009](docs/pro6000/009-task-pipeline.md)：历史CPU配置验收 **FAIL**，证据保留。
- [010](docs/pro6000/010-sm120-target-fix.md)：SM120目标窄修复，真实API/23项回归/原lint **PASS**；未实际调用模型或GPU。

## 详细资料
- [分阶段计划与更新规则](docs/pro6000/plan.md)
- [环境观测与待验项](docs/pro6000/environment.md)
- [验证记录索引](docs/pro6000/validation-log.md)
- [单项验证模板](docs/pro6000/benchmark-template.md)
- [现有 probe 骨架与构建/计时工具](docs/pro6000/probe-scaffold.md)
- [SM120 KB 索引](hw_kb/cuda/sm120/index.md) · [加载与 lint 记录](docs/pro6000/kb-integration.md)
