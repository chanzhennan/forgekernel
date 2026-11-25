# Microbenchmark 验证索引

[进度看板](../../next.md) · [单项模板](benchmark-template.md)

001–008、011–013 已运行；001–007无性能主张，008仅限定热缓存paired观察；007的11项sanitizer覆盖已补入对应条目；002/003/004/005/006/011 已收录 SM120 KB，原加载/lint复验通过。012–013已实测待收录入库。每项独立记录，本页只保留摘要；[加载与 lint 验证](kb-integration.md)为 CPU-only 检查，不是完整算子生成验收。

| ID / 记录 | 机制 / 假设 | 编译 | 正确性 | 性能结论 | KB 收录 |
|---|---|---|---|---|---|
| [001 CUDA smoke](benchmarks/001-cuda-smoke.md) | 原 builder SM120 标量 copy；7固定样本/5920元素 | PASS（首轮驱动失败已保留，修复复测通过） | PASS，max_diff=0.0，guard/finite通过 | 不测性能 | 否 |
| [002 vector copy](benchmarks/002-vector-copy.md) | float4对齐路径/标量回退/尾部，SASS有128位访存 | PASS | PASS：304样本/265936元素，max_diff=0 | 不测性能 | [已收录 CUDA SM120](../../hw_kb/cuda/sm120/vectorized_global_copy.md)，原加载/lint检查通过 |
| [003 shared exchange](benchmarks/003-shared-exchange.md) | 两种shared布局、三种跨线程置换、partial block无条件barrier；SASS有STS/BAR/LDS | PASS | PASS：132样本/100878元素，误差0 | 不测性能 | [已收录 CUDA SM120](../../hw_kb/cuda/sm120/shared_exchange_barrier.md)，原加载/lint检查通过 |
| [004 warp shuffle](benchmarks/004-warp-shuffle.md) | 全mask+zero padding传值/warp sum，SASS有SHFL | PASS | PASS：66样本，50439输入/34161输出，max_abs/max_rel=0 | 不测性能 | [已收录 CUDA SM120](../../hw_kb/cuda/sm120/warp_shuffle_full_mask.md)，原加载/lint检查通过 |
| [005 cp.async](benchmarks/005-cp-async.md) | 16B整tile cp.async commit/wait0+CTA consumer，SASS有LDGSTS/DEPBAR/BAR | PASS | PASS：10样本/31744元素，max_abs/max_rel=0 | 不测性能 | [已收录 CUDA SM120](../../hw_kb/cuda/sm120/cp_async_full_tile.md)，原加载/lint检查通过 |
| [006 WMMA FP16](benchmarks/006-wmma-fp16.md) | 公共WMMA m16n16k16 FP16+FP32，SASS有HMMA.16816.F32 | PASS | PASS：23样本/5888输出，max_abs/max_rel=0 | 不测性能 | [已收录 CUDA SM120](../../hw_kb/cuda/sm120/wmma_fp16_fp32.md)，原加载/lint复验通过 |
| [007 sanitizer](benchmarks/007-sanitizer.md) | 002–006既有产物11项串行memcheck/racecheck/synccheck | 不重新编译 | PASS：11/11工具exit0、零错误/零hazard，原probe误差0 | 不测性能 | 已按真实工具矩阵补写002–006条目，原加载/lint通过 |
| [008 copy timing](benchmarks/008-copy-timing.md) | 原paired timing+paired_performance，3尺寸×3重复 | PASS | PASS：26小case26330元素，3大尺寸前后exact | 4Mi热缓存device12.335→8.241μs约1.497x；4Ki/256Ki host-bound不判kernel收益 | [已限定收录独立观察](../../hw_kb/cuda/sm120/vectorized_global_copy.md#independent-paired-timing-observation)，008新源码未sanitizer |

| [011 register chain](benchmarks/011-register-chain.md) | 原clock64骨架+原SASS histogram，scalar FMA链距对照 | PASS | PASS：192调用/245760输出，误差0 | 32线程4096轮1/4/16链为76.155/31.155/30.155cycles/round；含控制开销、非纯延迟/峰值 | [已限定收录](../../hw_kb/cuda/sm120/reg_chain_latency_vs_issue.md)，原loader/lint通过 |
| [012 MUFU/F2FP/FMA2](benchmarks/012-mufu-f2fp.md) | MUFU.EX2、F2FP、HFMA2(bf16x2)、fma.f32x2(拆为2×FFMA)周期/重叠/SASS | PASS | PASS：240调用/737280元素(max_diff 5.96e-8)+8组pack位精确 | 1/2w/SMSP MUFU 156.3/281.1、F2FP 43.3/66.0、HFMA2 42.0/70.0、f32x2 53.0/88.0；MUFU+F2FP重叠1.00/1.03 | 待主代理审核收录 |
| [013 GMEM 256-bit](benchmarks/013-gmem-256bit.md) | 256-bit全局访存(PTX v8.b32/alignas32/ulonglong4_32a) vs 2×128-bit；SASS原生.256 | PASS | PASS：114对齐+28非对齐共206371元素，max_diff=0 | 同32B/thread归属paired：16MiB/tensor 10.28→8.21μs(1.25x)，56MiB/tensor 28.74→18.48μs(1.55x) | 待主代理审核收录 |

## 配置集成检查（非 microbenchmark 认证）

| ID | 检查 | 状态 | 边界 |
|---|---|---|---|
| [009](009-task-pipeline.md) | task cuda/sm120→stub/config/prompt→原builder flags | 历史 **FAIL**：回落sm100a；010已修，保留原证据 | CPU-only，原9项测试未覆盖缺口 |
| [010](010-sm120-target-fix.md) | 仅SM120 CUDA初始stub显式目标，builder/export一致 | **PASS**：真实API配置集成、23项回归、原loader/lint零问题 | CPU-only；未模型生成/GPU，SM100/其他arch/DSL原行为保留 |

## 状态规则

- `NOT_RUN`：未执行；`PASS`：满足预先定义的验收条件。
- `FAIL`：已执行但未达到验收条件；`BLOCKED`：因环境/权限等无法继续，必须写具体原因。
- 编译、正确性分别标状态；性能写实际对照结论（更快/相当/更慢/待验），不能用编译成功代替。
- FAIL 不等于硬件不支持；先区分实现、编译器、运行环境和硬件限制。
- 每次复测保留版本、命令、输入与结果，禁止把失败历史直接覆盖掉。
- 通过验证不等于自动收录 KB；收录需满足对应语言/架构的认证规则。
