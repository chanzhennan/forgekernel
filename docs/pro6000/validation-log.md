# Microbenchmark 验证索引

[进度看板](../../next.md) · [单项模板](benchmark-template.md)

001–008、011–021 已运行；001–007无性能主张，008仅限定热缓存paired观察；007的11项sanitizer覆盖已补入对应条目；002–006、008、011–019、021 及方法学2条目均已收录 SM120 KB，精确33文件原loader/lint通过；020为基于SM120 KB的端到端算子验收（算子实现不写入硬件机制KB）。每项独立记录，本页只保留摘要；[加载与 lint 验证](kb-integration.md)为 CPU-only 检查，不是完整算子生成验收。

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
| [012 MUFU/F2FP/FMA2](benchmarks/012-mufu-f2fp.md) | MUFU.EX2、F2FP、HFMA2(bf16x2)、fma.f32x2(拆为2×FFMA)周期/重叠/SASS | PASS | PASS：240调用/737280元素(max_diff 5.96e-8)+8组pack位精确 | 1/2w/SMSP MUFU 156.3/281.1、F2FP 43.3/66.0、HFMA2 42.0/70.0、f32x2 53.0/88.0；MUFU+F2FP重叠1.00/1.03 | [已收录 CUDA SM120](../../hw_kb/cuda/sm120/mufu_f2fp_ffma2_issue_overlap.md)，原loader/lint通过 |
| [013 GMEM 256-bit](benchmarks/013-gmem-256bit.md) | 256-bit全局访存(PTX v8.b32/alignas32/ulonglong4_32a) vs 2×128-bit；SASS原生.256 | PASS | PASS：114对齐+28非对齐共206371元素，max_diff=0 | 同32B/thread归属paired：16MiB/tensor 10.28→8.21μs(1.25x)，56MiB/tensor 28.74→18.48μs(1.55x) | [已收录 CUDA SM120](../../hw_kb/cuda/sm120/gmem_256bit_ldg_stg.md)，原loader/lint通过 |
| [014 mma.sync+ldmatrix](benchmarks/014-mma-sync-hmma.md) | mma.sync.m16n8k16(f16/bf16)+ldmatrix.x4双向斜坡、链距D周期与喂数路径SASS | PASS | PASS：150组tile/19200元素，max_diff=0 | D=1观测29.8cyc；256T名义归一化D2/3约15.9cyc，非饱和证明；ldmatrix(80B)0 MOV 24.6/37.5cyc vs row-LDS 32 MOV 34.5/64.8cyc | 已限定收录SM120 KB，原loader/lint通过 |
| [015 arch boundary & sync](benchmarks/015-arch-boundary-sync.md) | SM120/120a指令边界(`tcgen05`拒绝、`elect`/`mbarrier`/`cp.async.bulk`/`CLC`支持)、等待编码周期与bulk SASS | PASS（`tcgen05`在sm_120/120a编译拒绝exit 255） | PASS：elect 5契约+parity+12组bulk gather(92160元素)，max_diff=0 | ping-pong等待：无hint `try_wait` 119.55cyc最快 vs `test_wait` 150.61cyc vs hint1000 168.16cyc；bulk `.shared::cta` 336条指令(0 CALL) vs `.shared::cluster` 736条(16 CALL) | 已限定收录SM120 KB，原loader/lint通过 |
| [016 smem atoms & swizzle](benchmarks/016-smem-atoms-swizzle.md) | `stmatrix.x4[.trans]`+`ldmatrix.x4[.trans]`双射、SW128/SW64与merge-face `LDS.128`周期及NCU权限探测 | PASS（NCU计数器权限返回 `ERR_NVGPUCTRPERM`） | PASS：24组双射+4组C-frag->stsm->ldsm.trans->mma(1024元素)+merge/SW64位级一致，max_diff=0 | 128T/256T周期：STSM+LDSM SW128 224.7/256.3 vs 无swizzle 1024.3/2048.1(**4.56x/7.99x**)；merge `LDS.128` P=68(202.0/290.6) & chunkmap(185.9/283.5) vs P=64(1024.2/2047.6,**5.51x/7.22x**)；SW64 `v4` 70.3/128.7 vs `u32` 240.1/480.3(**3.41x/3.73x**) | 已限定收录SM120 KB，原loader/lint通过 |
| [017 codegen lowering](benchmarks/017-codegen-lowering-opts.md) | 动态shared `uintptr_t`退化`LD.E`修复、LDG prologue钳位vs零写、条件选择掩码4种形式 | PASS | PASS：23组测试，max_diff=0.0 | 动态shared指针偏移/对齐消除全部9条`LD.E`（指针追逐38.01→33.61cyc/hop）；LDG钳位消除52个零写但越界M=64下因额外访存变慢(961→1434.5cyc)；选择掩码PTX `selp` 66.6/110.6cyc vs C++三元83.4/146.3 vs float乘加91.4/155.3 | 已限定收录SM120 KB，原loader/lint通过 |
| [018 PDL/ILP/RMEM](benchmarks/018-pdl-ilp-rmem.md) | PDL(`PREEXIT`/`ACQBULK`)跨kernel发射、Softmax段ILP与`bar.arrive`透明性、RMEM运行期下标栈帧spill、BF16瞬态拓宽合并/外提 | PASS | PASS：20项契约，overall_max_diff=3.24e-5（PDL/handoff/flags/local/bf16均为0.0） | PDL早触发B提前-129.9μs，16MiB paired快1.5%–1.8%；Softmax `fmaxf`(`FMNMX`)较三元快1.30x(324→249cyc)，16B flags `LDS.128`较`LDS.U8`快15.0x(176.4→11.7cyc)；RMEM运行期表`STACK=48`(1638cyc)→游标/展开`STACK=0`(1301/1429cyc)；BF16拓宽上限溢出`STACK=184`(慢1.35x) | 已限定收录SM120 KB（4条目），原loader/lint通过 |
| [019 TMA/Ring/CLC](benchmarks/019-tma-mbarrier-clc.md) | TMA 2D/3D(`UTMALDG`/`UTMASTG`/box上限256/scope陷阱)、`mbarrier` Ring 4形态(`S=3/4`)与CLC动态队列(`2048`项) | PASS | PASS：28项契约，max_diff=0.0（首轮r1主上下文201失败已留档） | TMA 2D `.shared::cta` 0 CALL/STACK=0(915.6cyc) vs `.shared::cluster` 1 CALL/STACK=8(1048.1cyc, 慢1.145x)；Ring `S=3` running counter 消`IMAD.HI`，`S=4`较`S=3`快~20%–22%；CLC 188 CTA启动动态认领1860项无重无漏 | 已限定收录SM120 KB（5条目），原loader/lint通过 |
| [020 E2E Operators](benchmarks/020-op-e2e-acceptance.md) | 基于SM120 KB端到端验收：Fused BF16 RMSNorm (256-bit+F2FP+shuffle) & Tensor Core BF16 GEMM (`mma.sync`+3-stage `cp.async`+SW128+`ldmatrix.x4`) | PASS（4 kernel均`STACK=0`, 0 spill） | PASS：RMSNorm 8组误差0.0；GEMM 3组小整数0.0、3组随机rel_l2≤1.48e-4 | RMSNorm `4096×4096`/`4096×8192` 快 PyTorch unfused `18.62x/36.24x`、快 `F.rms_norm` `1.340x/1.393x`（`64×4096` host-bound）；GEMM `4096²×2048` 达 `291.6 TFLOPS`（`76.7%` cuBLAS），`2048³`/`2048²×4096` `209.6/223.8 TFLOPS`（`72.7%/68.3%` cuBLAS） | 否（算子级验收，不写入机制KB） |
| [021 FP8/FP4/WS/gather4](benchmarks/021-fp8-fp4-ws-gather4.md) | FP8/MXFP8/NVFP4(`.scale_vec::4X`) `mma.sync`、`setmaxnreg` WS与TMA `gather4`三目标编译矩阵与实测（新Pod `yanghanshuo-dev`） | PASS（`-gencode=arch=compute_120a,code=sm_120a` 必需，`tcgen05` 三目标全拒） | PASS：27项契约，max_diff=0.0（r1/r2失败留档） | 4种MMA链距周期一致：128T `D=1/2/4` 约 `30.2/23.1/20.0` cyc/MMA，256T 约 `33.2/31.8/32.3` cyc/MMA；`gather4` `1309–1833` cyc | 已限定收录SM120 KB（3条目），原loader/lint通过（精确33文件） |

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
