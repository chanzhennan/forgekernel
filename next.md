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
- 已完成：013实测256-bit全局访存(LDG/STG.*.256)原生指令生成、32B对齐边界与paired性能（16MiB/56MiB较2×128-bit快1.25x/1.55x），已收录SM120 KB。
- 已完成：014实测手写PTX `mma.sync.aligned.m16n8k16` (`f16`/`bf16`) + `ldmatrix.x4` 双向斜坡映射(150组tile误差0)、链距D周期与A-quad喂数SASS/周期；已限定收录SM120 KB，原loader/lint通过。
- 已完成：015实测SM120/120a编译边界（证实`tcgen05`/TMEM不被支持，`elect.sync`/`mbarrier`/`cp.async.bulk`/`CLC`原生支持）及运行期`elect.sync`、`mbarrier`等待编码周期与`cp.async.bulk` `.shared::cta` vs `.shared::cluster` SASS差异；已限定收录SM120 KB，原loader/lint通过。
- 已完成：016实测Shared Memory矩阵原子(`stmatrix.x4[.trans]`/`ldmatrix.x4[.trans]` -> `STSM.16.M[T]88.4`/`LDSM.16.M[T]88.4`) 24组双射与C-frag->stsm->ldsm.trans->mma链路(误差0)，以及SW128(4.56x/7.99x)、merge-face `LDS.128`(5.51x/7.22x)、SW64 `v4`写宽(3.41x/3.73x)周期与SASS统计；容器NCU硬件计数器探测确认为`ERR_NVGPUCTRPERM`；已限定收录SM120 KB，原loader/lint通过。
- 已完成：017实测编译器lowering三项事实：动态shared `uintptr_t`往返退化为9条`LD.E`而指针偏移/`__align__(1024)`恢复为0 `LD.E`+10 `LDS`(含`LDS.128`)且单跳快4.4cyc；LDG prologue钳位消除52个零写(首HMMA #59->#42)但越界M=64下因额外访存变慢(961->1434.5cyc)；条件选择掩码PTX `selp`最快(66.6/110.6cyc)，C++三元无分支生成16条`FSEL`(83.4/146.3cyc)，float乘加引入+20条FMA管道指令最慢(91.4/155.3cyc)；已限定收录SM120 KB，原loader/lint通过。
- 已完成：018实测四项机制（PDL `PREEXIT`/`ACQBULK`、Softmax交接段ILP/max/16B flags、RMEM运行期下标栈帧spill、BF16瞬态拓宽），以及方法学2条目（`gpu_probe_ladder`/`smem_traffic_triage`），均已收录SM120 KB并通过原loader/lint复验（精确25文件，lint 0）。
- 已完成：019实测TMA 2D/3D（`UTMALDG.2D`/`UTMASTG.2D`/`UTMALDG.3D`，box上限256确认；`.shared::cta` 0 CALL/STACK=0/915.6cyc vs `.shared::cluster` 1 CALL/STACK=8/1048.1cyc）、`mbarrier` Ring 4种形态（`S=3` running counter 消 `IMAD.HI`；`S=4` 较 `S=3` 快约20%–22%）与CLC动态队列（188 CTA启动并动态认领1860项，2048项精确1次，误差0）；已限定收录SM120 KB（5条目），原loader/lint复验通过（精确30文件，lint 0）。
- 已完成：020基于SM120 KB的端到端高性能算子验收（全4个kernel `STACK=0, 0 LDL/STL`）：(A) Fused BF16 RMSNorm 8组测试（含非16对齐尾部与2B偏移回退）误差0.0，`4096×4096` / `4096×8192` 较 PyTorch unfused 快 `18.62x / 36.24x`，较 `torch.F.rms_norm` 快 `1.340x / 1.393x`；(B) Tensor Core BF16 GEMM（`mma.sync.m16n8k16` + 3-stage `cp.async` + SW128 + `ldmatrix.x4`）3组小整数误差0.0、`4096×4096×2048` 达 `291.6 TFLOPS`（`76.7%` cuBLAS，`2048³` / `2048²×4096` 为 `209.6 / 223.8 TFLOPS`，`72.7% / 68.3%` cuBLAS）。
- 已完成：021切换至新授权 Pod `yanghanshuo-dev`（容器 `dev`，GPU0 UUID `GPU-2c5d213e-219e-a207-4cba-39179b84b601`）完成三目标编译矩阵与实测：确立 `-gencode=arch=compute_120a,code=sm_120a` 为 `setmaxnreg` 与 MXFP8/NVFP4 block-scaled 必需目标（`-arch=sm_120a` 降级 `.target sm_120` 失败），`tcgen05` 三目标全拒；FP8/MXFP8/NVFP4（`.scale_vec::4X`）、`setmaxnreg` 与 TMA `gather4` 27 项全部 `max_diff=0.0`，已收录 3 条目至 SM120 KB（精确 33 文件，原 loader/lint 0 issues）。
- 已完成：Op-01A 完成 SM120 256-bit CUDA JIT FP8 `gather_index_k_scale_prefix_into` 算子及 `1.03 GiB` KV Pool 冷 GDDR7 DRAM 轮换配对验收：与原 Triton 位级一致，有效窗口下（`seq_len=65536/131072`）冷 DRAM 真实带宽达 `1110–1114 / 1373–1377 GB/s`（占 `1.79 TB/s` 峰值 `62.0%–76.8%`），较原 Triton（`398–415 GB/s`）快 `2.79x / 3.31x`（详见 `docs/pro6000/operator-dev-log.md`）。
- 已完成：Op-01A 已提交到 `aiak_sglang` 分支 `ds-dev-community-v41-pro6000`（commit `da015422fe`）：新增 `kernels/jit/csrc/dsa/gather_index_k_cache.cuh`、`kernels/ops/attention/gather_index_k_cache.py` 与单测，`gather_index_k_scale_prefix_into` 接口不变、默认走 JIT（`SGLANG_DSA_JIT_GATHER_INDEX_K=0` 回退 Triton）；PRO 6000 镜像内单测 18 passed，框架入口 1 GiB 冷池实测 `seq_len=65536` `39.24 → 9.88 μs`、`131072` `81.95 → 23.39 μs`。
- 已完成：Op-01B-FP4（`DSATokenToKVPool.get_index_k_fp4`）已提交到 `aiak_sglang` 分支 `ds-dev-community-v41-pro6000`（commit `dc829a559c`）：新增 `kernels/jit/csrc/deepseek_v4/gather_fp4_index_k.cuh`、`kernels/ops/attention/dsv4/gather_fp4_index_k.py` 与单测，接口不变、默认走 SM120 256-bit JIT（`SGLANG_DSV4_JIT_GATHER_FP4_INDEX_K=0` 回退 PyTorch）；PRO 6000 镜像内单测 34 passed，1.06 GiB 冷池实测 `N=65536` `101.74 → 9.97 μs`（10.21x）、`N=131072` `205.42 → 14.60 μs`（14.07x，1256.9 GB/s）。
- 已完成：Op-01B-TopK（`topk_ragged_kernel` + 升序 Bitonic Sort + `k_slots` 查表 + `raw_indices` 单 CTA 融合）已提交到 `aiak_sglang` 分支 `ds-dev-community-v41-pro6000`（commit `afacdf4f33`）：保留原 `topk_transform_ragged_v2` 不变，新增 `topk_transform_ragged_fused_v2` 与 `plain_prefill_topk_fused`（`SGLANG_DSV4_FUSED_TOPK_POSTPROCESS=0` 回退）；新单测 61 passed、原 `test_topk_v2.py` 288 passed，ABBA 实测 `K=2048` 覆盖 `B=64..2048, L=4096..65536` 加速 `1.50x–7.46x`（单次节省 `52.9–116.2 μs`）。
- 已完成：Op-02A（SM120 CUDA JIT 寄存器常驻 `_hc_mix_reduce_sinkhorn`）已完成 PRO 6000 镜像实测，与 Op-01A / Op-01B-FP4 / Op-01B-TopK 共 4 个算子已压为 `aiak_sglang` 唯一线性 commit `73aac70f16`（`ahead 1`）；108 passed（84 新 + 24 既有 `test_mhc_kernels`），`REG=40, STACK=0, SHARED=0`，ABBA 实测 `M=1..8192, iters=20` 加速 `1.95x–2.97x`（`14.5 → 4.9–7.3 μs`）。
- 已完成：Op-02B（SM120 256-bit 零共享内存 `mhc_post` CUDA JIT，暂存于 `probes/pro6000/ops/wip-mhc-post/`，保持 `aiak_sglang` `ahead 1` 不变）在 `yanghanshuo-dev` 隔离副本完成全量验收：`test_mhc_post_jit.py` + `test_mhc_kernels.py` 共 **60 passed**（与 `mhc_post_tilelang` 逐 bit 相等），`REG=72, STACK=0, SHARED=0, LDG.256=5, STG.256=4, F2FP=32`；冷 DRAM 轮换 ABBA 实测 `H=5120, hc=4`：`N=64` `20.94 → 5.70 μs`（**3.67x**），`N=384..8192` 达 `1465–1490 GB/s`（`81.8%–83.1%` 物理峰值，较 `mhc_post_tilelang` 快 `1.004x–1.053x`）。
- 已完成：Op-02C（SM120 Split-D `fused_hc_boundary` + JIT `hc_mix_reduce_sinkhorn`，暂存于 `probes/pro6000/ops/wip-fused-hc-boundary/`，未改动 `aiak_sglang`）在 `yanghanshuo-dev` 完成精度与 ABBA 实测（`H=5120, hc=4, MIX=24, iters=20`）：`T=1..8192` 的 `h` 误差 `0.0`、`y` <=1 BF16 ULP、`pre/post/comb <= 3.64e-6`；全 `T` 区间加速显著：`T=64` `152.80→91.35 μs`（**1.67x** vs 分离 / **2.49x** vs 原版 fused）、`T=384` `151.27→91.46 μs`（**1.65x**）、`T=1024` `151.22→104.14 μs`（**1.45x**）、`T=4096` `519.06→386.53 μs`（**1.34x**）、`T=8192` `1114.21→798.50 μs`（**1.40x**）。
- 已完成：Op-03（FlashInfer `cutlass_fused_moe` 5-kernel Prologue 剖析与 SM120 融合原型实测，暂存于 `probes/pro6000/ops/wip-flashinfer-moe/`，未改动 `aiak_sglang` 及 `flashinfer`）在 `yanghanshuo-dev` 完成验证：30 组配置逐 bit 相等（`max_diff=0.0`）；端到端剖析证实 3 步 PrefixSum 仅占整次 MoE `0.3%–1.1%`（`T<=256` 已有单核 `fusedBuildExpertMaps`），`expandInputRows` 占大头（`T=4096` 为 `262 μs` 已打满 GDDR7 带宽）；合并 `global+computeStridesTma` + 256-bit `expandInputRows` 仅省 `3–6 μs`（1.01x–1.02x），而强融 `merge+expand` 因专家负载不均反慢（0.55x–0.98x），实测证伪后不建议改 FlashInfer。
- 已完成：Op-03B（FlashInfer `0.6.18` 真实 `fused_moe_120` 在线 JIT 编译与端到端负载均衡 5→3 融合实测，隔离副本 `/ssd1/zhennanc/pro6000-op03b-flashinfer-e2e`，补丁与日志归档于 `probes/pro6000/ops/wip-flashinfer-moe-e2e/`）：完成 `global+computeStridesTma` 与 `merge+1 CTA/row expandInputRows` 融合并真实编译加载 `fused_moe_120.so`；BF16/FP8/NVFP4 共 30 组端到端 `cutlass_fused_moe` 全部逐 bit 相等（`max_diff=0.0`），NVFP4 TMA-WS 路径真实从 5 核降至 3 核，ABBA 实测端到端变化 `-23 ~ +8 μs`（`0.991x–1.002x`，净收益 <0.25%）。
- 未完成：待 `aiak_sglang` 当前 CR `f11c012539` 合入后落地 Op-02B / Op-02C。
- 当前分支 `feat/pro6000-sm120`；已配置远端 `origin -> https://github.com/chanzhennan/forgekernel.git`（原上游保留为 `upstream`）；当前授权测试 Pod 为 `yanghanshuo-dev`（目录 `/ssd1/zhennanc`）。

## 下一项
待 `aiak_sglang` CR `f11c012539` 推送合入后，落地 Op-02C（SM120 Split-D `fused_hc_boundary` + JIT Sinkhorn）与 Op-02B（`mhc_post_jit`）。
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
| [014](docs/pro6000/benchmarks/014-mma-sync-hmma.md) | PTX `mma.sync.m16n8k16`(f16/bf16)+`ldmatrix.x4`双向斜坡、链距D与喂数SASS | PASS | PASS：150组tile/19200元素，误差0 | D=1观测29.8cyc；256T名义归一化D2/3约15.9cyc，非饱和证明；ldmatrix(80B)0 MOV 24.6/37.5cyc vs row-LDS 32 MOV 34.5/64.8cyc |
| [015](docs/pro6000/benchmarks/015-arch-boundary-sync.md) | SM120/120a指令边界(`tcgen05`拒绝、`elect`/`mbarrier`/`cp.async.bulk`/`CLC`支持)与等待周期 | PASS (`tcgen05` exit 255) | PASS：elect 5契约+parity+12组bulk gather(92160元素)，误差0 | ping-pong等待：无hint `try_wait` 119.6cyc vs `test_wait` 150.6cyc vs hint1000 168.2cyc；bulk `.shared::cta` 336条指令(0 CALL) vs `.shared::cluster` 736条 |
| [016](docs/pro6000/benchmarks/016-smem-atoms-swizzle.md) | `stmatrix.x4[.trans]`+`ldmatrix.x4[.trans]`双射、SW128/SW64与merge-face `LDS.128`周期及NCU探测 | PASS (NCU `ERR_NVGPUCTRPERM`) | PASS：24组双射+4组C-frag->stsm->ldsm.trans->mma(1024元素)+merge/SW64位级一致，误差0 | 128T/256T：STSM+LDSM SW128 224.7/256.3 vs 无swizzle 1024.3/2048.1(4.56x/7.99x)；merge `LDS.128` P=68(202.0/290.6) & chunkmap(185.9/283.5) vs P=64(1024.2/2047.6,5.51x/7.22x)；SW64 `v4` 70.3/128.7 vs `u32` 240.1/480.3(3.41x/3.73x) |
| [017](docs/pro6000/benchmarks/017-codegen-lowering-opts.md) | 动态shared `uintptr_t`退化`LD.E`修复、LDG prologue钳位vs零写、条件选择掩码4种形式 | PASS | PASS：23组测试，误差0 | 动态shared指针偏移/对齐消除全部9条`LD.E`(追逐38.01→33.61cyc/hop)；LDG钳位消除52个零写但越界M=64因额外访存变慢(961→1434.5cyc)；选择掩码PTX `selp` 66.6/110.6 vs C++三元83.4/146.3 vs float乘加91.4/155.3 |
| [018](docs/pro6000/benchmarks/018-pdl-ilp-rmem.md) | PDL(`PREEXIT`/`ACQBULK`)、Softmax交接段ILP/max/flags、RMEM运行期下标栈帧spill、BF16瞬态拓宽 | PASS | PASS：20项契约，overall_max_diff=3.24e-5 | PDL早触发B提前-129.9μs，16MiB paired快1.5%–1.8%；`fmaxf`(`FMNMX`)较三元快1.30x(324→249cyc)，16B flags `LDS.128`快15.0x(176.4→11.7cyc)；运行期表`STACK=48`(1638cyc)→游标/展开`STACK=0`(1301/1429cyc)；BF16上限溢出`STACK=184`(慢1.35x) |
| [019](docs/pro6000/benchmarks/019-tma-mbarrier-clc.md) | TMA 2D/3D(`UTMALDG`/`UTMASTG`/box上限256)、`mbarrier` Ring 4形态(`S=3/4`)与CLC动态队列(`2048`项) | PASS | PASS：28项契约，max_diff=0.0（首轮r1主上下文201失败已留档） | TMA 2D `.shared::cta` 0 CALL/STACK=0(915.6cyc) vs `.shared::cluster` 1 CALL/STACK=8(1048.1cyc, 慢1.145x)；Ring `S=3` running counter 消`IMAD.HI`，`S=4`快~20%–22%；CLC 188 CTA动态认领1860项无重无漏 |
| [020](docs/pro6000/benchmarks/020-op-e2e-acceptance.md) | 基于SM120 KB端到端算子验收：Fused BF16 RMSNorm & Tensor Core BF16 GEMM (`STACK=0`, 0 spill) | PASS | PASS：RMSNorm 8组误差0.0；GEMM 3组小整数0.0、3组随机rel_l2≤1.48e-4 | RMSNorm `4096×4096`/`4096×8192` 快 PyTorch unfused `18.62x/36.24x`、快 `F.rms_norm` `1.340x/1.393x`（`64×4096` host-bound）；GEMM `4096²×2048` 达 `291.6 TFLOPS`（`76.7%` cuBLAS），`2048³`/`2048²×4096` `209.6/223.8 TFLOPS`（`72.7%/68.3%` cuBLAS） |
| [021](docs/pro6000/benchmarks/021-fp8-fp4-ws-gather4.md) | FP8/MXFP8/NVFP4(`.scale_vec::4X`) `mma.sync`、`setmaxnreg` WS与TMA `gather4`三目标矩阵与实测（新Pod `yanghanshuo-dev`） | PASS（`-gencode=arch=compute_120a,code=sm_120a` 必需，`tcgen05` 三目标全拒） | PASS：27项契约（16 MMA + 8 WS + 3 gather4），误差0.0（r1/r2失败留档） | 4种MMA链距周期一致：128T `D=1/2/4` 约 `30.2/23.1/20.0` cyc/MMA，256T 约 `33.2/31.8/32.3` cyc/MMA；`gather4` `1309–1833` cyc |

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
