# CUDA SM120 知识库接入

## 结果

已审核的002–006收录为 [vectorized_global_copy](../../hw_kb/cuda/sm120/vectorized_global_copy.md)、[shared_exchange_barrier](../../hw_kb/cuda/sm120/shared_exchange_barrier.md)、[warp_shuffle_full_mask](../../hw_kb/cuda/sm120/warp_shuffle_full_mask.md)、[cp_async_full_tile](../../hw_kb/cuda/sm120/cp_async_full_tile.md)、[wmma_fp16_fp32](../../hw_kb/cuda/sm120/wmma_fp16_fp32.md)，[索引](../../hw_kb/cuda/sm120/index.md)按症状查找，仅有这五项。无新增未认证机制，不引用其他架构测量。保留 SM100 和所有既有改动，不提交。

原 `lint_kb_dir`：0 issues；原 CUDA 语言/架构选择及 `kb_read_dir`：通过。验证为 CPU-only 函数级检查，**不是完整 `forge loop`、prompt全链路或算子生成验收**。本次未运行GPU kernel、未动既有服务。

## 原代码检查

[检查脚本](../../probes/pro6000/check_kb_integration.py)直接导入仓库原实现，不抽取/重写 loader：

- `lang_mode.kb_root_name("cuda-sol")` 返回 `hw_kb/cuda`。
- `_resolve_kb_arch(None, {"loop":{"kb_arch":"sm120"}})` 返回 `sm120`。
- `_kb_arch_problem` 接受新CUDA树；拒绝不存在的CuTe DSL SM120树。
- `kb_read_dir(ctx)` 精确返回 `hw_kb/cuda/sm120`；当前精确条目集合为 `cp_async_full_tile.md`、`index.md`、`shared_exchange_barrier.md`、`vectorized_global_copy.md`、`warp_shuffle_full_mask.md`、`wmma_fp16_fp32.md`，SM100专属条目不在选定树内。
- `lint_kb_dir(selected)` 返回空列表。

本机 Python3.10 不满足项目>=3.11要求；使用 Pod 已有 Python3.12.15，不安装包。

## 执行与证据

独立远端快照 `/ssd1/zhennanc/pro6000-kb-integration-20261124`；创建前 `test ! -e`。
从本地同步 `src/`、`hw_kb/`（含旧树用于隔离检查），后补齐 `skills/` 和 `pyproject.toml`；没有覆盖既有远端仓库。

```sh
# 在本地仓库根目录，前置 tar 同步退出码均为0。
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec -i \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python - /ssd1/zhennanc/pro6000-kb-integration-20261124 \
  < probes/pro6000/check_kb_integration.py
```

- 首轮 exit=1：[原始日志](integration-logs/cpu-check.log)。隔离快照缺少根目录 `skills/`，导入 `forgekernel.skills.sass_census` 失败，检查尚未执行。
- 排查时 `ls` 缺失路径 exit=2；阅读原 `src/forgekernel/skills/__init__.py` 确认包从根 `skills/` 动态加载；补齐快照依赖，未更改源码。
- 第二轮 exit=0：[完整日志](integration-logs/cpu-check-r2.log)。原模块正常导入、上述断言及lint全部通过。
- 未运行 GPU；未安装、删除、提交、修改服务；没有后台job。

## 003收录后的独立复验

检查脚本将旧的两文件断言更新为当前精确三文件集合；原loader/lint实现未修改。
新建远端快照 `/ssd1/zhennanc/pro6000-kb-integration-003-20261124`（先 `test ! -e`），一次同步 `src hw_kb skills pyproject.toml probes/pro6000/check_kb_integration.py`，未覆盖旧快照或任何旧日志。

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-003-20261124
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

创建/同步/检查组合命令启用 `set -euo pipefail`，最终exit=0。[003复验日志](integration-logs/cpu-check-003.log)显示Python3.12.15、原CUDA root/config/kb_read_dir全部PASS、精确3文件、SM100条目不串入、缺失DSL树被拒绝、lint 0 issues。没有GPU运行、完整loop或生成验收；后台job已收集。

## 004收录后的独立复验

检查脚本预期集合更新为当前精确四文件；原loader/lint未改。新建 `/ssd1/zhennanc/pro6000-kb-integration-004-20261124`，先验证不存在，再同步源码/知识库/skills/元数据及检查脚本，旧证据不覆盖。

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-004-20261124
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

组合命令 `set -euo pipefail`，创建/同步/CPU-only检查最终exit0；[004复验日志](integration-logs/cpu-check-004.log)：原语言/架构/读取路径正确，精确4文件、SM100不串入、缺失DSL树拒绝、lint0。后台job已收集，无GPU执行/服务修改/安装/删除/提交。

## 005收录后的独立复验

检查脚本预期集合为精确五文件；原loader/lint未改。新建 `/ssd1/zhennanc/pro6000-kb-integration-005-20261124`，先 `test ! -e`，同步 `src hw_kb skills pyproject.toml probes/pro6000/check_kb_integration.py`，旧快照和日志保留。

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-005-20261124
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

创建/同步/检查组合命令启用 `set -euo pipefail`，最终exit0。[005日志](integration-logs/cpu-check-005.log)：Python3.12.15，原路径选择正确、精确5文件、SM100不串入、缺失DSL树被拒绝、lint0。CPU-only，无GPU、完整loop或生成验收；后台job已收集。

## 006收录后的独立复验

检查脚本预期集合更新为精确六文件，原loader/lint未改。首快照 `/ssd1/zhennanc/pro6000-kb-integration-006-20261124`，原lint因公共头本地行号链接未命中来源白名单而拒绝，exit1：[失败日志](integration-logs/cpu-check-006.log)。修正recipe为公共API符号与无行号的原始公共头链接，精确行号留在006人读报告；未放宽lint或伪造来源。

新独立快照 `/ssd1/zhennanc/pro6000-kb-integration-006-20261124-r2`，创建前 `test ! -e`，同步 `src hw_kb skills pyproject.toml probes/pro6000/check_kb_integration.py`，旧证据不覆盖。

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-006-20261124-r2
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

创建/同步/检查组合命令启用 `set -euo pipefail`，复验exit0：[成功日志](integration-logs/cpu-check-006-r2.log)。Python3.12.15、原路径选择、精确6文件、SM100隔离、缺失DSL拒绝、lint0均通过。两个后台job均收集，CPU-only无GPU/服务修改/安装/删除/提交。

## 007 sanitizer证据补写与复验

读取完整[007报告](benchmarks/007-sanitizer.md)，核对11条原日志summary与PROBE PASS、results工具退出码/status、bindings记录的各hash；本地源码/driver/builder哈希与记录一致，历史artifact与bindings manifest一致。全部核对exit0；binary hash仅核对记录一致，补写阶段未再次读取远端binary。

真实覆盖：002 memcheck；003/005 memcheck+racecheck+synccheck；004/006 memcheck+synccheck。11项exit0；9个ERROR SUMMARY为0 errors，2个RACECHECK为0 hazards/0 errors/0 warnings。仅同一固定样本/既有二进制，未跑initcheck，不推断任意输入安全或性能。五个recipe补上原日志及bindings链接；旧报告保留原轮未运行的历史说明。

新独立快照 `/ssd1/zhennanc/pro6000-kb-integration-007-20261124`，预先验证不存在，原检查脚本/loader/lint不修改，精确6文件集保持不变。

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-007-20261124
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

创建/同步/检查组合命令启用 `set -euo pipefail`，最终exit0；[CPU复验日志](integration-logs/cpu-check-007.log)显示原路径/文件集合/SM100隔离/缺失DSL拒绝/lint均通过，0 issues。后台job已收集；此文档补写阶段无GPU执行、服务修改/安装/删除/提交。旧日志及快照不覆盖。

## 008独立paired测量观察收录

已核对独立源码/driver、原工具hash、SASS、parser和9个paired结果（3尺寸×3重复）。同输入预分配、原measure_paired/paired_performance、ABBA、阈值0.5均按源码与结果核对，exit0。仅4Mi float热缓存窗口通过host-bound检查，scalar12.33248–12.33600μs，vector8.24000–8.24192μs，比值1.4963–1.4971；两小尺寸host-bound不判kernel。grid/线程工作量不同、48MiB buffers<报告L2、无flush、无DRAM带宽/普适最优结论。008源码未sanitizer，不继承002/007认证。

收录在[原条目的独立观察小节](../../hw_kb/cuda/sm120/vectorized_global_copy.md#independent-paired-timing-observation)，索引仅加测量症状链接，不新增大recipe。新快照 `/ssd1/zhennanc/pro6000-kb-integration-008-20261124` 先确认不存在后同步原代码/KB，检查文件集合仍精确6个。

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-008-20261124
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

创建/同步/检查组合命令 `set -euo pipefail`，最终exit0；[008 CPU日志](integration-logs/cpu-check-008.log)显示原loader路径/SM100隔离/DSL缺失拒绝/lint均通过，0 issues。此阶段不跑GPU、不改源码/原工具/服务、不安装删除提交，旧证据保留，后台job已收集。

## 011寄存器链限定收录

新增[reg_chain_latency_vs_issue](../../hw_kb/cuda/sm120/reg_chain_latency_vs_issue.md)，仅记录独立scalar FP32 probe的含控制cycles/round；不引其他架构周期。核对192calls/245760outputs误差0、24汇总与原warp ticks重算一致、三计算loop各16FFMA+4控制、空control loop已消除、单host clock样本，exit0。未sanitizer/NCU，不扣不等价空计时，不换算ns。

检查脚本精确集合增加新条目（共7文件）；新独立快照 `/ssd1/zhennanc/pro6000-kb-integration-011-20261124`，原loader/lint实现未改。

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-011-20261124
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

创建前检查不存在，原代码/KB同步后CPU-only复验exit0；[日志](integration-logs/cpu-check-011.log)为原路径/精确7文件/SM100隔离/DSL缺失拒绝/lint0全部通过。无GPU、服务修改、安装、删除、提交或push，旧证据不覆盖，后台job已收集。

## 认证范围与下一项

GPU证据完全复用已实测[002报告](benchmarks/002-vector-copy.md)：304样本/265936元素误差0，SASS有128位LDG/STG。无性能结论、原轮未跑sanitizer（后续007覆盖见上），不外推任意dtype/stride。

003证据复用已实测[报告](benchmarks/003-shared-exchange.md)：132样本/100878元素误差0，仅128线程、两布局、三置换和partial block无条件barrier；STS→BAR.SYNC.DEFER_BLOCKING→LDS。原轮未跑sanitizer（后续007覆盖见上），不声称padding性能或bank conflict改善。

004证据复用已实测[报告](benchmarks/004-warp-shuffle.md)：66样本50439输入34161输出误差0，SHFL.IDX/SHFL.DOWN真实，仅完整物理warp全mask+zero padding、精确整数float32。无稀疏mask、跨warp、任意浮点精度或性能认证，原轮未跑sanitizer（后续007覆盖见上）。

005证据复用已实测[报告](benchmarks/005-cp-async.md)：10样本31744元素误差0；128线程各16B、16B对齐完整2048B tile，1/2/4/8/16blocks、两置换，commit/wait0后CTA barrier。LDGSTS/LDGDEPBAR/DEPBAR/barrier/LDS.128保留。无TMA/bulk/tensor、多stage重叠、tail、任意对齐、跨CTA或性能认证，原轮未跑sanitizer（后续007覆盖见上）。

006证据复用已实测[报告](benchmarks/006-wmma-fp16.md)：23tile/5888输出误差0，HMMA.16816.F32；仅公共WMMA m16n16k16 FP16 A-row/B-col和FP32 C/D、完整32线程warp、ldm16/32B对齐、小整数与非零C样本。不认证手写PTX映射/BF16/FP8/FP4/tcgen05、任意精度或性能，原轮未跑sanitizer（后续007覆盖见上）。

## 012 MUFU/F2FP/HFMA2 overlap 收录

已核对[012报告](benchmarks/012-mufu-f2fp.md)、独立源码/driver、`results.json`、`sass-counts.json`、parser审计与六项本地/工具哈希：240 calls、737280 outputs、8 pack cases mismatch=0；30个summary、10个overlap、4个segment、16 kernel spill=0均与报告/原始数据一致，overall max diff `5.960464e-08`。两次host时钟样本为2295/2302MHz，不改写为单一稳定时钟。

SM120条目只记录已测：`fma.rn.ftz.f32x2`→32×`FFMA.FTZ`+MOV/常数构造；`fma.rn.bf16x2`→`HFMA2.BF16_V2`；F2FP+FP32-pair负overlap；F2FP+HFMA2 overlap约0.77；2:1:1段表；N2八组RN/subnormal/zero/inf/NaN bit facts。无SM100周期迁移、无NCU管道归因、无sanitizer/性能普适/全算子主张。

新快照 `/ssd1/zhennanc/pro6000-kb-integration-012-20261125` 预检不存在，同步后执行原loader/lint，精确8文件集合，CPU-only [日志](integration-logs/cpu-check-012.log)：Python3.12.15，CUDA root/read path/SM100隔离/DSL缺失拒绝/lint0，exit0。无GPU、服务修改、安装、删除、提交、push；旧证据保留，后台job已收集。

## 013 256-bit global访问收录

已独立核对[013报告](benchmarks/013-gmem-256bit.md)、源码/driver、parser、全部本地哈希、六kernel静态SASS与12个paired结果。114 aligned+28 offset cases=206371元素误差0；六kernel无LDL/STL。三种wide写法（PTX v8、alignas32、ulonglong4_32a）及hint变体均原生.256；表的48/40指令数是全函数静态计数，不是主路径动态计数。

[KB](../../hw_kb/cuda/sm120/gmem_256bit_ldg_stg.md)记录同32B/thread归属下16MiB/tensor约1.25x、56MiB约1.55x，完整三次paired范围保留；两侧hostbound<0.5。缓存语义/地址指令不同，非仅宽度因果；168MiB总分配不证明112MiB单call一定DRAM-only；未sanitizer、不继承早期copy安全认证。

检查脚本精确集合为9文件；新独立快照 `/ssd1/zhennanc/pro6000-kb-integration-013-20261125`，预先test不存在、同步原代码/知识库后：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-013-20261125
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

组合命令set -euo pipefail，exit0；[日志](integration-logs/cpu-check-013.log)显示原路径/精确9文件/SM100隔离/DSL缺失拒绝/lint0全部通过。CPU-only无GPU/服务/安装删除提交push；旧证据不覆盖，后台job已收集。

## 014 MMA register-feed限定收录

已核对[014报告](benchmarks/014-mma-sync-hmma.md)、完整源码、results、SASS计数/parser及全部local-hashes。[条目](../../hw_kb/cuda/sm120/mma_sync_hmma_run_register_feed.md)含完整FP16/BF16 lane映射、150tiles/19200输出误差0、D距离表及feed表。保留重要限定：数值mode0的lo/hi LDS128结果未用，实际qa取shared标量索引，不给独立timing row-wise路径继承150tile认证；BF16 D3未测；SMSP仅名义归一化，bank conflict和MOV因果未NCU验证，不作B200吞吐一半结论。单host时钟实际2295MHz。

原检查脚本精确集合更新10文件；新快照 `/ssd1/zhennanc/pro6000-kb-integration-014-20261125` 先确认不存在，原代码/KB同步后CPU-only运行：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-014-20261125
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

组合命令set -euo pipefail，exit0；[日志](integration-logs/cpu-check-014.log)原路径/精确10文件/SM100隔离/DSL缺失拒绝/lint0全部通过。后台job已收集；旧证据保留，无GPU/服务/安装删除提交push；next与validation-log不修改避免015冲突。

## 015同步与bulk三条目收录

已核对完整源代码、results/compile_matrix/SASS计数及全部本地哈希：5 elect契约+fresh parity通过；elect/lane0为47.6543/45.1523cycles；fast wait为64.19/64.19/121.19，1/32CTA pingpong无hint119.55、hint168.16/168.17、spin150.61/150.62；bulk12cases92160元素误差0，两scope static736/336、CALL16/0、MOV120/15。收录[elect](../../hw_kb/cuda/sm120/elect_one.md)、[wait](../../hw_kb/cuda/sm120/mbarrier_wait_encoding.md)、[bulk](../../hw_kb/cuda/sm120/cp_async_bulk_1d_mbarrier_gather.md)。

严格边界：无hint为所测ring最快的推荐，非所有等待普适必须；CUDA13.0.88的tcgen05 alloc/mma在sm120/120a均exit255，明确生成禁用、走已认证mma.sync，但不把编译拒绝夸大为完整物理TMEM盘点；CLC仅compile无runtime认证。未sanitizer。

检查脚本精确13文件，新快照 `/ssd1/zhennanc/pro6000-kb-integration-015-20261125` 先test不存在，原源码/KB同步后：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-015-20261125
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

set -euo pipefail组合命令exit0；[日志](integration-logs/cpu-check-015.log)精确集合/原loader/SM100隔离/缺失DSL拒绝/lint0均通过，CPU-only不跑GPU不改服务。后台job已收集，旧日志保留，无安装删除提交push；next与validation-log未改避免016冲突。

## 016 shared原子/映射/宽度三条目收录

完整源码/driver及本地哈希、results、九kernel SASS无spill、NCU原报错已核对。三条目保留24bijections+4闭环、SW128周期1024.28/2048.06→224.69/256.33与MOV220→0；merge三映射1024.24/2047.65→202.04/290.62或185.88/283.45；SW64 240.14/480.32→70.34/128.71。NCU exit1 ERR_NVGPUCTRPERM，未伪造counter。r1对齐错误/r2跨warp存储覆盖历史保留。

审核发现并明确：merge256T初始化仍有同值重复写、4096读回只证明face图像；SW64 r3只检查前4warp2048words，不扩大到全部8warp；未sanitizer，bank conflict为地址分析而非硬件计数实测。

精确16文件集合，新独立 `/ssd1/zhennanc/pro6000-kb-integration-016-20261125` 先确认不存在后同步，执行：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-016-20261125
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

set -euo pipefail组合命令exit0；[日志](integration-logs/cpu-check-016.log)原loader/精确集合/SM100隔离/缺失DSL拒绝/lint0均通过。CPU-only无GPU/服务/安装删除提交push，旧证据保留，job已收集；next/validation未改避免017冲突。

## 017 codegen三条目收录与总状态同步

新增shared寻址、LDG prologue、branch-free select三条目，源码/全部hash/results/16kernel no-spill核对通过。保留38.0137→33.6074追逐、clamp零写52→0但M64/96更慢、selp完整循环最快和浮点blend负结果；不声称NCU pipe/scoreboard实测或任意FP等价，选择校验仅每thread最终sum。同步next/validation把013–017标已限定收录。

精确19文件；首次 `/ssd1/zhennanc/pro6000-kb-integration-017-20261125` 原lint把表头`cycles/iter 128T`误判历史iteration，exit1：[日志](integration-logs/cpu-check-017.log)。修正为完整单位表头，未放宽lint。新-r2快照复验：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-017-20261125-r2
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

set -euo pipefail组合命令exit0；[r2日志](integration-logs/cpu-check-017-r2.log)原路径/精确19文件/SM100隔离/DSL缺失拒绝/lint0全部通过。首轮/复验两job均收集。旧证据保留，CPU-only无GPU/服务/安装删除commit/push。

## 架构中立方法学入口补齐

新增[gpu_probe_ladder](../../hw_kb/cuda/sm120/gpu_probe_ladder.md)与[smem_traffic_triage](../../hw_kb/cuda/sm120/smem_traffic_triage.md)。前者保留原CUDA SM100完整章节与Certification source，补SM120显式首行flag、预算/compile超时/数值verdict与hash绑定；后者保留原四象限方法与来源说明，链接SM120三shared条目和016 NCU权限证据。方法学转录不冒称新GPU机制认证，索引最前两症状入口指向二者。

检查脚本精确21文件。初次快照目录日期误写20251125，检查仍exit0，原日志保留；随后在要求的 `/ssd1/zhennanc/pro6000-kb-integration-methodology-20261125` 全新快照验证最终索引与内容：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-methodology-20261125
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

set -euo pipefail组合命令exit0，原loader/精确21文件/SM100隔离/缺失DSL拒绝/lint0均通过。[指定日志](integration-logs/cpu-check-methodology.log)保留初检并追加最终要求路径结果，[最终独立日志](integration-logs/cpu-check-methodology-final.log)。两job已收集；CPU-only无GPU/服务/安装删除提交push。next与validation未改避免018冲突。

## 018 PDL/ILP/local frame/拓宽四条目

完整源码/results/SASS/resource及本地hash已核对；本地核对脚本初次缩进错误exit1无修改，纠正后exit0。四条目保留PDL时间戳与四个paired分母；named barrier SASS同构、max/flag读数、T/K/U与不同任务P、BF16拓宽资源与负面cap证据。新增审核边界：early repeat1 plain115.39712μs；ILP abs.0529785/rel3.236466e-5；widen指标包含IMAD（split112含15IMAD），最终packed相等不保证中间逐值相等。未sanitizer/NCU动态归因。

精确25文件，新独立 `/ssd1/zhennanc/pro6000-kb-integration-018-20261125` 先test不存在后同步原代码/KB：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-018-20261125
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

set -euo pipefail组合命令exit0；[日志](integration-logs/cpu-check-018.log)原loader/25文件/SM100隔离/缺失DSL拒绝/lint0全部通过。job已收集，CPU-only无GPU/服务/安装删除提交push；next/validation未改避免019冲突。

## 019 TMA/ring/CLC五条目收录

核对源代码、全部local hashes/results，五条目含2D descriptor scope/API错误/3D24576元素、ring八形态与K23范围、CLC2048items恰好一次。保留cluster8B栈/1STL与1.145x代价；S3 running counter消IMAD.HI但更慢，不只报收益；full K24未验K23；188启动是当前65536B动态shared与调度观测，非普适保证。无sanitizer/全算子性能认证。

检查脚本精确30文件，新独立 `/ssd1/zhennanc/pro6000-kb-integration-019-20261125` 先test不存在后同步：

```sh
R=/ssd1/zhennanc/pro6000-kb-integration-019-20261125
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 --request-timeout=20s -- \
  env CUDA_VISIBLE_DEVICES= python "$R/probes/pro6000/check_kb_integration.py" "$R"
```

set -euo pipefail组合命令exit0；[日志](integration-logs/cpu-check-019.log)原loader/30文件/SM100隔离/缺失DSL拒绝/lint0全部通过。后台job已收集，CPU-only无GPU/服务/安装删除提交push，next/validation未改避免020冲突。

下一唯一项：先规划实际模型生成验收；本次未启动新GPU任务。
