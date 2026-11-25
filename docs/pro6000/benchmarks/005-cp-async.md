# 005：cp.async global→shared 16-byte copy / commit / wait / consumer 可见性

## 一句话结果
2026-11-24：原builder SM120编译、运行与回读PASS；10固定样本/31744输入及输出元素，max_abs=max_rel=0，guard/finite通过。SASS包含真实异步copy、组提交/等待和CTA barrier。无性能主张；主代理审核后已收录[SM120 recipe](../../../hw_kb/cuda/sm120/cp_async_full_tile.md)，未开启006。

## 机制、对齐与验收
[CUDA源码](../../../probes/pro6000/cp_async_copy.cu)每block固定128线程，每线程搬4个float=16字节，全tile为512 float=2048字节。
- shared数组显式16字节对齐，每线程地址相差16字节；global cudaMalloc基址加4个float，host检查16字节对齐。
- inline PTX依次为 `cp.async.ca.shared.global [shared_addr], [global_ptr], 16;`、`cp.async.commit_group;`、`cp.async.wait_group 0;`。
- 每线程等待自己的copy，随后全部128线程无条件`__syncthreads()`，再读取其他线程的float4，保留其内部四元素顺序。
- 置换两种：producer线程`peer=t^65`或`(t+33)%128`；跨warp/跨线程但始终同CTA。
- 仅整tile，1/2/4/8/16blocks × 2置换=10样本；没有tail、predicated copy、零填充copy或不对齐测试。

[独立驱动](../../../probes/pro6000/run_cp_async_copy.py)构造精确float32整数`float(i-n//2)`，最大n8192，包含负/零/正，无随机数（seed不适用）。CPU按block/peer/component计算期望；atol=rtol=0，共31744 payload元素，所有输出有限且两端各4个guard=-16384未变。相对误差对非零期望为0，零点精确匹配。

## 环境和限制
- 分支`feat/pro6000-sm120`，沿用001 HEAD，新增文件未提交；原builder未修改。
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`。
- 同001–004 Python3.12/CUDA13/torch2.14.1+cu130环境；wrapper实查一张可见卡且capability12.0。
- `CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`；编译独立进程≤180秒，GPU运行独立进程≤30秒，仅超时结束自建probe进程组。
- 最大显式global buffers `2*(8192+8)*4=65600`字节，shared2048字节/block；不包含context开销，不声称总进程峰值。
- 前后GPU0均0%/75467MiB，PID1及9639–9646保留；未kill/restart/修改服务、安装、删除或提交。

## 实际执行
独立目录 `/ssd1/zhennanc/pro6000-validation-005-20261124T102800Z`，创建前检查不存在。同步源码/driver及原builder整文件，不覆盖远端原仓库。

```sh
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- bash -c \
  'export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR=/ssd1/zhennanc/pro6000-validation-005-20261124T102800Z/build; python -u /ssd1/zhennanc/pro6000-validation-005-20261124T102800Z/run_cp_async_copy.py; rc=$?; echo REMOTE_EXIT=$rc; exit "$rc"'
```

原`load_cuda_entry`参数为`-O3 --use_fast_math -arch=sm_120 -lineinfo`；原`load_binary_entry`在另一进程加载同一so。compile/run/remote/kubectl均exit0，wall10.476s/1.716s含导入和构建，仅用于超时核对，不是kernel性能。
`PROBE PASS max_diff=0.0 # cp-async samples=10 elements=31744`；原parser audit=True通过。

## SASS证据与解释
[cubin/SASS](../../../probes/pro6000/logs-005/sass.log)确认`sm_120`目标与以下顺序：
- `LDGSTS.E.128`：global→shared 128位搬运，不是普通global load到寄存器后store替代。
- `LDGDEPBAR`随后`DEPBAR.LE SB0, 0x0`：本次编译对应copy-group提交与等待的依赖跟踪序列。
- `BAR.SYNC.DEFER_BLOCKING 0x0`：等待后CTA rendezvous；随后`LDS.128`消费shared。
此为本次代码、工具链的实际编译证据，不声称其他编译器必须采用同助记符，也不证明移除任一同步必然失败。

## 证据与复测历史
- [执行日志](../../../probes/pro6000/logs-005/execution.log)、[compile](../../../probes/pro6000/logs-005/compile.log)、[run](../../../probes/pro6000/logs-005/run.log)、[parser审计](../../../probes/pro6000/logs-005/parser-audit.log)。
- [前置环境](../../../probes/pro6000/logs-005/environment-before.log)、[后置环境/哈希/cubin](../../../probes/pro6000/logs-005/environment-after.log)、[产物manifest](../../../probes/pro6000/logs-005/artifact.json)。
- CUDA SHA256 `69e41eda800dd5efa5de51ca2c28701498a81fc22f3f1b3e0d5f3b277114c5fb`；原builder本远端一致`f4ba6921a1568f8af7dacc6980802a5ff8760ade9575beb8cfd775943598d228`。
- 本地生成driver首次缩进锚点查找失败exit1且未写文件；纠正锚点后生成/语法检查exit0。GPU编译/运行一次成功，无失败GPU日志被覆盖。两个后台job均已收集exit0。

## 范围、回退与下一项
仅验证上述16-byte aligned整tile、单group commit/wait0后CTA barrier及两种跨线程消费。无性能比较，不外推TMA bulk/tensor、多stage重叠、跨CTA、任意对齐或tail；原轮未跑sanitizer；后续[007](007-sanitizer.md)对同一10样本补memcheck/racecheck/synccheck，全exit0、0 errors、0 hazards/0 warnings。该动态检查不证明任意内存/竞态安全。
回退：不采用独立probe，生产代码未替换。已按原模板收录，新独立CPU-only快照原loader/lint复验通过，非完整生成loop；详见[接入记录](../kb-integration.md)。下一唯一任务：确定006单一机制与验收范围；本次不启动006。
