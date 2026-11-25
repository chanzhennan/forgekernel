# 004：全 mask warp shuffle 传值与加法规约

## 一句话结果
2026-11-24：原builder SM120编译/运行PASS；66固定样本，累计输入50439元素、输出34161元素，max_abs/max_rel均0，guard/finite通过。SASS有`SHFL.IDX`、`SHFL.DOWN`、`FADD.FTZ`。不测性能；主代理审核后已收录[SM120 recipe](../../../hw_kb/cuda/sm120/warp_shuffle_full_mask.md)。

## 机制与输入
[CUDA源码](../../../probes/pro6000/warp_shuffle.cu)使用128线程/block，每个完整物理warp的32个lane都参加，mask=`0xffffffff`、width=32。尾部无输入lane取0，不提前返回。
- mode0/1：`__shfl_sync`按`lane^1`或`lane^16`从同warp读取，只有有效输出lane写回；被读取的padding lane也实际执行shuffle并持有0。
- mode2：所有lane执行5次`__shfl_down_sync`（delta16/8/4/2/1），仅`lane+delta<32`时累加，lane0为每个有输入warp写出一个sum。
- 不使用未参与lane的数据；未读取任意稀疏mask源lane，不测试warp间通信。

[驱动](../../../probes/pro6000/run_warp_shuffle.py)固定22 sizes：`1,3,4,5,31,32,33,63,64,65,127,128,129,255,256,257,1023,1024,1025,4095,4096,4097`，含要求的19 sizes及3/4/5。
输入`float(i-n//2)`，整数范围[-2048,2048]，最多32项求和及中间部分和绝对值<=65536，FP32精确；不使用随机数，seed不适用。
- 22 sizes×3 modes=66样本；每mode累计输入16813元素，三个mode累计50439输入元素。
- 两个传值mode共33626输出，规约mode535个warp sum，共34161输出元素。
- CPU独立构造lane映射/每32输入切片sum期望；atol=rtol=0。零期望点要求绝对误差0，非零点相对误差0。
- 输入/输出各有4元素prefix/suffix，输出sentinel=-8192不变；所有输出有限。覆盖partial warp/block、多block。

## 环境与限制
- 分支`feat/pro6000-sm120`，沿用001 HEAD；新增文件未提交，原builder未修改。
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`；wrapper实查仅1卡可见且capability12.0。
- 同001–003 Python3.12.15、CUDA13.0.88、torch2.14.1+cu130环境，driver580.105.08。
- `CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`；编译独立进程180秒、运行独立进程30秒。只对自建probe进程组设置超时。
- 最大显式device buffers为传值mode的`2*(4097+8)*4=32840`字节，不包括context/driver开销，不声称进程总显存峰值。
- 前后GPU0均0%/75467MiB，PID1和9639–9646保留；无kill/restart/服务修改、安装、删除或提交。

## 命令与证据
远端新独立目录`/ssd1/zhennanc/pro6000-validation-004-20261124T101800Z`，创建前确认不存在；原builder整文件同步，源码/driver/build与001–003隔离。

```sh
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- bash -c \
  'export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$1/build"; python -u "$1/run_warp_shuffle.py"; rc=$?; echo REMOTE_EXIT=$rc; exit "$rc"' \
  bash /ssd1/zhennanc/pro6000-validation-004-20261124T101800Z
```

原`load_cuda_entry`编译flags=`-O3 --use_fast_math -arch=sm_120 -lineinfo`；独立运行进程用原`load_binary_entry`加载同一so。
compile/run/remote/kubectl均exit0；阶段wall为10.576/1.716秒，含构建和导入，不是kernel性能。
`cuobjdump --list-elf`确认`warp_shuffle.sm_120.cubin`；SASS第59行有SHFL.IDX，第71/85/93/101/105行有SHFL.DOWN，伴随FADD.FTZ，未消除目标机制。
原`parse_probe_verdict(..., audit=True)`通过，passed/found/numeric=True，max_diff0，exit0。

- [完整执行日志](../../../probes/pro6000/logs-004/execution.log)、[编译日志](../../../probes/pro6000/logs-004/compile.log)、[运行日志](../../../probes/pro6000/logs-004/run.log)。
- [SASS](../../../probes/pro6000/logs-004/sass.log)、[parser审核](../../../probes/pro6000/logs-004/parser-audit.log)、[manifest](../../../probes/pro6000/logs-004/artifact.json)。
- [前置环境](../../../probes/pro6000/logs-004/environment-before.log)、[后置环境/远端哈希/cubin](../../../probes/pro6000/logs-004/environment-after.log)、[本地哈希](../../../probes/pro6000/logs-004/local-hashes.log)。
- builder本远端SHA256=`f4ba6921a1568f8af7dacc6980802a5ff8760ade9575beb8cfd775943598d228`。
- 本地首次生成driver时脚本查找缩进锚点失败exit1，未写文件；修正后生成/语法检查exit0，GPU仅执行本次成功一轮。无失败GPU结果被覆盖。

## 边界与下一项
只认证此全mask+zero padding、128线程、float32精确整数样本的warp内传值/求和。不认证稀疏mask、warp间通信、任意浮点舍入、dtype/stride或完整算子优化。
无性能比较或吞吐结论，原轮未跑sanitizer；后续[007](007-sanitizer.md)对同一66样本补memcheck/synccheck，均exit0/0 errors。固定样本动态检查不证明任意内存/同步安全。回退为不采用独立probe，生产代码未替换。
已按原模板收录，原loader/lint在新独立快照CPU-only复验通过；未运行完整生成loop，见[接入记录](../kb-integration.md)。下一唯一任务：确定005的单一机制与验收范围；未启动005。
