# 003：shared memory 布局与块内同步正确性

## 一句话结果
2026-11-24：原 builder SM120 编译及回读 PASS；132 固定样本 / 100878 元素，误差0、guards/finite通过。SASS保留 `STS`、`BAR.SYNC.DEFER_BLOCKING`、`LDS`。无性能主张；主代理审核后已收录[SM120 recipe](../../../hw_kb/cuda/sm120/shared_exchange_barrier.md)。

## 机制与输入
[CUDA源码](../../../probes/pro6000/shared_exchange.cu)使用128线程/block，每lane先写shared，再无条件`__syncthreads()`，跨线程读出后仅有效lane写global。
- 布局0：`slot=lane`；布局1：`slot=lane+lane/32`（每warp加一个padding槽）。共享数组132个float=528字节。
- 三种非身份置换：`peer=lane^65`、`(lane+33)%128`、`127-lane`，均包含跨warp通信。
- 每个lane均初始化自己所属slot；partial block无效lane写入-4096，仍到达barrier；可能读到无效lane的有效输出由CPU期望明确为-4096。
- 没有barrier前提前退出，没有跨CTA访问，没有异步拷贝或异步barrier。

[驱动](../../../probes/pro6000/run_shared_exchange.py)使用22 sizes：`[1,3,4,5,31,32,33,63,64,65,127,128,129,255,256,257,1023,1024,1025,4095,4096,4097]`。
2布局×3置换×22 sizes=132样本，共100878元素。输入为`float(i-n//2)`，精确float32整数，覆盖负/零/正，无随机数（seed不适用）。
CPU依据block base与peer计算期望；atol=rtol=0，最大绝对误差0，非零期望的相对误差0，零点精确匹配。
输出prefix/suffix各4个sentinel=-8192均未改变，所有输出有限；覆盖warp/block边界、多block和partial block。

## 环境与执行限制
- 分支`feat/pro6000-sm120`，沿用001 HEAD，新增文件未提交，原builder未修改。
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`。
- 同001/002 Python3.12、CUDA13、torch2.14.1+cu130环境；wrapper实查仅1卡可见且capability12.0。
- `CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`，编译独立进程≤180s、GPU阶段独立进程≤30s。
- 最大显式global buffer分配`2*(4097+8)*4=32840`字节；不包含CUDA context，不声称进程总显存峰值。
- 前后GPU0均0%/75467MiB，PID1和9639–9646仍存在；未kill/restart/修改服务，未安装、删除或提交。

## 实际命令与产物
独立目录`/ssd1/zhennanc/pro6000-validation-003-20261124T101000Z`。同步源码、driver与原builder整文件，不覆盖远端原仓库。

```sh
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- bash -c \
  'export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$1/build"; python -u "$1/run_shared_exchange.py"; rc=$?; echo REMOTE_EXIT=$rc; exit "$rc"' \
  bash /ssd1/zhennanc/pro6000-validation-003-20261124T101000Z
```

原`load_cuda_entry`构建，flags为`-O3 --use_fast_math -arch=sm_120 -lineinfo`；原`load_binary_entry`在运行子进程加载同一so，不重复编译。
compile/run/remote/kubectl退出码均0。阶段wall10.626s/1.766s含导入和构建，仅用于超时核对，非kernel性能。
`cuobjdump --list-elf`证实`shared_exchange.sm_120.cubin`；SASS函数`shared_exchange`内先`STS`，再`BAR.SYNC.DEFER_BLOCKING 0x0`，后`LDS`，机制未被消去。
原`parse_probe_verdict(..., audit=True)`通过，`passed/found/numeric=True, max_diff=0.0`。

## 证据
- [执行日志](../../../probes/pro6000/logs-003/execution.log)、[编译日志](../../../probes/pro6000/logs-003/compile.log)、[运行日志](../../../probes/pro6000/logs-003/run.log)。
- [SASS](../../../probes/pro6000/logs-003/sass.log)、[parser审核](../../../probes/pro6000/logs-003/parser-audit.log)、[产物manifest](../../../probes/pro6000/logs-003/artifact.json)。
- [运行前环境](../../../probes/pro6000/logs-003/environment-before.log)、[运行后环境/远端哈希/cubin](../../../probes/pro6000/logs-003/environment-after.log)、[本地哈希](../../../probes/pro6000/logs-003/local-hashes.log)。
- 原builder本地/远端SHA256均`f4ba6921a1568f8af7dacc6980802a5ff8760ade9575beb8cfd775943598d228`。

## 范围、回退与下一项
仅验证上述float32、128线程、两种布局和三种置换的块内shared发布/同步/读取正确性；不能从小样本证明任意程序同步正确，也不证明去掉barrier必然失败。
不测性能，不主张padding减少bank conflict；原轮未跑sanitizer；后续[007](007-sanitizer.md)补同一132样本memcheck/racecheck/synccheck，全exit0，0 errors、0 hazards/0 warnings。固定样本动态检查不证明任意内存/竞态安全。不外推跨CTA/异步同步或其他类型/strides。
回退：不采用该独立probe；生产代码未替换。主代理已审核并收录；原loader/lint在新独立快照CPU-only复验通过，详见[接入记录](../kb-integration.md)。未运行完整生成loop。
下一唯一任务：确定004的单一机制与验收范围；本任务未开启004。
