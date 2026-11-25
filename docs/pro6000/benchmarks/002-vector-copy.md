# 002：向量化全局访存布局、对齐和尾部正确性

## 一句话结果
2026-11-24：原 builder 编译 PASS，304 固定样本 / 265936 元素回读误差 0，guards/finite 全通过；SASS 有 `LDG.E.128` / `STG.E.128`。不测性能；主代理审核后已收录 [CUDA SM120 recipe](../../../hw_kb/cuda/sm120/vectorized_global_copy.md)。

## 实现与假设
[CUDA 源码](../../../probes/pro6000/vector_copy.cu)采用双指针均 16-byte 对齐时 float4 读写、余下 0–3 个元素标量尾部；任一指针非 16-byte 对齐则完整标量回退。不执行未对齐 float4，不声称其安全。
[驱动](../../../probes/pro6000/run_vector_copy.py)使用原 `load_cuda_entry`，运行阶段使用原 `load_binary_entry` 加载同一产物；编译和运行独立进程分别限时180/30秒，超时仅处理自建probe进程组。

## 环境与边界
- 分支 feat/pro6000-sm120；沿用001的HEAD，新增文件未提交；原builder和既有文件不修改。
- Pod dongxinyu03-h3-test-5cc8846fff-84jnx，h3，GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`。
- `CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`；kernel wrapper要求仅1张可见卡且capability12.0。
- 编译参数 `-O3 --use_fast_math -arch=sm_120 -lineinfo`，同001工具链；实际cubin确认sm_120。
- 最大显式设备缓冲 `2*(4097+12)*4=32872 bytes`，不含context/driver开销；未声称总进程显存峰值。
- 开始前确认本地无002文件、无后台job，远端无002目录或在跑probe；未重复先前任务。
- 结束后PID1及scheduler9639–9646仍在，GPU0回到75467MiB、0%；未kill/restart/修改既有服务。

## 正确性口径
固定sizes：`[1,3,4,5,31,32,33,127,128,129,255,256,257,1023,1024,1025,4095,4096,4097]`。
源/目标分别偏移0/1/2/3个float，16种组合×19种大小=304样本，总265936元素。
输入为 `float(i-n//2)`，精确float32整数（含负/零/正），无随机数、seed不适用。
CPU列表比对，atol=rtol=0；最大绝对误差0，非零参考点相对误差0，零点精确匹配。
源/目标分配n+12，payload起点4+offset；所有输出prefix/suffix sentinel=-8192保持，所有输出有限。
包含对齐vector路径、0–3元素尾部、源或目标未对齐回退、warp/block边界；不外推到任意strides/dtypes或零长度。
原轮未跑sanitizer；后续[007](007-sanitizer.md)对同一304样本补memcheck，exit0/0 errors，已更新KB。guards和该动态检查均不替代任意输入的完整内存安全证明。

## 实际命令与结果
独立目录 `/ssd1/zhennanc/pro6000-validation-002-20261124T100000Z`，原builder整文件同步至builder目录；未覆盖既有远端ForgeKernel。

```sh
export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1
export FK_KERNEL_BUILD_DIR=/ssd1/zhennanc/pro6000-validation-002-20261124T100000Z/build
python -u /ssd1/zhennanc/pro6000-validation-002-20261124T100000Z/run_vector_copy.py
```

通过 `kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec ... -c h3 -- bash -c ...`执行。
compile/run/remote/kubectl退出码均0；阶段wall时间10.576s/1.816s，包含导入/构建，不是kernel性能。
`PROBE PASS max_diff=0.0 # vector-copy samples=304 elements=265936`。
原`parse_probe_verdict(..., audit=True)`审计通过，退出码0。
`cuobjdump --dump-sass`：vector_copy内含128位LDG/STG及标量尾部/回退指令；它证明生成了对应指令，不证明带宽提升。

## 证据
- [完整运行日志](../../../probes/pro6000/logs-002/execution.log)
- [SASS](../../../probes/pro6000/logs-002/sass.log)
- [环境、服务与cubin](../../../probes/pro6000/logs-002/environment-after.log)
- [原parser审核](../../../probes/pro6000/logs-002/parser-audit.log)
- [源码/builder哈希](../../../probes/pro6000/logs-002/source-hashes.log)、[产物manifest](../../../probes/pro6000/logs-002/artifact.json)
原builder本地远端SHA256均 `f4ba6921a1568f8af7dacc6980802a5ff8760ade9575beb8cfd775943598d228`。

## 结论、回退及下一项
本工具链SM120支持此受保护float4 copy路径及scalar fallback/尾部；没有性能对照或加速比，不外推其他访存指令或数据类型。
回退为标量copy路径；此次仅增加独立probe，没有替换生产代码。
已按原模板收录，原 `lint_kb_dir` 与 CUDA/SM120 原路径选择函数在 Pod Python3.12 CPU-only 检查通过；未运行完整生成 loop。详见[接入记录](../kb-integration.md)。
下一唯一任务：003共享内存布局/同步正确性；本次接入未运行003或性能测试。
