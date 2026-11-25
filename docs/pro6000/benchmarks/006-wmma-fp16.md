# 006：WMMA FP16 输入 / FP32 累加最小正确性

## 一句话结果
2026-11-24：原builder编译及执行PASS；23固定16×16×16 tile样本，5888输出元素，最大绝对/相对误差0，guards/finite通过。SASS包含两条`HMMA.16816.F32`。真实API为CUDA WMMA，不是手写inline PTX m16n8k16 lane映射认证。主代理审核后已收录[SM120 recipe](../../../hw_kb/cuda/sm120/wmma_fp16_fp32.md)，无性能主张。

## API来源与选择
先检查Pod公共CUDA头，而不是猜测fragment lane布局。本次仅选允许的WMMA public API路径，让公共接口处理lane映射。
- 使用已安装 CUDA 13.0.88 的公共 WMMA API；环境证据见[运行前记录](../../../probes/pro6000/logs-006/environment-before.log)。SDK 头文件快照因其许可限制仅保留本地，不纳入发布内容。
- API 符号为 `nvcuda::wmma::load_matrix_sync`、`mma_sync`（FP16 A(row)/B(col)、FP32 C/D）和 `store_matrix_sync`；头文件 SHA256 仍保留在本地[哈希记录](../../../probes/pro6000/logs-006/local-hashes.log)。这只证明已安装公共 API 来源，不是官方 SM120 完整能力矩阵。

## 实现与输入
[CUDA源码](../../../probes/pro6000/wmma_fp16.cu)使用单block、完整32线程warp、`fragment<matrix_a,16,16,16,half,row_major>`、B的`col_major`、FP32 accumulator；`load_matrix_sync`→`mma_sync`→`store_matrix_sync`，leading dimension=16。
主机输入都是row-major；B在主机按逻辑坐标转存column-major。A/B用cudaMalloc对齐；D前缀8 floats=32字节保证WMMA输出地址对齐。C/D为FP32，A/B在主机转换FP16。

[驱动](../../../probes/pro6000/run_wmma_fp16.py)固定23样本，每次输出256元素：
- identity-left、identity-right（带非零C）、zero-product（保留非零C）共3例；ramp元素`16*i+j-128`，可辨识行/列。
- 每个k=0..15的单坐标基向量对，共16例；A位置`((3*k+1)%16,k)`，B位置`(k,(5*k+2)%16)`，含正负及零乘积，C非零pattern。
- 4种正负行列整数pattern，A范围[-4,4]、B[-5,5]；C=`(3*i+5*j)%17-8`。
输入为精确可表示整数，无随机数（seed不适用）。CPU逐坐标计算`sum(A[i,k]*B[k,j])+C[i,j]`；atol=rtol=0。仅这些小整数的误差0，不推断任意浮点累加精度。
5888输出逐项比对，输出前后各8个sentinel=-32768不变，所有输出有限。原轮未跑sanitizer；后续[007](007-sanitizer.md)对同一23样本补memcheck/synccheck，均exit0/0 errors。该固定样本动态检查不证明任意内存/同步安全。

## 环境与复现
- 当前feat/pro6000-sm120，沿用001 HEAD，新增文件未提交，原builder未改。
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx` / `h3`；GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`；wrapper确认单卡且CC12.0。
- Python3.12.15、torch2.14.1+cu130、nvcc13.0.88；`-O3 --use_fast_math -arch=sm_120 -lineinfo`。
- 独立远端目录`/ssd1/zhennanc/pro6000-validation-006-20261124T104000Z`，创建前确认不存在，未覆盖旧目录。
- 原`load_cuda_entry`编译，原`load_binary_entry`在另一进程加载同一so；编译180秒/运行30秒限时，超时仅处理probe自建进程组。
- 显式device buffers总计512+512+1024+1088=3136字节，不包括context/driver开销。

```sh
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- bash -c \
  'export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$1/build"; python -u "$1/run_wmma_fp16.py"; rc=$?; echo REMOTE_EXIT=$rc; exit "$rc"' \
  bash /ssd1/zhennanc/pro6000-validation-006-20261124T104000Z
```

compile/run/remote/kubectl均exit0，wall11.127/1.766秒仅为阶段耗时，非kernel性能。
前后GPU0均0%/75467MiB，PID1和scheduler9639–9646保留；无kill/restart/服务修改、安装、删除或提交。

## 证据与结论边界
- [完整执行日志](../../../probes/pro6000/logs-006/execution.log)、[compile](../../../probes/pro6000/logs-006/compile.log)、[run](../../../probes/pro6000/logs-006/run.log)。`PROBE PASS max_diff=0.0 # wmma-fp16 samples=23 output_elements=5888`。
- [原parser审计](../../../probes/pro6000/logs-006/parser-audit.log)：audit=True，passed/found/numeric=True，max_diff0。
- [SASS:69–73](../../../probes/pro6000/logs-006/sass.log#L69-L73)：两条`HMMA.16816.F32`，不是标量fallback；`cuobjdump --list-elf`确认sm_120。
- [后置环境/远端哈希](../../../probes/pro6000/logs-006/environment-after.log)、[本地哈希](../../../probes/pro6000/logs-006/local-hashes.log)、[artifact](../../../probes/pro6000/logs-006/artifact.json)。
本次认证范围仅上述单warp WMMA m16n16k16 FP16+FP32固定layout/ldm与样本。SASS拆成HMMA.16816不等于验证了用户手写PTX的operand映射。不认证BF16/FP8/FP4/tcgen05、任意layout/tail/尺寸或性能。没有更改生产代码，回退为不采用本独立probe。
已按原模板收录，原loader/lint独立CPU-only复验通过；首轮公共头行号引用不匹配原lint白名单，改为公共API符号引用后通过，失败日志保留。详见[接入记录](../kb-integration.md)，未运行完整生成loop。
下一唯一任务：确定007的单一机制与验收范围；未启动007。
