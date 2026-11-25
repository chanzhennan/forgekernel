# 001：SM120 CUDA 编译 / launch / readback 基线

## 一句话结果

2026-11-24 实测：原 `load_cuda_entry` 编译 PASS；copy launch/readback PASS，7 个固定样本、5920 个元素，`max_diff=0.0`；不测性能；KB 收录：否。首轮驱动产物定位失败保留，修复后第二轮完整通过。

## 假设与验收条件

只验证单文件 CUDA + PYBIND11_MODULE 经仓库原 builder 指定 `sm_120` 编译、加载并执行简单标量 vector copy。编译独立进程 ≤180 秒；运行独立进程 ≤30 秒；严格误差零、全部有限、输出两端 guard 未变。不是复杂机制认证，不证明向量化、TMA、Tensor Core、异步同步或性能。

## 环境与复现

- Git：`feat/pro6000-sm120`，HEAD `b2c8ae8510e02c28576808910a6b8827721ab7dc`；原有未跟踪文档保留，无提交、无删除、不改 next。
- Pod `dongxinyu03-h3-test-5cc8846fff-84jnx`，container `h3`，kubeconfig `/ssd3/zhennanc/pro6000.yaml`。
- GPU0 UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`；nvidia-smi 型号 `CF-NG-RPBZZZ6-P`，kernel wrapper 检查 capability 12.0；driver 580.105.08。
- Python 3.12.15、torch 2.14.1+cu130、CUDA nvcc 13.0 V13.0.88；原 flags `-O3 --use_fast_math -arch=sm_120 -lineinfo`，原 linker `-lcuda`。
- [CUDA 源码](../../../probes/pro6000/cuda_smoke.cu)、[驱动](../../../probes/pro6000/run_cuda_smoke.py)、[原 builder](../../../src/forgekernel/card_template/eval/leaderboard.py)。builder 整文件同步，不修改或摘抄实现。
- 独立远端目录 `/ssd1/zhennanc/pro6000-validation-001-20261124T090000Z-r2`；首轮目录为去掉 `-r2` 的同名前缀。未覆盖远端 ForgeKernel 内容。
- `CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1`；显式 device allocation 最大 `2*(4097+2)*4=32792` 字节，远低于64MiB。CUDA context/driver 内存非显式 buffer 分配，不声称进程总显存峰值≤64MiB（未采集运行中峰值）。
- 前后 GPU0 均 75467MiB / 0% util；已有服务 PID1、scheduler 9639–9646 均保留、未 kill/restart/修改，未安装依赖、未改全局配置。

实际第二轮构建/执行（编译及运行由驱动分进程限时；其超时仅结束新建 probe 进程组）：

```sh
R=/ssd1/zhennanc/pro6000-validation-001-20261124T090000Z-r2
# 先 test ! -e "$R"，mkdir -p "$R/builder"；tar 同步两份源码与原 leaderboard.py。
kubectl --kubeconfig /ssd3/zhennanc/pro6000.yaml exec \
  dongxinyu03-h3-test-5cc8846fff-84jnx -c h3 -- bash -c \
  'export CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$1/build"; python -u "$1/run_cuda_smoke.py" all; rc=$?; echo "REMOTE_EXIT=$rc"; exit "$rc"' bash "$R"
# 内部命令：python -u "$R/run_cuda_smoke.py" compile
#           python -u "$R/run_cuda_smoke.py" run
```

退出码：compile=0、run=0、remote=0、kubectl=0；进程 wall time 10.476s / 1.716s，均含 Python 导入等，不是 kernel 性能数据。运行进程用原 `load_binary_entry` 加载 `load_cuda_entry` 的已构建产物，绝不在30秒GPU进程中再次编译。

### 产物证据

- builder SHA256：`f4ba6921a1568f8af7dacc6980802a5ff8760ade9575beb8cfd775943598d228`（本地远端一致）。
- CUDA SHA256：`6c0a1f713fb49610ff198a7d29ca3884392e146ac3e4c7558d40d33c4c153d30`。
- driver SHA256：`3a4d9c55db0ee5c4f7f838373f516b1e14a7fc22d339058924f3e712a758b1dc`。
- binary SHA256：`7b40a69f919ac2772078d3c211b16f03f80cf53275bd7c0bd645fc5e373a21e9`。
- `cuobjdump --list-elf "$R/build/fk_kernel_0ac3626f2033/fk_kernel_0ac3626f2033.so"`：`ELF file 1: cuda_smoke.sm_120.cubin`，exit=0。
- [产物 manifest](../../../probes/pro6000/logs/artifact.json)、[原 builder 编译日志与实际 flags](../../../probes/pro6000/logs/compile.log)、[本地哈希](../../../probes/pro6000/logs/local-hashes.log)。生成的构建目录仅保留本地，不纳入发布内容。

## 正确性

- 固定 sizes `[1,31,255,256,257,1023,4097]`，7 个样本，共5920元素；float32，一维连续 stride=1；不使用随机数（seed 不适用）。
- 输入 `float(i - n//2)`：每样本内可辨识整数，范围[-2048,2048]，float32精确可表示，含负数/零/正数；CPU列表为reference。
- 256 threads/block，覆盖不足一warp、block前一元素、整block、block后一元素、1023及4097尾部；输入/输出各分配 n+2，kernel 从 +1 偏移开始，输出两端 sentinel=-8192，覆盖非16字节对齐起点。
- 每样本 `cudaGetLastError`、`cudaDeviceSynchronize`、D2H readback；所有输出有限、两端guard未变、atol=rtol=0；最大绝对误差0.0，相对误差非零reference点为0，reference=0点精确匹配。
- 原协议：`PROBE PASS max_diff=0.0 # launch-readback samples=7 elements=5920`。
- 编译用事实通道 `[[N]]compile=PASS builder=load_cuda_entry`，不混作数值认证。
- 原 `parse_probe_verdict(..., audit=True)` 直接模块载入审核：passed=True / found=True / numeric=True / max_diff=0.0，exit=0，[审核日志](../../../probes/pro6000/logs/parser-audit-direct.log)。本地常规包导入尝试exit=1，因Python3.10缺tomllib；未安装，改为importlib直接载入原模块（非改写parser）。

## 性能对照

不测性能。没有预热、重复计时、吞吐、加速比或与其他架构性能比较；现有服务占显存，不能据此建立性能基线。

## 结论与边界

已证明此卡/工具链下原 builder 的 SM120 单文件编译及有限标量copy路径可用；不外推到任意shape、复杂机制或其他工具链。不做KB认证。回退：停止使用独立 probe，原仓库builder和远端服务未改。下一唯一任务：002 向量化全局 load/store 布局及尾部正确性；性能另测。

## 证据与复测历史

- [前置环境](../../../probes/pro6000/logs/environment-before.log)、[后置环境与cubin检查](../../../probes/pro6000/logs/environment-after.log)。
- 首轮 [完整失败日志](../../../probes/pro6000/logs/execution.log)：2026-11-24 08:58 UTC，builder已构建.so，驱动错误假设 `ext.load` 注册 `sys.modules`，`import_module(fn.__module__)` 失败；compile阶段进程exit=1、10.618s，run未执行。修复为隔离build目录下唯一.so定位；原目录日志未覆盖。
- 第二轮 [完整成功日志](../../../probes/pro6000/logs/execution-r2.log)、[compile原始日志](../../../probes/pro6000/logs/compile.log)、[run原始日志](../../../probes/pro6000/logs/run.log)：新目录重新构建后完整PASS。
- 方法来源：[仓库CUDA probe ladder](../../../hw_kb/cuda/sm100/gpu_probe_ladder.md)。所有后台job已收集；`git diff --check` exit=0。
