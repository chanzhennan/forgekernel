# smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128 — matrix atoms and SW128 exchange

## Purpose

Publish packed b16 register fragments through stmatrix.x4 and recover normal/transposed fragments through ldmatrix.x4, using an explicitly checked shared-memory address map.

## When needed (trigger)

Rows/columns are permuted in an MMA operand, stmatrix/ldmatrix faults on alignment, or a 128-byte-pitch matrix exchange is unexpectedly expensive. Inspect both layout correctness and actual SASS; a source swizzle changes scheduling/MOV as well as bank-address patterns.

## Minimal runnable example

Use complete [smem_atoms_swizzle.cu](../../../probes/pro6000/smem_atoms_swizzle.cu) and [run_smem_atoms_swizzle.py](../../../probes/pro6000/run_smem_atoms_swizzle.py), not a reconstructed fragment. Tested SW128 byte mapping is `off ^ (((off >> 7) & 7u) << 4)`, applied to the 16-byte atom base while retaining low four byte bits. Source includes the exact assembly operands for normal and `.trans` b16 x4 atoms and `// fk-cuda-cflags: -arch=sm_120 -lineinfo`.

```sh
work=$(mktemp -d /tmp/fk-sm120-smem-atoms.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/smem_atoms_swizzle.cu probes/pro6000/run_smem_atoms_swizzle.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_smem_atoms_swizzle.py"
```

This runs the complete fixed probe suite, including its NCU permission check. Fresh-directory logs preserve earlier attempts. Certified target is SM120, CUDA13/PyTorch2.14.1+cu130.

## Bijection and operand closure

Twenty-four cases combine row ramp, column ramp and `r*257+c*17+5` with swizzle on/off and store/load transpose on/off; register and raw shared results match bitwise (`max_diff=0.0`). Native SASS is `STSM.16.M88.4`, `STSM.16.MT88.4`, `LDSM.16.M88.4`, `LDSM.16.MT88.4`.

Four asymmetric matrix cases (1024 outputs) close the tested C-fragment→stmatrix.x4(SW128)→ldmatrix.x4.trans→m16n8k16 B-operand path with zero error. That kernel has one normal STSM, one normal LDSM, one transposed LDSM and two `HMMA.16816.F32`. No arbitrary fragment shape/dtype claim follows.

## Clock64 and static SASS observations

512 iterations, 15-launch medians; each iteration contains four store/load-transpose pairs. Cycles include control and compiler-created dataflow; static whole-function counts include unrolled code, not counts per runtime iteration.

| Layout | 128T cycles/iter [min,max] | 256T cycles/iter [min,max] | Speed ratio 128T/256T | Whole-function static counts |
|---|---|---|---|---|
| No swizzle, 128B pitch | 1024.28 [1024.28,1024.29] | 2048.06 [2048.05,2048.07] | 1 /1 | 640 total; STSM×116,LDSM.trans×116,LOP3×121,MOV×220 |
| SW128 XOR | 224.69 [224.68,224.72] | 256.33 [256.32,256.36] | 4.56 /7.99 | 432 total; STSM×116,LDSM.trans×116,LOP3×126,MOV×0 |

Per-pair medians are 256.07/512.01 without swizzle and 56.17/64.08 with swizzle. Zero LDL/STL across all nine probe kernels. This is measured layout/compiler effect, not an isolated bank-conflict factor or whole-operator speedup.

## Gotchas

- Every matrix-atom row address must be 16-byte aligned. Failed r1 used `cb_a*8`; `cb_a` selects eight uint16 values, so the correct byte offset is `cb_a*16` (`8*cb_a*2`). Hardware reported `RuntimeError: misaligned address`; the failed log remains evidence, not a passing implementation.
- NCU failed with exit1 `ERR_NVGPUCTRPERM`; there are no hardware counter readings. Conflict descriptions are address-pattern interpretations supported by clock64/SASS, not measured NCU conflict counts.
- Changes from 220 MOV to zero accompany the swizzle change, so attribute the speed ratio to the full tested implementation, not solely to bank conflicts.
- No sanitizer, arbitrary-layout proof, pure instruction latency or DRAM/whole-kernel performance claim. The successful source is the r3 version; do not recreate the r1 offset.

## Sources

- [Certified source](../../../probes/pro6000/smem_atoms_swizzle.cu), [driver](../../../probes/pro6000/run_smem_atoms_swizzle.py), [results](../../../probes/pro6000/logs-016/results.json), [execution](../../../probes/pro6000/logs-016/execution.log): `PROBE PASS max_diff=0.0`.
- [SASS counts](../../../probes/pro6000/logs-016/sass-counts.json), [SASS](../../../probes/pro6000/logs-016/sass.log), [NCU permission failure](../../../probes/pro6000/logs-016/ncu_probe.json), [r1 failure](../../../probes/pro6000/logs-016/execution-r1-fail.log), [source hashes](../../../probes/pro6000/logs-016/local-hashes.json).
- Public PTX symbols: `stmatrix.sync.aligned.m8n8.x4.shared.b16`, its `.trans` form, `ldmatrix.sync.aligned.m8n8.x4.shared.b16`, its `.trans` form, `clock64`.
