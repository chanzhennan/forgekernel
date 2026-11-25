# smem_sw64_row_face_store_width — scalar versus vector stores into SW64

## Purpose

Compare sixteen scalar word stores with four 16-byte stores when each lane owns one 64-byte shared-memory row.

## When needed (trigger)

A row-face publication stage issues many narrow STS operations. Check whether contiguous words can be published as STS.128 under the same byte layout rather than changing numerical data or lane ownership.

## Minimal runnable example

Use tested `sw64_store_width_k<kWide>` in [smem_atoms_swizzle.cu](../../../probes/pro6000/smem_atoms_swizzle.cu) and [driver](../../../probes/pro6000/run_smem_atoms_swizzle.py); reproduction staging is in [matrix atom exchange](smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md).

The SW64 byte map is `off ^ (((off>>7)&3u)<<4)`. Lane is row, pitch64B. Narrow writes address `sw64(lane*64+j*4)` for j=0..15 with `st.shared.u32`; wide writes address `sw64(lane*64+c*16)` for c=0..3 with `st.shared.v4.b32`. Each warp has a separate 512-word face in the successful r3 source; values encode warp, lane, word and iteration. Use its alignment and synchronization unchanged.

## Observations

512 iterations, 15-launch medians, clock64 intervals include address/value arithmetic and warp synchronization.

| Store spelling | 128T cycles/iter | 256T cycles/iter | Relative speed 128/256 | Whole-function static SASS |
|---|---:|---:|---|---|
| 16×st.shared.u32 per iteration | 240.14 | 480.32 | 1 /1 | 136 total; STS×14,STS.64×1,LOP3×16,IADD3×43 |
| 4×st.shared.v4.b32 per iteration | 70.34 | 128.71 | 3.41 /3.73 | 432 total; STS.128×60,LOP3×21,IADD3×105 |

The source-level 16 scalar stores are not literally sixteen scalar SASS operations in every compiled body: ptxas combines some writes. Full-function counts include unrolling/setup, not dynamic counts. All nine probe kernels have zero LDL/STL.

The first four warp faces, totaling 2048 words, match bitwise across narrow/wide implementations. At 256 threads all eight warps are timed and have independent storage, but only the first four faces are copied out and checked; do not claim output certification for all eight faces.

## Gotchas

- NCU permission probe failed with exit1 `ERR_NVGPUCTRPERM`. The narrow 4-way/conflict-free-wide descriptions are address-pattern analysis, not NCU-measured wavefront/bank-conflict counts. Cycle ratios belong to the complete implementations.
- Failed r2 reused four faces via `(warp&3)` at 256 threads; different warp-tagged values raced and failed readback. Successful r3 gives every warp its own 512 words. Preserve that ownership fix; old failed logs remain available.
- Narrow and wide values must be contiguous within each 16-byte atom, and the atom address must stay aligned. No arbitrary pitch, sparse writes, dtype or stride contract is certified.
- No sanitizer, dynamic-counter measurement, isolated store latency or whole-operator speedup test was performed. Fixed 2048-word equality does not prove all schedules safe.

## Sources

- [Certified r3 source](../../../probes/pro6000/smem_atoms_swizzle.cu), [driver](../../../probes/pro6000/run_smem_atoms_swizzle.py), [results](../../../probes/pro6000/logs-016/results.json), [success log](../../../probes/pro6000/logs-016/execution.log): `PROBE PASS max_diff=0.0`.
- [Static SASS counts](../../../probes/pro6000/logs-016/sass-counts.json), [NCU permission failure](../../../probes/pro6000/logs-016/ncu_probe.json), [r2 failure](../../../probes/pro6000/logs-016/execution-r2-fail.log), [source hashes](../../../probes/pro6000/logs-016/local-hashes.json).
- Public PTX interfaces: `st.shared.u32`, `st.shared.v4.b32`, `clock64`, `__syncwarp`, `__syncthreads`.
