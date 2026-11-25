# SM120 interface index — CUDA mode

This tree contains target-GPU-certified CUDA mechanisms and explicitly labeled architecture-neutral methodology transcriptions; methodology is not new SM120 hardware certification. Select language `cuda-sol` and `kb_arch = "sm120"`; CUDA runs read this tree, not another architecture or language tree. A missing entry is not evidence that a mechanism is unsupported.

## Look up by symptom first

| What you see / what you are about to do | Look first at |
|---|---|
| Writing a multi-contract CUDA probe, candidate sweep, double-edge mapping, or a rung hangs | [gpu_probe_ladder](gpu_probe_ladder.md): process isolation, digest, fact/verdict split and SM120 `-arch=sm_120` flags |
| Shared-memory wavefronts/bankconf are over a line and you need to distinguish volume from conflict | [smem_traffic_triage](smem_traffic_triage.md): four-quadrant diagnosis and the SM120 NCU permission boundary |
| Copy contiguous float32 data in 16-byte chunks; either pointer may be misaligned, or the size is not divisible by four | [vectorized_global_copy](vectorized_global_copy.md): check both pointer alignments, use float4 only on the aligned path, scalar tail and full scalar fallback |
| Comparing scalar and float4 copy timings; tiny copies look host-bound or cached results look like DRAM bandwidth | [Independent paired timing observation](vectorized_global_copy.md#independent-paired-timing-observation): separate 008 source, valid large hot-cache case only; no inherited sanitizer coverage |
| Exchange shared values across warps within a 128-thread block; partial-block lanes may be read by active lanes | [shared_exchange_barrier](shared_exchange_barrier.md): initialize all published slots and reach the block barrier unconditionally; two certified layouts |
| Exchange registers within a warp or sum a warp's values with a partial logical tail | [warp_shuffle_full_mask](warp_shuffle_full_mask.md): full physical-warp participation, zero padding, indexed exchange and shuffle-down sum |
| Copy a full aligned global tile into shared memory, then consume another thread's chunk | [cp_async_full_tile](cp_async_full_tile.md): 16-byte cp.async per thread, commit/wait0 then unconditional CTA barrier |
| Issue one FP16 matrix multiply with FP32 C/D through a public warp API, without hand-constructing fragments | [wmma_fp16_fp32](wmma_fp16_fp32.md): one full warp, m16n16k16, A row/B column, ldm16 |
| Compare one dependent FP32 FMA chain with 4/16 accumulator chains; static loop has 16 FFMA and feedback/control | [reg_chain_latency_vs_issue](reg_chain_latency_vs_issue.md): read control-inclusive cycles/round; empty-control baseline is not isomorphic overhead |
| Exp2/packing/scaling overlaps poorly, or packed FP32 PTX emits scalar FFMA and MOV | [mufu_f2fp_ffma2_issue_overlap](mufu_f2fp_ffma2_issue_overlap.md): measured MUFU/F2FP/HFMA2 and scalarized FP32-pair cycles, pairwise overlap and 2:1:1 segments |
| Need bf16x2 packing order, RN ties, subnormal or selected NaN bit results | [N2 packing](mufu_f2fp_ffma2_issue_overlap.md#n2-bitwise-bf16-packing): eight bitwise cases, not an arbitrary-input policy proof |
| Each thread already owns 32 contiguous bytes; need native 256-bit accesses, alignment fallback or paired timing against 2×128 | [gmem_256bit_ldg_stg](gmem_256bit_ldg_stg.md): six lowering paths, 32B guards, fixed-ownership paired observations |
| Hand-written m16n8k16 tile mapping is wrong, HMMAs share accumulators, or LDS-to-MMA feeding adds MOV | [mma_sync_hmma_run_register_feed](mma_sync_hmma_run_register_feed.md): FP16/BF16 mapping, distance ledger, quad feed and 64B/80B pitch comparison |
| Need one issuer or barrier initializer per CTA, not per warp | [elect_one](elect_one.md): outer warp predicate, election and publication contracts |
| Wait loop has NANOSLEEP or a ring really waits for producer completion | [mbarrier_wait_encoding](mbarrier_wait_encoding.md): no-hint try_wait is fastest in the tested ring, preserve parity |
| Bulk gather into local shared memory adds CALL address handling | [cp_async_bulk_1d_mbarrier_gather](cp_async_bulk_1d_mbarrier_gather.md): tested CTA scope avoids cluster-spelling calls |
| Porting tcgen05/TMEM/UMMA to SM120 or sm_120a | [Compile-target boundary](cp_async_bulk_1d_mbarrier_gather.md#compile-target-boundary-do-not-emit-tcgen05tmem-here): tested alloc/mma rejected; generate certified mma.sync instead |
| Matrix store/load transpose permutes fragments or misaligns row addresses | [SW128 matrix atoms](smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md): 24 bijections, B-operand closure, 16B row-address trap |
| Merge-face LDS.128 is expensive at 256B pitch | [Read map](merge_face_lds128_read_map.md): P64/P68/chunk maps, image-check and writer-ownership limitations |
| SW64 row publication uses narrow stores | [Store width](smem_sw64_row_face_store_width.md): scalar/vector comparison, independent warp faces, first-four-face readback scope |
| Dynamic shared window unexpectedly uses generic LD.E/ST.E | [Shared-address provenance](smem_shared_window_lds_addressing.md): pointer-offset/aligned-declaration/explicit PTX alternatives |
| Many zero writes precede HMMA; tempted to clamp invalid rows | [LDG prologue](ldg_prologue_mov_cctl.md): measured slower clamp and invalid-B reduction counterexample |
| Mask spelling adds FMA arithmetic or bitmask source becomes FSEL | [Branch-free selection](branch_free_select_mask.md): full downstream codegen/cycle comparisons |

| Dependent kernel launch gap or premature reads after early trigger | [PDL launch/wait](pdl_griddepcontrol_launch.md): PREEXIT/ACQBULK, launch attribute, globaltimer versus paired timing |
| Moving register scaling around bar.arrive has no effect, max/byte flags lower poorly | [Softmax segments](softmax_segment_ilp.md): identical handoff SASS, FMNMX and aligned loads; relative-error boundary |
| Low REG but runtime-indexed array has STACK/LDL/STL | [Runtime local frame](rmem_array_runtime_index_local_frame.md): equal-work cursor/unroll fixes and distinct peek counterexample |
| BF16 widening remains live or register cap unexpectedly spills | [Transient widening](rmem_bf16_widen_transient.md): hoisting/merging observations and negative cap result |

| TMA descriptor passing or local tensor load adds CALL/stack | [TMA descriptor](tma_param_desc_inline_ptx.md): grid-constant and GMEM-acquire paths, CTA versus cluster lowering |
| Flat TMA box or SW128 inner span is rejected by encoder | [Box rank](tma_flat_restage_box_rank.md): exact API errors and3D folded2048-element run |
| Ring modulo/slot bookkeeping costs or nondivisible K | [Rolled ring](mbarrier_ring_rolled_loop.md): S3/S4 modulo versus counter, K23 checks |
| Ring unrolling expected to make barrier addresses immediate | [Unrolled ring](mbarrier_ring_unrolled_const_addr.md): round versus fixed K24, code-size tradeoff |
| Persistent queue needs dynamic work claiming | [CLC queue](cluster_launch_control_work_queue.md):2048 exactly-once items, observed188 launched CTAs |
| FP8 (`m16n8k32`), MXFP8 (`m16n8k32`), or NVFP4 (`m16n8k64`) block-scaled `mma.sync` fails to compile under `-arch=sm_120a` | [FP8/FP4 block-scaled mma.sync](mma_sync_fp8_fp4_blockscaled.md): must use `-gencode=arch=compute_120a,code=sm_120a`, NVFP4 uses `.scale_vec::4X`, `QMMA`/`OMMA` distance `D` timings |
| Producer/consumer warps need split register quotas (`setmaxnreg.dec`/`inc`) | [Warp specialization](warp_specialization.md): requires `-gencode=arch=compute_120a,code=sm_120a` (`USETMAXREG`), 2-slot `mbarrier` + `cp.async.bulk.shared::cta` ring |
| Gathering 4 indexed rows into SW128 shared memory with hardware OOB zero-fill | [TMA gather4](tma_gather4_indexed_rows.md): box `{64, 1}`, `.shared::cta` (`UTMALDG.2D.GATHER4`, `CALL=0`), OOB zero-fill verified |

## Sanitizer coverage

Probe 007 supplemented the same existing binaries/fixed cases: 002 memcheck; 003/005 memcheck+racecheck+synccheck; 004/006 memcheck+synccheck. All 11 tool runs exited 0 with zero errors (racecheck also zero warnings), and numerical probes passed. See each recipe for logs. This is not arbitrary-input safety, initcheck coverage or performance certification.

## Certified entries

Probe 021 adds [FP8/MXFP8/NVFP4 block-scaled mma.sync](mma_sync_fp8_fp4_blockscaled.md), [warp_specialization](warp_specialization.md), and [tma_gather4_indexed_rows](tma_gather4_indexed_rows.md): 27 fixed cases `max_diff=0.0`, 3-target compile matrix (`-gencode=arch=compute_120a,code=sm_120a` required for `setmaxnreg`/MXFP8/NVFP4; `tcgen05` rejected on all three), no sanitizer or end-to-end throughput claim.

Probe019 adds [TMA descriptors](tma_param_desc_inline_ptx.md), [box rank](tma_flat_restage_box_rank.md), [rolled](mbarrier_ring_rolled_loop.md)/[unrolled](mbarrier_ring_unrolled_const_addr.md) rings and [CLC queue](cluster_launch_control_work_queue.md). Fixed outputs pass; cluster-scope call/frame and running-counter negative timing retained. No sanitizer or universal occupancy/performance claim.

Probe018 adds [PDL](pdl_griddepcontrol_launch.md), [softmax segments](softmax_segment_ilp.md), [runtime local frames](rmem_array_runtime_index_local_frame.md) and [BF16 transient widening](rmem_bf16_widen_transient.md). Fixed evidence only: ILP four-chain relative error3.236466e-5 (absolute.05298), Fact P distinct workload, static widen metric not exact semantic count; no sanitizer or universal gain.

Probe017 adds [shared addressing](smem_shared_window_lds_addressing.md), [LDG prologue](ldg_prologue_mov_cctl.md) and [select mask](branch_free_select_mask.md): fixed-output equality, static codegen and cycle observations; no NCU, sanitizer or universal speedup claim. Clamp is a negative result in the tested workloads.

Probe 016 adds [matrix atoms/SW128](smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md), [merge-face read maps](merge_face_lds128_read_map.md), and [SW64 store width](smem_sw64_row_face_store_width.md): fixed output checks PASS, cycle/static-SASS observations only; NCU unavailable (`ERR_NVGPUCTRPERM`), no sanitizer or dynamic conflict counts. See ownership/readback limitations before reusing timing kernels.

Probe 015 adds [elect_one](elect_one.md) (five contracts/parity), [mbarrier_wait_encoding](mbarrier_wait_encoding.md) (fast-path and two-slot waiting ring) and [cp_async_bulk_1d_mbarrier_gather](cp_async_bulk_1d_mbarrier_gather.md) (92160 elements, zero error, scope SASS). Its compiler rejection matrix is compile-only evidence; no sanitizer or universal wait-policy/performance claim.

| Entry | Evidence | Scope |
|---|---|---|
| ✅ vectorized_global_copy | Probe 002: `PROBE PASS max_diff=0.0`, 304 samples / 265936 elements; SM120 SASS `LDG.E.128` / `STG.E.128` | Correctness and emitted instructions only; no performance claim |
| ✅ shared_exchange_barrier | Probe 003: `PROBE PASS max_diff=0.0`, 132 samples / 100878 elements; SM120 SASS `STS` → `BAR.SYNC.DEFER_BLOCKING` → `LDS` | 128-thread block, two layouts / three permutations; no padding-performance claim |
| ✅ warp_shuffle_full_mask | Probe 004: `PROBE PASS max_diff=0.0`, 66 samples / 50439 input / 34161 output elements; SM120 `SHFL.IDX` / `SHFL.DOWN` | Full mask, complete physical warps, exact integer float32 inputs; no performance claim |
| ✅ cp_async_full_tile | Probe 005: `PROBE PASS max_diff=0.0`, 10 samples / 31744 elements; `LDGSTS.E.128` / group dependency sequence / CTA barrier / `LDS.128` | 128 threads, aligned full 2048-byte tile, one group; no TMA or overlap/performance claim |
| ✅ wmma_fp16_fp32 | Probe 006: `PROBE PASS max_diff=0.0`, 23 tiles / 5888 outputs; `HMMA.16816.F32` | Public WMMA m16n16k16 FP16/FP32 and exact small-integer cases; no hand-written PTX mapping or performance claim |
| ✅ reg_chain_latency_vs_issue | Probe 011: `PROBE PASS max_diff=0.0`, 192 calls / 245760 outputs; 16 FFMA + feedback/control, no LDL/STL | 32/128 threads, 1/4/16 chains, control-inclusive cycles/round; no NCU, ns, full-SM or pure-latency claim |
| ✅ mufu_f2fp_ffma2_issue_overlap | Probe 012: `PROBE PASS max_diff=5.960464e-08`, 240 calls / 737280 outputs + 8 bitwise pack cases; 16 kernels, no spills | SM120-specific scalarized FP32-pair vs native HFMA2, mixed overlap ledger; no NCU attribution, sanitizer or end-to-end claim |
| ✅ gmem_256bit_ldg_stg | Probe 013: `PROBE PASS max_diff=0.0`, 114 aligned +28 offset cases, 206371 elements; native .256, six kernels/no spills | 32B/thread ownership, 32B alignment and guarded fallback; paired 16/56MiB observations, no sanitizer or DRAM peak claim |
| ✅ mma_sync_hmma_run_register_feed | Probe 014: `PROBE PASS max_diff=0.0`, 150 tiles /19200 outputs; HMMA/LDSM and static feed/distances | Numeric mapping and separate cycle facts; nominal SMSP normalization, no NCU bank-conflict or saturation proof |
