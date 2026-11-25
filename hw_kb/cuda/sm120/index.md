# SM120 interface index — CUDA mode

This tree contains target-GPU-certified CUDA mechanisms only. Select language `cuda-sol` and `kb_arch = "sm120"`; CUDA runs read this tree, not another architecture or language tree. A missing entry is not evidence that a mechanism is unsupported.

## Look up by symptom first

| What you see / what you are about to do | Look first at |
|---|---|
| Copy contiguous float32 data in 16-byte chunks; either pointer may be misaligned, or the size is not divisible by four | [vectorized_global_copy](vectorized_global_copy.md): check both pointer alignments, use float4 only on the aligned path, scalar tail and full scalar fallback |
| Comparing scalar and float4 copy timings; tiny copies look host-bound or cached results look like DRAM bandwidth | [Independent paired timing observation](vectorized_global_copy.md#independent-paired-timing-observation): separate 008 source, valid large hot-cache case only; no inherited sanitizer coverage |
| Exchange shared values across warps within a 128-thread block; partial-block lanes may be read by active lanes | [shared_exchange_barrier](shared_exchange_barrier.md): initialize all published slots and reach the block barrier unconditionally; two certified layouts |
| Exchange registers within a warp or sum a warp's values with a partial logical tail | [warp_shuffle_full_mask](warp_shuffle_full_mask.md): full physical-warp participation, zero padding, indexed exchange and shuffle-down sum |
| Copy a full aligned global tile into shared memory, then consume another thread's chunk | [cp_async_full_tile](cp_async_full_tile.md): 16-byte cp.async per thread, commit/wait0 then unconditional CTA barrier |
| Issue one FP16 matrix multiply with FP32 C/D through a public warp API, without hand-constructing fragments | [wmma_fp16_fp32](wmma_fp16_fp32.md): one full warp, m16n16k16, A row/B column, ldm16 |
| Compare one dependent FP32 FMA chain with 4/16 accumulator chains; static loop has 16 FFMA and feedback/control | [reg_chain_latency_vs_issue](reg_chain_latency_vs_issue.md): read control-inclusive cycles/round; empty-control baseline is not isomorphic overhead |

| Exp2/packing/scaling overlaps poorly, or packed FP32 PTX emits scalar FFMA and MOV | [mufu_f2fp_ffma2_issue_overlap](mufu_f2fp_ffma2_issue_overlap.md): measured MUFU/F2FP/HFMA2 and scalarized FP32-pair cycles, pairwise overlap and 2:1:1 segments |
| Need bf16x2 packing order, RN ties, subnormal or selected NaN bit results | [N2 packing](mufu_f2fp_ffma2_issue_overlap.md#n2-bitwise-bf16-packing): eight bitwise cases, not an arbitrary-input policy proof |

## Sanitizer coverage

Probe 007 supplemented the same existing binaries/fixed cases: 002 memcheck; 003/005 memcheck+racecheck+synccheck; 004/006 memcheck+synccheck. All 11 tool runs exited 0 with zero errors (racecheck also zero warnings), and numerical probes passed. See each recipe for logs. This is not arbitrary-input safety, initcheck coverage or performance certification.

## Certified entries

| Entry | Evidence | Scope |
|---|---|---|
| ✅ vectorized_global_copy | Probe 002: `PROBE PASS max_diff=0.0`, 304 samples / 265936 elements; SM120 SASS `LDG.E.128` / `STG.E.128` | Correctness and emitted instructions only; no performance claim |
| ✅ shared_exchange_barrier | Probe 003: `PROBE PASS max_diff=0.0`, 132 samples / 100878 elements; SM120 SASS `STS` → `BAR.SYNC.DEFER_BLOCKING` → `LDS` | 128-thread block, two layouts / three permutations; no padding-performance claim |
| ✅ warp_shuffle_full_mask | Probe 004: `PROBE PASS max_diff=0.0`, 66 samples / 50439 input / 34161 output elements; SM120 `SHFL.IDX` / `SHFL.DOWN` | Full mask, complete physical warps, exact integer float32 inputs; no performance claim |
| ✅ cp_async_full_tile | Probe 005: `PROBE PASS max_diff=0.0`, 10 samples / 31744 elements; `LDGSTS.E.128` / group dependency sequence / CTA barrier / `LDS.128` | 128 threads, aligned full 2048-byte tile, one group; no TMA or overlap/performance claim |
| ✅ wmma_fp16_fp32 | Probe 006: `PROBE PASS max_diff=0.0`, 23 tiles / 5888 outputs; `HMMA.16816.F32` | Public WMMA m16n16k16 FP16/FP32 and exact small-integer cases; no hand-written PTX mapping or performance claim |
| ✅ reg_chain_latency_vs_issue | Probe 011: `PROBE PASS max_diff=0.0`, 192 calls / 245760 outputs; 16 FFMA + feedback/control, no LDL/STL | 32/128 threads, 1/4/16 chains, control-inclusive cycles/round; no NCU, ns, full-SM or pure-latency claim |
| ✅ mufu_f2fp_ffma2_issue_overlap | Probe 012: `PROBE PASS max_diff=5.960464e-08`, 240 calls / 737280 outputs + 8 bitwise pack cases; 16 kernels, no spills | SM120-specific scalarized FP32-pair vs native HFMA2, mixed overlap ledger; no NCU attribution, sanitizer or end-to-end claim |
