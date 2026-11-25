# Triaging SM120 shared-memory traffic: volume versus conflict

> **Certification source: methodology transcribed from the CuTe DSL mode knowledge base (the same-named entry in `hw_kb/cutedsl/sm100`, obtained on sm90, not re-checked in CUDA mode).** The four-quadrant diagnosis is a language-independent reading recipe, not a transfer of SM100 measurements or a new mechanism certification.

**This is a reading recipe, not a mechanism recipe**: separate excess transfer volume from address-replay/conflict symptoms before choosing a swizzle or padding change.

## Why it exists

Shared-memory health criteria often observe wavefronts above a line but do not distinguish more bytes/instructions from replays. Swizzling a volume increase is a wrong first fix. Always record read and write sides independently.

## Triage matrix

Anchor the table on the same-shape NCU signature when counters are available:

| wavefronts | bankconf | Type | Pathology | Lever |
|---|---|---|---|---|
| over line | also over (roughly ≥3× reference) | conflict-type | wrong swizzle/pitch/atom member or replay | address XOR/pitch and matching write/read atom members |
| over line | clean or same order | volume-type | split/narrow/repeated transfers or an extra register↔shared relay | inspect SASS source of MMA operands, access width and repeated stores/loads |
| within target | over line | mild conflict-type | replay with normal volume | conflict levers, lower priority than volume branch |
| within target | within target | healthy | — | — |

Similar read/write inflation suggests an extra relay; write-only inflation suggests split/repeated stores. The table is a diagnosis hypothesis, not a counter reading.

## SM120 evidence and permission boundary

The current Pod's NCU probe returns `ERR_NVGPUCTRPERM`; no hardware counter values are available. For this environment, use `%clock64` under identical inputs, launch geometry, compiler flags and repetitions, and static SASS as a bounded comparison. Do not label clock differences as measured bank-conflict counts, wavefront counts, pipe utilization or whole-kernel speedups.

Validated SM120 examples to inspect:

- [Matrix atoms/SW128](smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md): STSM/LDSM transpose mapping, 128B-pitch SW128 versus unswizzled clock observations, and the 16B row-address alignment trap.
- [Merge-face LDS.128](merge_face_lds128_read_map.md): P64/P68/chunk maps. P64 is conflict-prone by address pattern; P68 and chunk map are faster in the fixed clock probe. Its 256-thread repeated same-value initialization and image-only readback are not race-free certification.
- [SW64 store width](smem_sw64_row_face_store_width.md): narrow scalar versus STS.128 observations with independent warp faces; readback checks the first four faces only.
- [016 report](../../../docs/pro6000/benchmarks/016-smem-atoms-swizzle.md): exact NCU permission error, failed r1/r2 history and successful r3 evidence.

These entries establish fixed implementation observations. They do not replace NCU for an exact causal counter diagnosis, and their timing kernels are not production operators.

## Requirements on a health criterion

Whenever an `smem_wavefronts`/bankconf criterion is used, provide both branches in its causal table and inspect both read/write sides. If NCU is unavailable, state the missing evidence and use SASS/address analysis only as a hypothesis; do not silently convert a clock proxy into a counter.

## Gotchas

- Keep source and destination swizzles/pitches paired; an atom `.trans` choice and its complementary read/write layout are one contract.
- First validate addresses and byte alignment. In the SM120 matrix-atom probe, using an 8-byte rather than 16-byte row-block offset caused a hardware misaligned-address failure.
- Separate ownership/race correctness from a readback of repeated values. A duplicate writer can pass an image equality check while remaining an invalid general pattern; run racecheck when permission permits.
- Static SASS counts are not dynamic wavefront or bankconf readings. NCU exit failure is evidence of unavailable instrumentation, not evidence of zero conflicts.

## Sources

- Methodology provenance: [CuTe DSL triage](../../cutedsl/sm100/smem_traffic_triage.md), transcribed as a diagnosis method only.
- SM120 fixed probes: [matrix/SW128](smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md), [merge-face](merge_face_lds128_read_map.md), [SW64 store](smem_sw64_row_face_store_width.md), [016 report](../../../docs/pro6000/benchmarks/016-smem-atoms-swizzle.md), [NCU permission JSON](../../../probes/pro6000/logs-016/ncu_probe.json).
