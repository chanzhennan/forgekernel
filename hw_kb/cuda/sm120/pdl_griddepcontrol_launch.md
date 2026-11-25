# pdl_griddepcontrol_launch — dependent-kernel launch and wait

## Purpose

Permit a dependent kernel's independent prologue to start before its producer exits, while preserving the producer-data dependency through `griddepcontrol.wait`.

## When needed (trigger)

Two kernels run back-to-back and launch gap matters. Distinguish early consumer prologue execution from permission to read unfinished producer data; the wait must precede those reads.

## Minimal runnable example

Use complete [pdl_ilp_rmem.cu](../../../probes/pro6000/pdl_ilp_rmem.cu), `pdl_producer_k`, `pdl_consumer_k` and `run_pdl_pair`, with [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py). Source pins `-arch=sm_120 -lineinfo`. Producer uses `griddepcontrol.launch_dependents`; consumer executes `griddepcontrol.wait` with memory clobber before dependent reads and launches through `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization=1`.

```sh
work=$(mktemp -d /tmp/fk-sm120-pdl-rmem.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/pdl_ilp_rmem.cu probes/pro6000/run_pdl_ilp_rmem.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py src/forgekernel/card_template/eval/timing.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_pdl_ilp_rmem.py"
```

This reproduces the complete four-group probe, not only PDL; fresh directories preserve logs. CUDA13/PyTorch2.14.1+cu130, single visible SM120 card.

## Observations

SASS contains PREEXIT×1 in triggered producer variants and ACQBULK×1 in waiting consumer. Each of four modes checks32768 output elements with max_diff0. In the timestamp test producer writes half, optionally triggers early, spins300000 cycles, then finishes remaining writes. Consumer records its prologue before wait. Five timestamp measurements give the following median differences (consumer prologue minus producer end):

| Mode | Gap ns | Individual gap samples ns |
|---|---:|---|
| Plain launch | +2240 | 2592,1408,2240,2240,2208 |
| End trigger + wait + attribute | +128 | 96,128,96,128,128 |
| Early trigger + wait + attribute | -129856 | -129856,-130080,-130592,-129312,-129696 |
| Instructions present, numAttrs=0 | +2240 | 2336,2240,1216,1600,3136 |

Negative gap demonstrates overlap of consumer prologue with producer lifetime, not early dependent reads. The `%globaltimer` observation is distinct from no-spin original paired timing at4194304 floats (16MiB/tensor):

| Candidate | Repeat | Same-pair plain device μs | Candidate device μs | Device ratio |
|---|---:|---:|---:|---:|
| End trigger | 0 | 116.81376 | 114.99872 | 1.01578 |
| End trigger | 1 | 116.73664 | 115.09056 | 1.01430 |
| Early trigger | 0 | 116.87872 | 114.91168 | 1.01712 |
| Early trigger | 1 | 115.39712 | 113.34560 | 1.01810 |

Original `measure_paired`/`paired_performance` ABBA comparisons pass host-bound checks (~.050–.053, threshold .5). Compare each candidate with its own paired baseline; the last plain measurement is115.39712μs, not116.74. No claim that the artificial-spin overlap equals the no-spin performance saving.

## Gotchas

- The launch attribute is part of the tested contract; numAttrs0 did not overlap in this test despite emitted instructions.
- Triggering dependents does not publish all remaining producer data by itself. Retain the consumer wait before dependent accesses.
- Tested fixed shapes/stream and guarded two-kernel sequence do not prove arbitrary dependency graphs, cache policy, cross-stream order or universal speedup.
- No sanitizer or dynamic-counter attribution; globaltimer gaps and paired device timing are different windows. Existing services remained resident.

## Sources

- [Source](../../../probes/pro6000/pdl_ilp_rmem.cu), [driver](../../../probes/pro6000/run_pdl_ilp_rmem.py), [results](../../../probes/pro6000/logs-018/results.json), [SASS counts](../../../probes/pro6000/logs-018/sass-counts.json), [run log](../../../probes/pro6000/logs-018/execution.log), [hashes](../../../probes/pro6000/logs-018/local-hashes.json).
- Public interfaces: `griddepcontrol.launch_dependents`, `griddepcontrol.wait`, `cudaLaunchKernelEx`, `cudaLaunchAttributeProgrammaticStreamSerialization`, `%globaltimer`; original timing APIs `measure_paired`, `paired_performance`.
