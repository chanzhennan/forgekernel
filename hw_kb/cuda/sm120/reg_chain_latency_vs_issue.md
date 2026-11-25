# reg_chain_latency_vs_issue — FP32 FMA dependency depth versus issue width

## Purpose

Use a single inline-assembly clock loop to observe how changing the number of independent FP32 accumulators changes the amortized cycles per round on the certified SM120 probe.

## When needed (trigger)

Use when a register-chain experiment must distinguish one dependent accumulator from four or sixteen independent accumulators while keeping the 16-FFMA body and feedback/control structure visible in SASS. Treat the readings as this probe's control-inclusive cycle observations, not as pure FFMA latency, full-SM throughput or a nanosecond conversion.

## Minimal runnable example

The complete certified source is [reg_chain.cu](../../../probes/pro6000/reg_chain.cu), with 32/128-thread launch, four chain variants, runtime-zero feedback and full output checks. The complete driver is [run_reg_chain.py](../../../probes/pro6000/run_reg_chain.py); it performs warmup, alternating variant order and seven measured launches per condition. The source is an independent scalar FP32 implementation, not an unpublished probe copied from another architecture.

For exact reproduction use the full linked source: its first-line compile annotation is `// fk-cuda-cflags: -arch=sm_120 -lineinfo`. It places the scoped loop, escaped `%%clock64` reads, `.pragma "nounroll"` and runtime-zero feedback in one `asm volatile` block. No abbreviated replacement code is certified here.

```sh
work=$(mktemp -d /tmp/fk-sm120-reg-chain.XXXXXXXX)
mkdir "$work/builder"
cp probes/pro6000/reg_chain.cu probes/pro6000/run_reg_chain.py "$work/"
cp src/forgekernel/card_template/eval/leaderboard.py "$work/builder/"
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=1 FK_KERNEL_BUILD_DIR="$work/build" \
  python -u "$work/run_reg_chain.py"
```

The original builder uses `-O3 --use_fast_math -arch=sm_120 -lineinfo`; compile and run are independently bounded to 180/60 seconds. Use a fresh directory because stage logs are exclusive-created.

## Certified observation

- Probe 011 ran on compute capability 12.0, GPU UUID `GPU-2e3954e8-8587-ad4e-279d-cd821ac37375`, CUDA 13 / PyTorch 2.14.1+cu130. It completed 192 calls including warmups and checked 245760 output elements with zero error.
- Each measured body has 16 FP32 FFMA and four feedback/control instructions (`UIADD3`, `ISETP`, `LOP3`, `BRA`); SASS has no `LDL`/`STL`. The static body is not a pure-FMA loop.
- At `reps=4096`, cycles/round are medians over seven launch measurements (range shown is the min/max of those per-launch warp medians):

| Threads/CTA | 1 chain | 4 chains | 16 chains |
|---|---:|---:|---:|
| 32 | 76.1548 [76.1545, 76.1558] | 31.1548 [31.1543, 31.1560] | 30.1545 [30.1538, 30.1555] |
| 128 | 76.3083 [76.3032, 76.3284] | 31.3237 [31.3087, 31.3262] | 30.3091 [30.3071, 30.3303] |

These are cycles per loop round, with 16 FFMA plus control/feedback, not cycles per intrinsic. The 128-thread values use a warp median and do not establish an SM-wide peak or warp-to-SMSP mapping.

## Gotchas

- The empty-control variant is optimized away by ptxas: its SASS has adjacent clock reads and no loop. It measures a timestamp read baseline only; it is not isomorphic loop overhead and must not be subtracted from the measured chain as if it were.
- The feedback uses runtime `z=0` to constrain cross-round transformation; it does not make the variants pure independent-throughput tests. Do not call the 4/16-chain results full-SM issue bandwidth.
- Static SASS counts are not NCU dynamic executed-instruction counts. NCU was not run.
- Only one host clock sample was obtained around the short probe; it is not synchronized to the device timestamp interval. Do not convert these cycles to nanoseconds or assume clock stability over the loop.
- Scope is one CTA, 32 or 128 threads, 16 FP32 values/thread, `reps` 256/1024/4096, chains 0/1/4/16 and exact small integer inputs. Other FP values, dtypes, shapes, occupancy, register pressure and production operators are not certified.
- Sanitizer was not run. The output and parser checks do not constitute arbitrary memory-safety validation.
- The full probe is an independent scalar implementation. No measurement or cycle number is inherited from another architecture.

## Sources

- Certified probe: [CUDA source](../../../probes/pro6000/reg_chain.cu), [driver](../../../probes/pro6000/run_reg_chain.py), [run log](../../../probes/pro6000/logs-011/execution.log): `PROBE PASS max_diff=0.0`.
- [Cycle results](../../../probes/pro6000/logs-011/results.json), [SM120 SASS](../../../probes/pro6000/logs-011/sass.log), [static opcode counts](../../../probes/pro6000/logs-011/sass-counts.json), [parser audit](../../../probes/pro6000/logs-011/parser-audit.log), [source hashes](../../../probes/pro6000/logs-011/local-hashes.json).
- Public CUDA interfaces used: inline PTX `fma.rn.f32`, `%clock64`, `.pragma "nounroll"`, `cudaMalloc`, `cudaMemcpy`, `cudaDeviceSynchronize`, `cudaFree`.
