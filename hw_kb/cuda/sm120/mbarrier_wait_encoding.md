# mbarrier_wait_encoding — no-hint try_wait, hinted try_wait and test_wait

## Purpose

Choose and inspect a CTA-local mbarrier wait encoding separately from its phase contract. The no-hint `try_wait` loop is the preferred spelling for the tested SM120 two-slot waiting ring.

## When needed (trigger)

A ring really waits for producers, or SASS contains unexpected `NANOSLEEP.SYNCS`. Do not predict its wait cost solely from an already-completed fast-path benchmark.

## Minimal runnable example

Use the complete [arch_boundary_sync.cu](../../../probes/pro6000/arch_boundary_sync.cu) helpers `mbar_wait_try_nohint`, `mbar_wait_try_hint1000`, `mbar_wait_test_spin`, and the tested fast-path/ping-pong kernels. Full driver and reproduction staging are in [elect_one](elect_one.md). The tested no-hint helper is:

```cpp
__device__ __forceinline__ void mbar_wait_try_nohint(uint64_t* bar, uint32_t parity) {
  uint32_t a = smem_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT_NH:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT_NH;\n"
      "}\n" :: "r"(a), "r"(parity) : "memory");
}
```

The full source supplies `smem_u32`, aligned barriers and initialization. Hint mode adds operand 1000 to try_wait; spin mode uses `mbarrier.test_wait.parity.shared::cta.b64`. Do not omit the surrounding ring ownership/publication logic.

## SASS and measured cycles

Twenty measured launches; completed fast-path uses 1024 iterations, two-slot producer/consumer uses 512 handshakes, 1 or 32 CTAs. Cycles are complete probe intervals including control, arrival, shared transfer and scheduling, not an isolated instruction latency.

| Encoding | Full-function key SASS (fast / ring) | Fast cycles/wait | Ring 1 CTA cycles/handshake | Ring 32 CTAs cycles/handshake |
|---|---|---:|---:|---:|
| try_wait, no hint | SYNCS.PHASECHK.TRANS64.TRYWAIT×10 /20; NANOSLEEP×0 | 64.19 | 119.55 [119.55,119.55] | 119.55 [119.55,119.55] |
| try_wait, hint1000 | TRYWAIT×10 /10; NANOSLEEP.SYNCS×5 /10; PHASECHK×5 /10 | 64.19 | 168.16 [168.16,168.16] | 168.17 [168.14,168.19] |
| test_wait spin | SYNCS.PHASECHK.TRANS64×5 /10; TRYWAIT×0; NANOSLEEP×0 | 121.19 | 150.61 [150.61,150.61] | 150.62 [150.62,150.62] |

Hinted SASS includes predicated `NANOSLEEP.SYNCS 0x3e8` then `SYNCS.PHASECHK.TRANS64`. Equal hinted/no-hint fast-path cost did not predict the waiting-ring outcome. No-hint is about 1.26× faster than test_wait and 1.41× faster than hinted try_wait in these ring measurements. Use no-hint as the tested ring default; this is not proof that every SM120 wait must use it or that one-shot polling has the same ranking.

Producer/consumer medians for 1 CTA: no-hint119.34/119.76, hint167.87/168.46, spin150.32/150.90. At 32 CTAs:119.35/119.77,167.88/168.47,150.33/150.91. All numeric contracts passed; zero LDL/STL.

## Gotchas

- Fresh count-one barrier parity: before arrive 1=true/0=false; after arrive 0=true/1=false. In a two-slot ring, first full wait is parity0 and toggles on reuse; the initially empty side uses the complementary completed-phase convention in the source.
- Wait spelling cannot fix wrong arrival count, phase or missing byte accounting. Do not transfer timings to remote/cluster barriers or a different producer schedule without measurement.
- SASS counts are static, including compiler duplication, not counts of runtime polls. A 1000ns hint operand is not an observed fixed 1000ns pause on every invocation.
- No sanitizer/NCU or whole-kernel speedup test. Fixed successful schedules are not a proof of arbitrary race freedom or universal optimal waiting policy.

## Sources

- Certified [source](../../../probes/pro6000/arch_boundary_sync.cu), [driver](../../../probes/pro6000/run_arch_boundary_sync.py), [results](../../../probes/pro6000/logs-015/results.json), [run log](../../../probes/pro6000/logs-015/execution.log): `PROBE PASS max_diff=0.0`.
- [SASS](../../../probes/pro6000/logs-015/sass.log), [static counts](../../../probes/pro6000/logs-015/sass-counts.json), [verdict audit](../../../probes/pro6000/logs-015/parser-audit.log).
- Public PTX interfaces: `mbarrier.try_wait.parity.shared::cta.b64`, `mbarrier.test_wait.parity.shared::cta.b64`, `mbarrier.arrive.shared::cta.b64`.
