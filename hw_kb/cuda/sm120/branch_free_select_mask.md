# branch_free_select_mask — inspect the compiled selection and downstream loop

## Purpose

Compare selection spellings under fixed FMA and min/max downstream recurrences without converting a boolean into unnecessary floating-point arithmetic.

## When needed (trigger)

A mask selector is suspected of contention with FMA work, or a hand-written bitmask is expected to remain integer LOP3. Inspect full emitted loops: the compiler may canonicalize distinct source forms or optimize their downstream recurrences differently.

## Minimal runnable example

The full tested `select_mask_k<kForm,kDown>` and binding are in [codegen_lowering_opts.cu](../../../probes/pro6000/codegen_lowering_opts.cu); [driver](../../../probes/pro6000/run_codegen_lowering_opts.py) supplies fixed masks/park values and compares outputs. Reproduction command is in [shared addressing](smem_shared_window_lds_addressing.md). The tested PTX select is:

```cpp
asm("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\tselp.f32 %0, %2, %3, p;\n\t}"
    : "=f"(y) : "r"(b), "f"(x[c]), "f"(park));
```

Other forms are C++ `b ? x[c] : park`, bitwise `(xb & (0u-b)) | (pb & ~(0u-b))`, and `fmaf(x[c],float(b),(1.0f-float(b))*park)`. Fixed data keeps b in0/1; no NaN/Inf semantic equivalence is asserted.

## Measured table

512 iterations,16 columns/iteration,15 launches,128/256 threads. Outputs are per-thread sums of16 final columns and match the C++ ternary variant with zero error; this is not a check of every intermediate value or arbitrary floating-point data.

| Form | Whole static instructions FMA/ALU | FSEL / I2F / FMA-family count (FMA downstream) | FMA cycles per iteration (128T /256T) | Min/max cycles per iteration (128T /256T) |
|---|---|---|---|---|
| C++ ternary | 312 /312 | 16 /16 /64 | 83.43 /146.33 | 82.43 /144.34 |
| PTX setp+selp | 432 /432 | 47 /16 /128 | 66.59 /110.56 | 66.58 /110.49 |
| Integer bitmask source | 312 /312 | 16 /16 /64 | 83.43 /146.33 | 82.43 /144.34 |
| Float multiply/add | 320 /320 | 0 /16 /84 | 91.38 /155.30 | 88.38 /151.31 |

The ternary and bitmask sources have matching observed opcode structures (FSEL×16), not a retained integer-only select path. Float multiply/add adds20 static FFMA/FMUL/FADD-family instructions versus ternary (64→84 for FMA,32→52 for ALU) and is slowest in these cases. PTX selp is fastest despite more whole-function static instructions; its downstream optimization/unrolling differs, so these are full-probe observations, not intrinsic selp-latency or instruction-count causality. In ALU mode PTX has FMNMX×96 versus32 for the others. All variants have BSSY0 and zero LDL/STL; absence of BSSY is not absence of loop branches.

## Gotchas

- Arithmetic blending is not bitwise selection for NaN, Inf, signed zero or arbitrary masks; the fixed numeric equality here does not justify that substitution generally.
- Static FMA-family counts are not NCU pipeline occupancy/dynamic instruction counts. Do not infer a shared execution pipe from these counts alone.
- The mask byte extraction and recurrence are part of the measured code. Different inputs, downstream arithmetic and compiler versions can change lowering and ranking.
- No sanitizer, NCU dynamic profiling, isolated selection latency or whole-operator speedup was certified.

## Sources

- [Source](../../../probes/pro6000/codegen_lowering_opts.cu), [driver](../../../probes/pro6000/run_codegen_lowering_opts.py), [results](../../../probes/pro6000/logs-017/results.json), [execution](../../../probes/pro6000/logs-017/execution.log): `PROBE PASS max_diff=0.0`.
- [SASS](../../../probes/pro6000/logs-017/sass.log), [opcode counts](../../../probes/pro6000/logs-017/sass-counts.json), [parser audit](../../../probes/pro6000/logs-017/parser-audit.log), [hashes](../../../probes/pro6000/logs-017/local-hashes.json).
- Public interfaces:`setp.ne.u32`, `selp.f32`, `__byte_perm`, `fmaf`, `fminf`, `fmaxf`, `clock64`.
