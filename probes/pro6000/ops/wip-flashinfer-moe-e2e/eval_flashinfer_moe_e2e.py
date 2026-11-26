#!/usr/bin/env python3
"""End-to-end correctness, torch.profiler kernel trace, and ABBA timing of
FlashInfer cutlass_fused_moe (baseline 5-kernel/4-kernel vs load-balanced fused 3-kernel)."""
import json
import os
import statistics
from pathlib import Path

import torch
import flashinfer
from flashinfer.fused_moe import cutlass_fused_moe


def run_moe(x, topk_ids, topk_weights, fc1_w, fc2_w, fused: bool, quant_scales=None, use_fp8_block=False):
    os.environ["FLASHINFER_PRO6000_FUSED_PROLOGUE"] = "1" if fused else "0"
    return cutlass_fused_moe(
        x,
        topk_ids,
        topk_weights,
        fc1_w,
        fc2_w,
        output_dtype=torch.bfloat16,
        quant_scales=quant_scales,
        use_deepseek_fp8_block_scale=use_fp8_block,
        enable_pdl=True,
    )[0]


def profile_kernels(fn, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        fn()
        torch.cuda.synchronize()
    rows = []
    for ev in prof.events():
        if ev.device_type == torch.autograd.DeviceType.CUDA and ev.device_time_total > 0:
            rows.append((ev.name, float(ev.device_time_total)))
    return rows


def time_us(fn, warmup=8, iters=25):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) * 1000.0 / iters


def abba_pair(fn_base, fn_cand, warmup=6, iters=25, reps=3):
    base_list, cand_list = [], []
    for _ in range(reps):
        b1 = time_us(fn_base, warmup=warmup, iters=iters)
        c1 = time_us(fn_cand, warmup=warmup, iters=iters)
        c2 = time_us(fn_cand, warmup=warmup, iters=iters)
        b2 = time_us(fn_base, warmup=warmup, iters=iters)
        base_list.append(0.5 * (b1 + b2))
        cand_list.append(0.5 * (c1 + c2))
    return (
        statistics.median(base_list),
        statistics.median(cand_list),
        base_list,
        cand_list,
    )


def summarize_prologue(kernel_rows):
    prologue_keys = (
        "blockExpertPrefixSum",
        "globalExpertPrefixSum",
        "mergeExpertPrefixSum",
        "expandInputRows",
        "computeStridesTma",
        "fusedBuildExpertMaps",
    )
    matched = []
    total_prol = 0.0
    total_all = sum(t for _, t in kernel_rows)
    for name, us in kernel_rows:
        if any(k in name for k in prologue_keys):
            short = name.split("(")[0].split("::")[-1]
            matched.append({"kernel": short, "us": round(us, 3)})
            total_prol += us
    return {
        "total_cuda_us": round(total_all, 3),
        "prologue_us": round(total_prol, 3),
        "prologue_count": len(matched),
        "prologue_kernels": matched,
    }


def eval_suite(dt_name, E, t_list, H, INTER, TOPK, make_weights_fn, make_x_fn, quant_scales_fn):
    out_rows = []
    fc1_w, fc2_w = make_weights_fn(E)
    qscales = quant_scales_fn(E)
    for T in t_list:
        g_in = torch.Generator(device="cuda").manual_seed(2000 + E * 10000 + T)
        x = make_x_fn(T, g_in)
        logits = torch.randn((T, E), device="cuda", dtype=torch.float32, generator=g_in)
        topk_vals, topk_ids = torch.topk(logits, TOPK, dim=-1)
        topk_weights = torch.softmax(topk_vals, dim=-1).to(torch.float32)
        topk_ids = topk_ids.to(torch.int32).contiguous()

        y_base = run_moe(x, topk_ids, topk_weights, fc1_w, fc2_w, fused=False, quant_scales=qscales)
        y_fused = run_moe(x, topk_ids, topk_weights, fc1_w, fc2_w, fused=True, quant_scales=qscales)
        torch.cuda.synchronize()

        diff = (y_base.float() - y_fused.float()).abs()
        max_abs = float(diff.max().item())
        exact = bool(torch.equal(y_base, y_fused))
        assert max_abs == 0.0 or max_abs <= 1e-2, f"Mismatch at {dt_name} E={E} T={T}: max_abs={max_abs}"

        prof_base = summarize_prologue(
            profile_kernels(lambda: run_moe(x, topk_ids, topk_weights, fc1_w, fc2_w, fused=False, quant_scales=qscales))
        )
        prof_fused = summarize_prologue(
            profile_kernels(lambda: run_moe(x, topk_ids, topk_weights, fc1_w, fc2_w, fused=True, quant_scales=qscales))
        )

        iters = 30 if T <= 1024 else 15
        b_med, f_med, b_all, f_all = abba_pair(
            lambda: run_moe(x, topk_ids, topk_weights, fc1_w, fc2_w, fused=False, quant_scales=qscales),
            lambda: run_moe(x, topk_ids, topk_weights, fc1_w, fc2_w, fused=True, quant_scales=qscales),
            warmup=6,
            iters=iters,
            reps=3,
        )

        row = {
            "dtype": dt_name,
            "E": E,
            "T": T,
            "top_k": TOPK,
            "H": H,
            "inter": INTER,
            "exact_bit_equal": exact,
            "max_abs_diff": max_abs,
            "e2e_base_us": round(b_med, 2),
            "e2e_fused_us": round(f_med, 2),
            "e2e_delta_us": round(b_med - f_med, 2),
            "e2e_speedup": round(b_med / f_med, 4),
            "e2e_base_reps": [round(v, 2) for v in b_all],
            "e2e_fused_reps": [round(v, 2) for v in f_all],
            "prof_base": prof_base,
            "prof_fused": prof_fused,
        }
        out_rows.append(row)
        print(
            f"[{dt_name:8s} E={E:3d} T={T:4d}] exact={exact} max_diff={max_abs:.6g} | "
            f"e2e: {b_med:8.2f} -> {f_med:8.2f} us (delta={b_med-f_med:+6.2f} us, {b_med/f_med:.4f}x) | "
            f"prologue: {prof_base['prologue_count']}k {prof_base['prologue_us']:.1f}us -> "
            f"{prof_fused['prologue_count']}k {prof_fused['prologue_us']:.1f}us"
        )
        del x, logits, topk_vals, topk_ids, topk_weights, y_base, y_fused
    del fc1_w, fc2_w, qscales
    torch.cuda.empty_cache()
    return out_rows


def main():
    print("flashinfer:", flashinfer.__file__, flashinfer.__version__)
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    out_dir = Path(os.environ.get("OUT_DIR", "."))
    out_dir.mkdir(parents=True, exist_ok=True)

    H = 5120
    INTER = 1536
    TOPK = 8

    all_bf16 = []
    for E in (64, 256):
        all_bf16 += eval_suite(
            "BF16",
            E,
            [64, 512, 1024, 2048, 4096],
            H,
            INTER,
            TOPK,
            lambda e: (
                torch.randn((e, INTER * 2, H), device="cuda", dtype=torch.bfloat16, generator=torch.Generator(device="cuda").manual_seed(1000 + e)) * 0.02,
                torch.randn((e, H, INTER), device="cuda", dtype=torch.bfloat16, generator=torch.Generator(device="cuda").manual_seed(1500 + e)) * 0.02,
            ),
            lambda t, g: torch.randn((t, H), device="cuda", dtype=torch.bfloat16, generator=g) * 0.25,
            lambda e: None,
        )

    # FP8 E4M3 per-tensor (hits TMA-WS SM120 grouped GEMM -> real 5-kernel -> 3-kernel fusion!)
    all_fp8 = []
    for E in (64, 256):
        all_fp8 += eval_suite(
            "FP8_E4M3",
            E,
            [64, 512, 1024, 2048, 4096],
            H,
            INTER,
            TOPK,
            lambda e: (
                (torch.randn((e, INTER * 2, H), device="cuda", dtype=torch.bfloat16, generator=torch.Generator(device="cuda").manual_seed(3000 + e)) * 0.02).to(torch.float8_e4m3fn),
                (torch.randn((e, H, INTER), device="cuda", dtype=torch.bfloat16, generator=torch.Generator(device="cuda").manual_seed(3500 + e)) * 0.02).to(torch.float8_e4m3fn),
            ),
            lambda t, g: (torch.randn((t, H), device="cuda", dtype=torch.bfloat16, generator=g) * 0.25).to(torch.float8_e4m3fn),
            lambda e: [
                torch.ones((e,), device="cuda", dtype=torch.float32),
                torch.tensor(1.0, device="cuda", dtype=torch.float32),
                torch.ones((e,), device="cuda", dtype=torch.float32),
                torch.tensor(1.0, device="cuda", dtype=torch.float32),
            ],
        )

    max_diff = max(r["max_abs_diff"] for r in all_bf16 + all_fp8)
    summary = {"bf16": all_bf16, "fp8": all_fp8, "max_overall_diff": max_diff}
    (out_dir / "results_op03b.json").write_text(json.dumps(summary, indent=2))
    print(f"PROBE PASS max_diff={max_diff} # flashinfer-moe-5to3-e2e cases={len(all_bf16)+len(all_fp8)}")


if __name__ == "__main__":
    main()
