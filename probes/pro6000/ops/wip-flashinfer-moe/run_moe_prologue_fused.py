#!/usr/bin/env python3
"""Op-03: Benchmark & verify FlashInfer 5-kernel MoE prologue vs SM120 3-kernel / 4-kernel 256-bit fusion."""
import json
import os
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent


def ceil_div(a, b):
    return (a + b - 1) // b


def compute_ntb(num_tokens, num_experts):
    n = 32
    while n <= 1024:
        if ceil_div(num_tokens, n) * num_experts <= n:
            return n
        n *= 2
    return 1024


def time_abba(fn_a, fn_b, warmup=15, iters=60):
    def _run(fn):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1e3 / iters

    a1 = _run(fn_a)
    b1 = _run(fn_b)
    b2 = _run(fn_b)
    a2 = _run(fn_a)
    return 0.5 * (a1 + a2), 0.5 * (b1 + b2)


def main():
    sys.path.insert(0, str(ROOT / "builder"))
    from leaderboard import load_cuda_entry

    src = ROOT / "moe_prologue_fused.cu"
    run_base = load_cuda_entry(src, "run_baseline_5k")
    run_f3 = load_cuda_entry(src, "run_fused_3k")
    run_f4 = load_cuda_entry(src, "run_fused_4k_256")

    torch.manual_seed(42)
    device = "cuda"
    top_k = 8
    hidden = 5120
    gemm1_n = 3072

    results = []
    max_all_diff = 0.0
    total_cases = 0

    for num_experts in [32, 64, 256]:
        for num_tokens in [16, 64, 256, 1024, 4096]:
            ntb = compute_ntb(num_tokens, num_experts)
            nbs = ceil_div(num_tokens, ntb)
            expanded = num_tokens * top_k

            x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device)
            scores = torch.rand(num_tokens, num_experts, device=device)
            vals, ids = torch.topk(scores, top_k, dim=-1)
            topk_ids = ids.to(torch.int32).contiguous()
            topk_scales = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()

            def alloc_ws():
                return (
                    torch.empty(num_experts * nbs, dtype=torch.int32, device=device),
                    torch.empty(num_experts * nbs, dtype=torch.int32, device=device),
                    torch.empty(num_experts * num_tokens, dtype=torch.int32, device=device),
                    torch.empty(expanded, dtype=torch.int32, device=device),
                    torch.empty(expanded, dtype=torch.int32, device=device),
                    torch.empty(num_experts + 1, dtype=torch.int64, device=device),
                    torch.empty(expanded, hidden, dtype=torch.bfloat16, device=device),
                    torch.empty(expanded, dtype=torch.float32, device=device),
                    torch.empty(num_experts, 3, dtype=torch.int32, device=device),
                    torch.empty(num_experts, 4, dtype=torch.int64, device=device),
                    torch.empty(num_experts, 2, dtype=torch.int64, device=device),
                )

            ws_b = alloc_ws()
            ws_3 = alloc_ws()
            ws_4 = alloc_ws()

            run_base(x, topk_ids, topk_scales, *ws_b, num_experts, gemm1_n)
            run_f3(x, topk_ids, topk_scales, *ws_3, num_experts, gemm1_n)
            run_f4(x, topk_ids, topk_scales, *ws_4, num_experts, gemm1_n)
            torch.cuda.synchronize()

            for tag, ws in [("fused_3k", ws_3), ("fused_4k_256", ws_4)]:
                # Check exact bit-identical equality on all 8 outputs
                for idx_out, name in [
                    (3, "perm_to_unperm"),
                    (4, "unperm_to_perm"),
                    (5, "expert_offsets"),
                    (6, "perm_out"),
                    (7, "perm_scales"),
                    (8, "problem_shapes"),
                    (9, "tma_strides"),
                    (10, "ptr_offsets"),
                ]:
                    a = ws_b[idx_out]
                    b = ws[idx_out]
                    if a.dtype == torch.bfloat16:
                        eq = torch.equal(a.view(torch.uint16), b.view(torch.uint16))
                    else:
                        eq = torch.equal(a, b)
                    if not eq:
                        raise AssertionError(f"Mismatch E={num_experts} T={num_tokens} {tag} {name}")
                total_cases += 1

            # ABBA paired timing (cold-ish for large T, 3 reps take median)
            iters = 30 if num_tokens >= 1024 else 80
            f3_ratios = []
            f4_ratios = []
            b_us_3, f3_us_list = [], []
            b_us_4, f4_us_list = [], []
            for _ in range(3):
                tb, tf3 = time_abba(
                    lambda: run_base(x, topk_ids, topk_scales, *ws_b, num_experts, gemm1_n),
                    lambda: run_f3(x, topk_ids, topk_scales, *ws_3, num_experts, gemm1_n),
                    warmup=10,
                    iters=iters,
                )
                b_us_3.append(tb)
                f3_us_list.append(tf3)
                f3_ratios.append(tb / tf3)

                tb2, tf4 = time_abba(
                    lambda: run_base(x, topk_ids, topk_scales, *ws_b, num_experts, gemm1_n),
                    lambda: run_f4(x, topk_ids, topk_scales, *ws_4, num_experts, gemm1_n),
                    warmup=10,
                    iters=iters,
                )
                b_us_4.append(tb2)
                f4_us_list.append(tf4)
                f4_ratios.append(tb2 / tf4)

            b_med = sorted(b_us_3)[1]
            f3_med = sorted(f3_us_list)[1]
            f4_med = sorted(f4_us_list)[1]
            rec = {
                "E": num_experts,
                "T": num_tokens,
                "base_5k_us": round(b_med, 2),
                "fused_3k_us": round(f3_med, 2),
                "fused_3k_speedup": round(sorted(f3_ratios)[1], 3),
                "fused_4k_256_us": round(f4_med, 2),
                "fused_4k_256_speedup": round(sorted(f4_ratios)[1], 3),
            }
            results.append(rec)
            print(
                f"E={num_experts:3d} T={num_tokens:4d} | base_5k={b_med:7.2f}us | "
                f"fused_3k={f3_med:7.2f}us ({rec['fused_3k_speedup']:.2f}x) | "
                f"fused_4k_256={f4_med:7.2f}us ({rec['fused_4k_256_speedup']:.2f}x)",
                flush=True,
            )

            del x, topk_ids, topk_scales, ws_b, ws_3, ws_4
            torch.cuda.empty_cache()

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"PROBE PASS max_diff={max_all_diff} # moe-prologue-fused cases={total_cases}", flush=True)


if __name__ == "__main__":
    main()
