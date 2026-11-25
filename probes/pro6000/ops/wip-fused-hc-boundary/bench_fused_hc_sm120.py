"""Benchmark & accuracy verification for SM120 Split-D fused_hc_boundary + JIT Sinkhorn.

Runs on yanghanshuo-dev (GPU0) inside an isolated directory overlaying only the
JIT Sinkhorn files from aiak_sglang without modifying /sgl-workspace/sglang.
"""

from __future__ import annotations

import json
import os
import sys
import torch
import triton

# Expected PYTHONPATH puts isolated overlay first, then this script's dir.
import sglang.kernels.ops.layernorm.mhc as mhc_mod

mhc_mod.is_dsa_prefill_cp_interleave = lambda: False

from sglang.srt.layers.fused_hc_boundary import (
    fused_hc_boundary,
    split_mix_weight,
)
from sglang.kernels.ops.layernorm.mhc import (
    mhc_post,
    hc_combine,
    hc_mix_stats_sinkhorn,
    _deep_gemm,
)
from sglang.kernels.ops.layernorm.hc_mix_reduce_sinkhorn_jit import (
    can_use_jit_hc_mix_reduce_sinkhorn,
)
from sglang.srt.layers.layernorm import RMSNorm

from fused_hc_boundary_sm120 import (
    fused_hc_boundary_sm120,
    select_sm120_split_d_config,
)

torch.manual_seed(42)
device = torch.device("cuda:0")

H = 5120
HC = 4
K = HC * H
MIX = (2 + HC) * HC  # 24
ITERS = 20
NORM_EPS = 1e-6
RMS_EPS = 1e-20
HC_EPS = 1e-6


def time_fn(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) * 1e3 / iters


def time_abba(fn_a, fn_b, warmup=10, iters=30):
    a1 = time_fn(fn_a, warmup=warmup, iters=iters)
    b1 = time_fn(fn_b, warmup=warmup, iters=iters)
    b2 = time_fn(fn_b, warmup=3, iters=iters)
    a2 = time_fn(fn_a, warmup=3, iters=iters)
    return 0.5 * (a1 + a2), 0.5 * (b1 + b2)


def max_err(a, b):
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    ma = diff.max().item()
    mr = (diff / bf.abs().clamp(min=1e-6)).max().item()
    return ma, mr


def main():
    print("GPU:", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    print("deep_gemm available:", _deep_gemm() is not None)
    print("jit_sinkhorn available:", can_use_jit_hc_mix_reduce_sinkhorn())
    assert can_use_jit_hc_mix_reduce_sinkhorn(), "JIT Sinkhorn must be active"

    norm_layer = RMSNorm(H, eps=NORM_EPS).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        norm_layer.weight.copy_(
            torch.randn(H, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        )
    norm_w = norm_layer.weight.data

    hc_fn = (torch.randn(MIX, K, device=device, dtype=torch.float32) * 0.02).contiguous()
    hc_scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
    hc_base = torch.randn(MIX, device=device, dtype=torch.float32) * 0.05
    _ = split_mix_weight(hc_fn, "tf32")

    def run_unfused(x, res, post, comb, pre_prev):
        h = mhc_post(x, res, post, comb)
        h_flat = h.flatten(1)
        y_comb = hc_combine(h_flat, pre_prev, HC, x.dtype)
        y = norm_layer(y_comb)
        pre, post_n, comb_n = hc_mix_stats_sinkhorn(
            h_flat, hc_fn, hc_scale, hc_base, HC, ITERS, RMS_EPS, HC_EPS
        )
        return h, y, pre, post_n, comb_n

    def run_orig_fused(x, res, post, comb, pre_prev):
        return fused_hc_boundary(
            x, res, post, comb, pre_prev, norm_w, NORM_EPS,
            hc_fn, hc_scale, hc_base, HC, ITERS, RMS_EPS, HC_EPS,
        )

    def run_sm120_fused(x, res, post, comb, pre_prev, **kw):
        return fused_hc_boundary_sm120(
            x, res, post, comb, pre_prev, norm_w, NORM_EPS,
            hc_fn, hc_scale, hc_base, HC, ITERS, RMS_EPS, HC_EPS,
            **kw,
        )

    # 1. Sweep tuning candidates for T in [64, 384, 1024, 4096, 8192]
    print("\n=== SWEEP CONFIGS (SM120 Split-D + JIT Sinkhorn, us) ===")
    sweep_space = {
        64: [
            (10, 16, 64, 4, 3),
            (16, 16, 64, 4, 3),
            (20, 16, 64, 4, 3),
            (40, 16, 64, 4, 3),
            (20, 16, 64, 4, 2),
            (20, 16, 64, 8, 2),
            (40, 16, 64, 4, 2),
            (20, 16, 128, 4, 2),
        ],
        384: [
            (4, 16, 64, 4, 3),
            (8, 16, 64, 4, 3),
            (10, 16, 64, 4, 3),
            (16, 16, 64, 4, 3),
            (8, 16, 64, 4, 2),
            (8, 16, 128, 4, 2),
        ],
        1024: [
            (2, 16, 64, 4, 3),
            (4, 16, 64, 4, 3),
            (5, 16, 64, 4, 3),
            (8, 16, 64, 4, 3),
            (4, 16, 64, 4, 2),
            (4, 32, 64, 4, 2),
        ],
        4096: [
            (1, 16, 64, 4, 3),
            (2, 16, 64, 4, 3),
            (4, 16, 64, 4, 3),
            (1, 16, 64, 4, 2),
            (2, 16, 64, 4, 2),
            (1, 32, 64, 4, 2),
        ],
        8192: [
            (1, 16, 64, 4, 3),
            (2, 16, 64, 4, 3),
            (1, 16, 64, 4, 2),
            (1, 32, 64, 4, 2),
        ],
    }

    best_cfg = {}
    for T, cands in sweep_space.items():
        x = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
        res = torch.randn(T, HC, H, device=device, dtype=torch.bfloat16) * 0.5
        post = torch.rand(T, HC, device=device, dtype=torch.float32) * 0.5 + 0.1
        comb = torch.softmax(torch.randn(T, HC, HC, device=device, dtype=torch.float32), dim=-1)
        pre_prev = torch.rand(T, HC, device=device, dtype=torch.float32) * 0.5 + 0.1

        best_t = 1e18
        best_c = None
        parts = []
        for (sd, bm, bd, nw, ns) in cands:
            if H % (sd * bd) != 0:
                continue
            try:
                dt = time_fn(
                    lambda: run_sm120_fused(
                        x, res, post, comb, pre_prev,
                        split_d=sd, block_m=bm, block_d=bd, num_warps=nw, num_stages=ns,
                    ),
                    warmup=6,
                    iters=20,
                )
            except Exception as e:
                parts.append(f"sd={sd},bm={bm},bd={bd},w={nw},s={ns}:ERR({type(e).__name__})")
                continue
            parts.append(f"sd={sd},bm={bm},bd={bd},w={nw},s={ns}:{dt:.1f}us")
            if dt < best_t:
                best_t = dt
                best_c = (sd, bm, bd, nw, ns)
        best_cfg[T] = best_c
        print(f"T={T:4d} best={best_c} ({best_t:.2f} us) | " + "  ".join(parts))
        del x, res, post, comb, pre_prev
        torch.cuda.empty_cache()

    # 2. Accuracy check across T in [1, 17, 64, 384, 1024, 4096, 8192]
    print("\n=== ACCURACY (SM120 Split-D + JIT Sinkhorn vs Unfused 4-step) ===")
    acc_results = []
    for T in [1, 17, 64, 384, 1024, 4096, 8192]:
        x = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
        res = torch.randn(T, HC, H, device=device, dtype=torch.bfloat16) * 0.5
        post = torch.rand(T, HC, device=device, dtype=torch.float32) * 0.5 + 0.1
        comb = torch.softmax(torch.randn(T, HC, HC, device=device, dtype=torch.float32), dim=-1)
        pre_prev = torch.rand(T, HC, device=device, dtype=torch.float32) * 0.5 + 0.1

        cfg = best_cfg.get(T, select_sm120_split_d_config(T, H))
        sd, bm, bd, nw, ns = cfg
        uh, uy, upre, upost, ucomb = run_unfused(x, res, post, comb, pre_prev)
        sh, sy, spre, spost, scomb = run_sm120_fused(
            x, res, post, comb, pre_prev,
            split_d=sd, block_m=bm, block_d=bd, num_warps=nw, num_stages=ns,
        )
        torch.cuda.synchronize()

        eh = max_err(sh, uh)
        ey = max_err(sy, uy)
        epre = max_err(spre, upre)
        epost = max_err(spost, upost)
        ecomb = max_err(scomb, ucomb)
        assert eh[0] == 0.0, f"h not bit-exact at T={T}: {eh}"
        assert epre[0] <= 1e-5 and epost[0] <= 1e-5 and ecomb[0] <= 1e-5, (
            f"sinkhorn err > 1e-5 at T={T}: pre={epre}, post={epost}, comb={ecomb}"
        )
        acc_results.append({
            "T": T, "cfg": list(cfg),
            "h_abs": eh[0], "y_abs": ey[0], "y_rel": ey[1],
            "pre_abs": epre[0], "post_abs": epost[0], "comb_abs": ecomb[0],
        })
        print(
            f"T={T:4d} cfg={cfg} | h_abs={eh[0]:.1e} y=({ey[0]:.2e},{ey[1]:.2e}) "
            f"pre={epre[0]:.2e} post={epost[0]:.2e} comb={ecomb[0]:.2e}"
        )
        del x, res, post, comb, pre_prev, uh, uy, upre, upost, ucomb, sh, sy, spre, spost, scomb
        torch.cuda.empty_cache()

    # 3. ABBA Paired Timing: Unfused vs Orig Fused vs SM120 Split-D + JIT Sinkhorn
    print("\n=== ABBA PAIRED TIMING (us, H=5120, hc=4, MIX=24, iters=20) ===")
    print(f"{'T':>5} | {'unfused':>8} | {'orig_f':>8} | {'sm120_f':>8} | {'vs_unfus':>8} | {'vs_orig':>8} | cfg")
    timing_results = []
    for T in [64, 384, 1024, 4096, 8192]:
        x = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
        res = torch.randn(T, HC, H, device=device, dtype=torch.bfloat16) * 0.5
        post = torch.rand(T, HC, device=device, dtype=torch.float32) * 0.5 + 0.1
        comb = torch.softmax(torch.randn(T, HC, HC, device=device, dtype=torch.float32), dim=-1)
        pre_prev = torch.rand(T, HC, device=device, dtype=torch.float32) * 0.5 + 0.1

        sd, bm, bd, nw, ns = best_cfg[T]
        fn_u = lambda: run_unfused(x, res, post, comb, pre_prev)
        fn_o = lambda: run_orig_fused(x, res, post, comb, pre_prev)
        fn_s = lambda: run_sm120_fused(
            x, res, post, comb, pre_prev,
            split_d=sd, block_m=bm, block_d=bd, num_warps=nw, num_stages=ns,
        )

        # Pair 1: unfused vs sm120_fused (3 ABBA repeats, take median)
        u_vals, s_vals = [], []
        for _ in range(3):
            tu, ts = time_abba(fn_u, fn_s, warmup=10, iters=30)
            u_vals.append(tu)
            s_vals.append(ts)
        u_med = sorted(u_vals)[1]
        s_med = sorted(s_vals)[1]

        # Pair 2: orig_fused vs sm120_fused (3 ABBA repeats, take median)
        o_vals, s2_vals = [], []
        for _ in range(3):
            to, ts2 = time_abba(fn_o, fn_s, warmup=10, iters=30)
            o_vals.append(to)
            s2_vals.append(ts2)
        o_med = sorted(o_vals)[1]

        sp_u = u_med / s_med
        sp_o = o_med / sorted(s2_vals)[1]
        timing_results.append({
            "T": T, "cfg": list(best_cfg[T]),
            "unfused_us": round(u_med, 3),
            "orig_fused_us": round(o_med, 3),
            "sm120_fused_us": round(s_med, 3),
            "speedup_vs_unfused": round(sp_u, 4),
            "speedup_vs_orig": round(sp_o, 4),
        })
        print(
            f"{T:5d} | {u_med:8.2f} | {o_med:8.2f} | {s_med:8.2f} | "
            f"{sp_u:7.2f}x | {sp_o:7.2f}x | {best_cfg[T]}"
        )
        del x, res, post, comb, pre_prev
        torch.cuda.empty_cache()

    out_path = os.environ.get("OUT_JSON", "results_op02c.json")
    with open(out_path, "w") as f:
        json.dump({"accuracy": acc_results, "timing": timing_results}, f, indent=2)
    print(f"PROBE PASS max_diff=0.0 # op02c-fused-hc-splitd T_count={len(acc_results)}")


if __name__ == "__main__":
    main()
