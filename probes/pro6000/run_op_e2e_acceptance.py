#!/usr/bin/env python3
"""020: End-to-end SM120 operator acceptance (Fused BF16 RMSNorm & Tensor Core BF16 GEMM)."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "builder"))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rmsnorm_ref_pytorch(x, w, eps=1e-6):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    return y.to(x.dtype)


def stage(which: str):
    print("[[BEGIN]]" + which, flush=True)
    global torch
    import torch
    import torch.nn.functional as F
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    src = ROOT / "op_e2e_acceptance.cu"
    print("[[N]]flags=" + str(cuda_kernel_flags(src.read_text())), flush=True)

    if which == "compile":
        fn = load_cuda_entry(src, "rmsnorm_bf16")
        binaries = list((Path(os.environ["FK_KERNEL_BUILD_DIR"]) / fn.__module__).glob("*.so"))
        assert len(binaries) == 1
        artifact = {
            "module": fn.__module__,
            "binary": str(binaries[0]),
            "binary_sha256": sha(binaries[0]),
            "source_sha256": sha(src),
        }
        (ROOT / "artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
        print("[[N]]compile=PASS " + json.dumps(artifact), flush=True)
        return

    import timing

    artifact = json.loads((ROOT / "artifact.json").read_text())
    assert sha(src) == artifact["source_sha256"]
    assert sha(Path(artifact["binary"])) == artifact["binary_sha256"]
    rmsnorm_fn = load_binary_entry(Path(artifact["binary"]), artifact["module"], "rmsnorm_bf16")
    gemm_fn = load_binary_entry(Path(artifact["binary"]), artifact["module"], "gemm_bf16")
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0)

    torch.manual_seed(20261125)
    eps = 1e-6
    has_f_rmsnorm = hasattr(F, "rms_norm")

    # =========================================================================
    # Part A: Fused BF16 RMSNorm Correctness
    # =========================================================================
    rmsnorm_correct = []
    rmsnorm_shapes = [
        (64, 4096),
        (4096, 4096),
        (4096, 8192),
        (17, 15),
        (33, 129),
        (64, 1027),
        (128, 4099),
    ]
    max_norm_abs = 0.0
    for M, N in rmsnorm_shapes:
        x = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((N,), device="cuda", dtype=torch.bfloat16)
        y = torch.empty_like(x)
        rmsnorm_fn(x, w, y, eps)
        torch.cuda.synchronize()
        ref = rmsnorm_ref_pytorch(x, w, eps)
        abs_diff = (y.float() - ref.float()).abs()
        max_abs = abs_diff.max().item()
        max_rel = (abs_diff / (ref.float().abs() + 1e-5)).max().item()
        assert torch.isfinite(y).all().item()
        assert max_abs <= 0.0625, f"rmsnorm mismatch at {(M, N)}: max_abs={max_abs}"
        max_norm_abs = max(max_norm_abs, max_abs)
        row = {"M": M, "N": N, "aligned": True, "max_abs": max_abs, "max_rel": max_rel}
        rmsnorm_correct.append(row)
        print("[[N]]rmsnorm_correct " + json.dumps(row), flush=True)
        del x, w, y, ref

    # Unaligned pointer fallback check (offset by 1 bf16 = 2 bytes)
    M_u, N_u = 32, 4096
    x_buf = torch.randn((M_u * N_u + 16,), device="cuda", dtype=torch.bfloat16)
    y_buf = torch.empty_like(x_buf)
    w_u = torch.randn((N_u,), device="cuda", dtype=torch.bfloat16)
    x_u = x_buf[1 : 1 + M_u * N_u].view(M_u, N_u)
    y_u = y_buf[1 : 1 + M_u * N_u].view(M_u, N_u)
    assert (x_u.data_ptr() & 31) != 0
    rmsnorm_fn(x_u, w_u, y_u, eps)
    torch.cuda.synchronize()
    ref_u = rmsnorm_ref_pytorch(x_u, w_u, eps)
    max_abs_u = (y_u.float() - ref_u.float()).abs().max().item()
    max_rel_u = ((y_u.float() - ref_u.float()).abs() / (ref_u.float().abs() + 1e-5)).max().item()
    assert torch.isfinite(y_u).all().item() and max_abs_u <= 0.0625
    row_u = {"M": M_u, "N": N_u, "aligned": False, "max_abs": max_abs_u, "max_rel": max_rel_u}
    rmsnorm_correct.append(row_u)
    print("[[N]]rmsnorm_correct " + json.dumps(row_u), flush=True)
    del x_buf, y_buf, w_u, x_u, y_u, ref_u
    torch.cuda.empty_cache()

    # =========================================================================
    # Part A: Fused BF16 RMSNorm Paired Timing (original timing.py)
    # =========================================================================
    rmsnorm_timings = []
    for M, N, label in [
        (64, 4096, "decode_64x4096"),
        (4096, 4096, "prefill_4096x4096"),
        (4096, 8192, "prefill_4096x8192"),
    ]:
        x = torch.randn((M, N), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((N,), device="cuda", dtype=torch.bfloat16)
        y = torch.empty_like(x)
        ker_fn = lambda: rmsnorm_fn(x, w, y, eps)
        refs = [("pytorch_unfused", lambda: rmsnorm_ref_pytorch(x, w, eps))]
        if has_f_rmsnorm:
            refs.append(("torch_F_rms_norm", lambda: F.rms_norm(x, (N,), w, eps)))
        for ref_name, ref_fn in refs:
            # Verify before timing
            ker_fn()
            r_out = ref_fn()
            torch.cuda.synchronize()
            pre_max_abs = (y.float() - r_out.float()).abs().max().item()
            assert pre_max_abs <= 0.0625
            del r_out
            for repeat in range(2):
                paired = timing.measure_paired(ker_fn, ref_fn)
                perf = timing.paired_performance(paired, e2e_key="op_median_ms", ndigits=8)
                valid = all(
                    paired[side].get("host_bound_ratio", float("inf")) < timing.HOST_BOUND_RATIO_WARN
                    for side in ["kernel", "ref"]
                )
                # Effective bytes: read x (2*M*N) + read w (2*N) + write y (2*M*N)
                bytes_moved = 4 * M * N + 2 * N
                dev_ms = perf["device_median_ms"]
                gbps = (bytes_moved / 1e9) / (dev_ms / 1e3) if dev_ms > 0 else 0.0
                row = {
                    "op": "rmsnorm_bf16",
                    "label": label,
                    "M": M,
                    "N": N,
                    "reference": ref_name,
                    "repeat": repeat,
                    "pre_max_abs": pre_max_abs,
                    "device_window_valid": valid,
                    "effective_gbps": round(gbps, 2),
                    "paired": paired,
                    "performance": perf,
                }
                rmsnorm_timings.append(row)
                print("[[N]]rmsnorm_timing " + json.dumps({
                    "label": label,
                    "ref": ref_name,
                    "repeat": repeat,
                    "dev_us": round(dev_ms * 1e3, 3),
                    "ref_dev_us": round(perf["ref_device_ms"] * 1e3, 3),
                    "vs_ref_device": perf["vs_ref_device"],
                    "gbps": row["effective_gbps"],
                    "valid": valid,
                    "hbr_k": round(paired["kernel"]["host_bound_ratio"], 4),
                    "hbr_r": round(paired["ref"]["host_bound_ratio"], 4),
                }), flush=True)
        del x, w, y
        torch.cuda.empty_cache()

    # =========================================================================
    # Part B: Tensor Core BF16 GEMM Correctness
    # =========================================================================
    gemm_correct = []
    # Exact small integer cases (must be 0.0 error!)
    exact_max_diff = 0.0
    for M, N, K in [(128, 128, 64), (256, 256, 128), (512, 512, 256)]:
        A = torch.randint(-2, 3, (M, K), device="cuda", dtype=torch.int32).bfloat16()
        B = torch.randint(-2, 3, (N, K), device="cuda", dtype=torch.int32).bfloat16()
        C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        gemm_fn(A, B, C)
        torch.cuda.synchronize()
        ref = torch.matmul(A.float(), B.float().t()).bfloat16()
        diff = (C.float() - ref.float()).abs().max().item()
        assert torch.isfinite(C).all().item() and diff == 0.0, f"exact GEMM diff={diff} at {(M, N, K)}"
        exact_max_diff = max(exact_max_diff, diff)
        row = {"M": M, "N": N, "K": K, "dist": "exact_int", "max_abs": diff, "max_rel": 0.0}
        gemm_correct.append(row)
        print("[[N]]gemm_correct " + json.dumps(row), flush=True)
        del A, B, C, ref

    # Random normal cases across large shapes
    max_gemm_abs = 0.0
    for M, N, K in [(2048, 2048, 2048), (2048, 2048, 4096), (4096, 4096, 2048)]:
        A = (torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.05).bfloat16()
        B = (torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.05).bfloat16()
        C = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        gemm_fn(A, B, C)
        torch.cuda.synchronize()
        ref_cublas = torch.matmul(A, B.t())
        ref_f32 = torch.matmul(A.float(), B.float().t()).bfloat16()
        diff_f32 = (C.float() - ref_f32.float()).abs()
        diff_cublas = (C.float() - ref_cublas.float()).abs()
        max_abs_f32 = diff_f32.max().item()
        max_abs_cublas = diff_cublas.max().item()
        rel_l2 = (diff_f32.norm() / (ref_f32.float().norm() + 1e-8)).item()
        assert torch.isfinite(C).all().item() and rel_l2 < 1e-2, f"GEMM rel_l2={rel_l2}"
        max_gemm_abs = max(max_gemm_abs, max_abs_f32)
        row = {
            "M": M,
            "N": N,
            "K": K,
            "dist": "randn_0.05",
            "max_abs_vs_f32": max_abs_f32,
            "max_abs_vs_cublas": max_abs_cublas,
            "rel_l2_vs_f32": rel_l2,
        }
        gemm_correct.append(row)
        print("[[N]]gemm_correct " + json.dumps(row), flush=True)
        del A, B, C, ref_cublas, ref_f32
        torch.cuda.empty_cache()

    # =========================================================================
    # Part B: Tensor Core BF16 GEMM Paired Timing vs PyTorch cuBLAS
    # =========================================================================
    gemm_timings = []
    for M, N, K, label in [
        (2048, 2048, 2048, "gemm_2048x2048x2048"),
        (2048, 2048, 4096, "gemm_2048x2048x4096"),
        (4096, 4096, 2048, "gemm_4096x4096x2048"),
    ]:
        A = (torch.randn((M, K), device="cuda", dtype=torch.float32) * 0.05).bfloat16()
        B = (torch.randn((N, K), device="cuda", dtype=torch.float32) * 0.05).bfloat16()
        C_ker = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        C_ref = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
        B_t = B.t()  # zero-copy transposed view for torch.mm(..., out=C_ref)
        ker_fn = lambda: gemm_fn(A, B, C_ker)
        ref_fn = lambda: torch.mm(A, B_t, out=C_ref)
        ker_fn()
        ref_fn()
        torch.cuda.synchronize()
        pre_diff = (C_ker.float() - C_ref.float()).abs().max().item()
        assert pre_diff < 0.05
        flops = 2.0 * M * N * K
        for repeat in range(3):
            paired = timing.measure_paired(ker_fn, ref_fn)
            perf = timing.paired_performance(paired, e2e_key="op_median_ms", ndigits=8)
            valid = all(
                paired[side].get("host_bound_ratio", float("inf")) < timing.HOST_BOUND_RATIO_WARN
                for side in ["kernel", "ref"]
            )
            ker_tflops = (flops / 1e12) / (perf["device_median_ms"] / 1e3)
            ref_tflops = (flops / 1e12) / (perf["ref_device_ms"] / 1e3)
            row = {
                "op": "gemm_bf16",
                "label": label,
                "M": M,
                "N": N,
                "K": K,
                "reference": "torch_mm_cublas",
                "repeat": repeat,
                "pre_max_abs_vs_cublas": pre_diff,
                "device_window_valid": valid,
                "kernel_tflops": round(ker_tflops, 2),
                "ref_tflops": round(ref_tflops, 2),
                "paired": paired,
                "performance": perf,
            }
            gemm_timings.append(row)
            print("[[N]]gemm_timing " + json.dumps({
                "label": label,
                "repeat": repeat,
                "dev_us": round(perf["device_median_ms"] * 1e3, 3),
                "ref_dev_us": round(perf["ref_device_ms"] * 1e3, 3),
                "vs_ref_device": perf["vs_ref_device"],
                "ker_tflops": row["kernel_tflops"],
                "ref_tflops": row["ref_tflops"],
                "valid": valid,
                "hbr_k": round(paired["kernel"]["host_bound_ratio"], 4),
                "hbr_r": round(paired["ref"]["host_bound_ratio"], 4),
            }), flush=True)
        del A, B, B_t, C_ker, C_ref
        torch.cuda.empty_cache()

    out_payload = {
        "seed": 20261125,
        "has_F_rms_norm": has_f_rmsnorm,
        "rmsnorm_correct": rmsnorm_correct,
        "rmsnorm_timings": rmsnorm_timings,
        "gemm_correct": gemm_correct,
        "gemm_timings": gemm_timings,
        "exact_gemm_max_diff": exact_max_diff,
        "max_rmsnorm_abs": max_norm_abs,
        "max_gemm_randn_abs": max_gemm_abs,
        "timing_sha256": sha(ROOT / "builder/timing.py"),
        "builder_sha256": sha(ROOT / "builder/leaderboard.py"),
    }
    (ROOT / "results.json").write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"PROBE PASS max_diff={exact_max_diff} # op-e2e-acceptance rmsnorm_cases={len(rmsnorm_correct)} gemm_cases={len(gemm_correct)}", flush=True)


def main():
    if len(sys.argv) > 1:
        try:
            stage(sys.argv[1])
            return 0
        except Exception:
            traceback.print_exc()
            print("PROBE FAIL max_diff=nan # " + sys.argv[1], flush=True)
            return 1
    outcomes = []
    for which, budget in [("compile", 180), ("run", 180)]:
        t = time.monotonic()
        with (ROOT / (which + ".log")).open("x") as f:
            child = subprocess.Popen(
                [sys.executable, "-u", __file__, which],
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = child.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                rc = 124
        text = (ROOT / (which + ".log")).read_text()
        print(text, end="", flush=True)
        if which == "compile":
            ok = rc == 0 and "[[N]]compile=PASS" in text
        else:
            ok = rc == 0 and "PROBE PASS max_diff=" in text
        outcomes.append({"stage": which, "exit": rc, "wall_seconds": round(time.monotonic() - t, 3), "pass": ok})
        if not ok:
            print(f"PROBE FAIL max_diff=nan # {which} exit={rc}", flush=True)
            break
    print("DIGEST " + json.dumps(outcomes), flush=True)
    return 0 if len(outcomes) == 2 and all(x["pass"] for x in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
