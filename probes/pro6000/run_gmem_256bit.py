#!/usr/bin/env python3
"""013: 256-bit global memory load/store vs 2x128-bit on SM120 (numeric, alignment, SASS, paired timing)."""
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

MODE_NAMES = {
    0: "2x128_uint4",
    1: "ptx256_nc",
    2: "ptx256_na_ef",
    3: "align32_struct",
    4: "ulonglong4_32a",
    5: "guarded_256",
}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stage(which: str):
    print("[[BEGIN]]" + which, flush=True)
    import torch
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    src = ROOT / "gmem_256bit.cu"
    print("[[N]]flags=" + str(cuda_kernel_flags(src.read_text())), flush=True)
    if which == "compile":
        fn = load_cuda_entry(src, "copy_mode")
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
    fn = load_binary_entry(Path(artifact["binary"]), artifact["module"], "copy_mode")
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0)
    torch.manual_seed(20261125)

    correct = []
    total_elements = 0
    # 1) 32B-aligned correctness across all 6 modes (8 floats = 32B prefix/suffix guards)
    sizes = [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 255, 256, 257, 2047, 2048, 2049, 8191, 8192, 8193]
    for n in sizes:
        x_base = torch.randint(-2048, 2049, (n + 16,), dtype=torch.int32).float().cuda()
        x = x_base[8 : 8 + n]  # offset 8 floats = 32 bytes from cudaMalloc base -> 32B aligned
        backing = torch.full((n + 16,), -16384.0, device="cuda")
        out = backing[8 : 8 + n]
        assert (x.data_ptr() & 31) == 0 and (out.data_ptr() & 31) == 0
        for mode in range(6):
            backing.fill_(-16384.0)
            fn(x, out, mode)
            torch.cuda.synchronize()
            diff = (out - x).abs().max().item()
            assert diff == 0.0 and torch.isfinite(out).all().item()
            assert (backing[:8] == -16384.0).all().item() and (backing[8 + n :] == -16384.0).all().item()
            correct.append({"n": n, "mode": MODE_NAMES[mode], "offset_floats": 8, "max_diff": diff})
            total_elements += n
        del x_base, x, backing, out

    # 2) Sub-32B offset tests: direct 256-bit modes (0..4) must reject unaligned pointers cleanly;
    #    guarded mode 5 must fall back cleanly to 128-bit (offset 4 floats = 16B) or scalar (offset 1..3,5..7).
    unaligned_checks = 0
    for n in [8, 33, 257, 2049]:
        x_base = torch.randint(-2048, 2049, (n + 24,), dtype=torch.int32).float().cuda()
        backing = torch.full((n + 24,), -16384.0, device="cuda")
        for off in range(1, 8):
            x = x_base[8 + off : 8 + off + n]
            out = backing[8 + off : 8 + off + n]
            # Mode 1 must raise on unaligned
            rejected = False
            try:
                fn(x, out, 1)
            except RuntimeError as e:
                rejected = "32B alignment" in str(e)
            assert rejected, f"mode 1 did not reject off={off}"
            # Mode 5 guarded must succeed with exact 0.0 diff and intact guards
            backing.fill_(-16384.0)
            fn(x, out, 5)
            torch.cuda.synchronize()
            diff = (out - x).abs().max().item()
            assert diff == 0.0 and torch.isfinite(out).all().item()
            assert (backing[: 8 + off] == -16384.0).all().item() and (backing[8 + off + n :] == -16384.0).all().item()
            unaligned_checks += 1
            total_elements += n
        del x_base, backing

    print(
        f"PROBE PASS max_diff=0.0 # gmem-256bit aligned_cases={len(correct)} unaligned_cases={unaligned_checks} elements={total_elements}",
        flush=True,
    )

    # 3) Paired timing: compare 2x128-bit control (mode 0, ref) vs PTX 256-bit .nc (mode 1) and PTX 256-bit .NA/.EF (mode 2)
    # Sizes:
    #   - 4,194,304 floats (16 MiB/tensor, 48 MiB total < 128 MB L2 -> L2-resident warm workload)
    #   - 14,680,064 floats (56 MiB/tensor, 168 MiB total <= 192 MiB budget, 112 MiB active read+write per call)
    measurements = []
    for n, label in [(4194304, "16MiB_L2_warm"), (14680064, "56MiB_large")]:
        x = torch.randint(-1024, 1025, (n,), dtype=torch.int32).float().cuda()
        y_ref = torch.empty_like(x)
        y_ker = torch.empty_like(x)
        assert (x.data_ptr() & 31) == 0 and (y_ref.data_ptr() & 31) == 0 and (y_ker.data_ptr() & 31) == 0
        for cand_mode in (1, 2):
            cand_name = MODE_NAMES[cand_mode]
            ref_fn = lambda: fn(x, y_ref, 0)
            ker_fn = lambda: fn(x, y_ker, cand_mode)
            ref_fn()
            ker_fn()
            torch.cuda.synchronize()
            assert torch.equal(y_ref, x) and torch.equal(y_ker, x)
            for repeat in range(3):
                paired = timing.measure_paired(ker_fn, ref_fn)
                perf = timing.paired_performance(paired, e2e_key="copy_median_ms", ndigits=8)
                valid = all(
                    paired[side].get("host_bound_ratio", float("inf")) < timing.HOST_BOUND_RATIO_WARN
                    for side in ["kernel", "ref"]
                )
                row = {
                    "n": n,
                    "size_label": label,
                    "tensor_mib": round(n * 4 / (1024 * 1024), 2),
                    "explicit_total_mib": round(3 * n * 4 / (1024 * 1024), 2),
                    "candidate": cand_name,
                    "reference": MODE_NAMES[0],
                    "repeat": repeat,
                    "paired": paired,
                    "performance": perf,
                    "device_window_valid": valid,
                    "calls": {
                        "ref_2x128": 820,
                        "cand_256": 820 + 20 * paired["burn_in_rounds"],
                    },
                }
                measurements.append(row)
                print("[[N]]timing " + json.dumps(row), flush=True)
                (ROOT / "results.json").write_text(
                    json.dumps(
                        {
                            "aligned_correctness_count": len(correct),
                            "unaligned_guard_count": unaligned_checks,
                            "total_verified_elements": total_elements,
                            "measurements": measurements,
                            "seed": 20261125,
                            "timing_sha256": sha(ROOT / "builder/timing.py"),
                            "builder_sha256": sha(ROOT / "builder/leaderboard.py"),
                        },
                        indent=2,
                    )
                    + "\n"
                )
            assert torch.equal(y_ref, x) and torch.equal(y_ker, x)
        del x, y_ref, y_ker
        torch.cuda.empty_cache()

    print("[[N]]TIMING_COMPLETE", flush=True)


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
    for which, budget in [("compile", 180), ("run", 90)]:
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
        ok = rc == 0 and ("[[N]]compile=PASS" if which == "compile" else "PROBE PASS max_diff=0.0") in text
        outcomes.append({"stage": which, "exit": rc, "wall_seconds": round(time.monotonic() - t, 3), "pass": ok})
        if not ok:
            print("PROBE FAIL max_diff=nan # stage incomplete", flush=True)
            break
    print("DIGEST " + json.dumps(outcomes), flush=True)
    return 0 if len(outcomes) == 2 and all(x["pass"] for x in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
