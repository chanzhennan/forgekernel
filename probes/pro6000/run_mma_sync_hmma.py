#!/usr/bin/env python3
"""014: mma.sync.aligned.m16n8k16 (f16 & bf16) + ldmatrix.x4 bijection, chain-distance D cycles, and quad-feed SASS/cycles."""
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "builder"))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cpu_matmul_m16n8k16(a, b, c):
    out = [0.0] * 128
    for m in range(16):
        for n in range(8):
            acc = c[m * 8 + n]
            for k in range(16):
                acc += a[m * 16 + k] * b[k * 8 + n]
            out[m * 8 + n] = acc
    return out


def make_tiles():
    tiles = []
    z16x16 = [0.0] * 256
    z16x8 = [0.0] * 128
    eye16 = [1.0 if r == c else 0.0 for r in range(16) for c in range(16)]
    eye16x8 = [1.0 if r == c else 0.0 for r in range(16) for c in range(8)]

    # 1. Double-edge bijection: row ramp & col ramp on A (with B = eye16x8 -> D[r,c] = A[r,c] for c<8)
    row_ramp_A = [float(r + 1) for r in range(16) for _ in range(16)]
    col_ramp_A = [float(c + 1) for _ in range(16) for c in range(16)]
    tiles.append(("bijection_A_row_ramp", row_ramp_A, eye16x8, z16x8))
    tiles.append(("bijection_A_col_ramp", col_ramp_A, eye16x8, z16x8))

    # 2. Double-edge bijection on upper K half (k = 8..15) of A using shifted B identity
    eye_k8_15 = [1.0 if r == (c + 8) else 0.0 for r in range(16) for c in range(8)]
    tiles.append(("bijection_A_upperK_row_ramp", row_ramp_A, eye_k8_15, z16x8))
    tiles.append(("bijection_A_upperK_col_ramp", col_ramp_A, eye_k8_15, z16x8))

    # 3. Double-edge bijection on B (with A = eye16 -> D[k,n] = B[k,n] for k=0..15, wait: m=0..15 selects k=m!)
    row_ramp_B = [float(k + 1) for k in range(16) for _ in range(8)]
    col_ramp_B = [float(n + 1) for _ in range(16) for n in range(8)]
    tiles.append(("bijection_B_row_ramp", eye16, row_ramp_B, z16x8))
    tiles.append(("bijection_B_col_ramp", eye16, col_ramp_B, z16x8))

    # 4. Double-edge bijection on accumulator C/D (with A=0, B=0 -> D = C)
    c_row_ramp = [float(m + 1) for m in range(16) for _ in range(8)]
    c_col_ramp = [float(n + 1) for _ in range(16) for n in range(8)]
    tiles.append(("bijection_C_row_ramp", z16x16, z16x8, c_row_ramp))
    tiles.append(("bijection_C_col_ramp", z16x16, z16x8, c_col_ramp))

    # 5. 16 basis k-slices + signed/non-zero C full tiles
    for k0 in range(16):
        a = [float((m + 1) * (1 if (m + k0) % 2 == 0 else -1)) if k == k0 else 0.0 for m in range(16) for k in range(16)]
        b = [float((n + 2) * (-1 if (n + k0) % 3 == 0 else 1)) if k == k0 else 0.0 for k in range(16) for n in range(8)]
        c = [float((m - 7) * 3 + n) for m in range(16) for n in range(8)]
        tiles.append((f"basis_k{k0}", a, b, c))

    # 6. Full dense signed integer matrices (exact in both f16 and bf16: integers in [-7, 7])
    a_dense = [float(((m * 5 + k * 3) % 15) - 7) for m in range(16) for k in range(16)]
    b_dense = [float(((k * 7 + n * 5) % 15) - 7) for k in range(16) for n in range(8)]
    c_dense = [float(((m * 11 + n * 13) % 31) - 15) for m in range(16) for n in range(8)]
    tiles.append(("dense_signed_1", a_dense, b_dense, c_dense))
    return tiles


def stage(s: str):
    print("[[BEGIN]]" + s, flush=True)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    src = ROOT / "mma_sync_hmma.cu"
    sha_src = sha(src)
    print("[[N]]flags=" + str(cuda_kernel_flags(src.read_text())), flush=True)
    if s == "compile":
        fn = load_cuda_entry(src, "probe_tile")
        bins = list((Path(os.environ["FK_KERNEL_BUILD_DIR"]) / fn.__module__).glob("*.so"))
        assert len(bins) == 1
        m = {
            "module": fn.__module__,
            "binary": str(bins[0]),
            "binary_sha256": sha(bins[0]),
            "source_sha256": sha_src,
        }
        (ROOT / "artifact.json").write_text(json.dumps(m, indent=2) + "\n")
        print("[[N]]compile=PASS " + json.dumps(m), flush=True)
        return

    m = json.loads((ROOT / "artifact.json").read_text())
    assert sha_src == m["source_sha256"]
    assert sha(Path(m["binary"])) == m["binary_sha256"]
    fn_tile = load_binary_entry(Path(m["binary"]), m["module"], "probe_tile")
    fn_cycles = load_binary_entry(Path(m["binary"]), m["module"], "probe_cycles")

    # Part 1: Bijection & Tile Numerics across feed_mode in (0, 1, 2) and use_bf16 in (False, True)
    tiles = make_tiles()
    tile_cases = 0
    tile_elements = 0
    max_diff = 0.0
    for name, a, b, c in tiles:
        ref = cpu_matmul_m16n8k16(a, b, c)
        for use_bf16 in (False, True):
            for feed_mode in (0, 1, 2):
                raw = fn_tile(a, b, c, feed_mode, use_bf16)
                assert len(raw) == 144
                assert raw[:8] == [-32768.0] * 8 and raw[136:] == [-32768.0] * 8, "guard overwritten"
                got = raw[8:136]
                assert all(math.isfinite(v) for v in got)
                err = max(abs(x - y) for x, y in zip(got, ref))
                max_diff = max(max_diff, err)
                assert err == 0.0, (name, use_bf16, feed_mode, err)
                tile_cases += 1
                tile_elements += len(got)

    print(f"[[N]]bijection_and_tiles cases={tile_cases} elements={tile_elements} max_diff={max_diff}", flush=True)

    # Part 2: Cycle measurements (Fact 1: chain distance D; Fact 2: quad-feed modes)
    clocks = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            t = time.monotonic()
            try:
                p = subprocess.run(
                    [
                        "nvidia-smi",
                        "-i",
                        "0",
                        "--query-gpu=uuid,clocks.sm,clocks.mem,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                clocks.append({"monotonic": t, "exit": p.returncode, "reading": p.stdout.strip()})
            except Exception as e:
                clocks.append({"monotonic": t, "error": repr(e)})
            stop.wait(0.05)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()

    nrep = 1024
    dist_rows = []
    feed_rows = []
    try:
        for threads in (128, 256):
            for repeat in range(8):
                # 2a) f16 chain distance D = 1, 2, 3, 4, 8
                d_list = (1, 2, 3, 4, 8) if repeat % 2 == 0 else (8, 4, 3, 2, 1)
                for d in d_list:
                    out, ticks = fn_cycles(0, d, threads, nrep)
                    assert all(math.isfinite(v) for v in out)
                    assert len(ticks) == threads // 32 and all(0 < t < 10**9 for t in ticks)
                    if repeat > 0:
                        dist_rows.append(
                            {
                                "dtype": "f16",
                                "D": d,
                                "threads": threads,
                                "warps_per_smsp": threads // 128,
                                "nrep": nrep,
                                "repeat": repeat,
                                "warp_ticks": ticks,
                                "cycles_per_hmma_per_warp": [t / (nrep * d) for t in ticks],
                            }
                        )
                # 2b) bf16 chain distance D = 1, 2, 4, 8
                bf_list = (1, 2, 4, 8) if repeat % 2 == 0 else (8, 4, 2, 1)
                for d in bf_list:
                    out, ticks = fn_cycles(1, d, threads, nrep)
                    assert all(math.isfinite(v) for v in out)
                    assert len(ticks) == threads // 32 and all(0 < t < 10**9 for t in ticks)
                    if repeat > 0:
                        dist_rows.append(
                            {
                                "dtype": "bf16",
                                "D": d,
                                "threads": threads,
                                "warps_per_smsp": threads // 128,
                                "nrep": nrep,
                                "repeat": repeat,
                                "warp_ticks": ticks,
                                "cycles_per_hmma_per_warp": [t / (nrep * d) for t in ticks],
                            }
                        )
                # 2c) quad feed modes 0 (row-wise LDS.128), 1 (quad-native LDS.128), 2 (ldmatrix.x4 80B pitch), 3 (ldmatrix.x4 64B pitch) -> 8 HMMAs/round
                f_list = (0, 1, 2, 3) if repeat % 2 == 0 else (3, 2, 1, 0)
                for fm in f_list:
                    out, ticks = fn_cycles(2, fm, threads, nrep)
                    assert all(math.isfinite(v) for v in out)
                    assert len(ticks) == threads // 32 and all(0 < t < 10**9 for t in ticks)
                    if repeat > 0:
                        feed_rows.append(
                            {
                                "feed_mode": fm,
                                "feed_name": [
                                    "row_lds128_80B",
                                    "quad_native_lds128",
                                    "ldmatrix_x4_80B",
                                    "ldmatrix_x4_64B_bankconf",
                                ][fm],
                                "threads": threads,
                                "warps_per_smsp": threads // 128,
                                "nrep": nrep,
                                "repeat": repeat,
                                "warp_ticks": ticks,
                                "cycles_per_hmma_per_warp": [t / (nrep * 8) for t in ticks],
                            }
                        )
    finally:
        stop.set()
        sampler.join(timeout=4)

    dist_summary = []
    for dtype, d_vals in [("f16", (1, 2, 3, 4, 8)), ("bf16", (1, 2, 4, 8))]:
        for threads in (128, 256):
            w_smsp = threads // 128
            for d in d_vals:
                r = [x for x in dist_rows if x["dtype"] == dtype and x["D"] == d and x["threads"] == threads]
                meds = [statistics.median(x["cycles_per_hmma_per_warp"]) for x in r]
                med_w = statistics.median(meds)
                dist_summary.append(
                    {
                        "dtype": dtype,
                        "D": d,
                        "threads": threads,
                        "warps_per_smsp": w_smsp,
                        "launches": len(r),
                        "cycles_per_hmma_per_warp": med_w,
                        "cycles_per_hmma_per_smsp": med_w / w_smsp,
                        "min_per_warp": min(meds),
                        "max_per_warp": max(meds),
                    }
                )

    feed_summary = []
    for threads in (128, 256):
        w_smsp = threads // 128
        for fm, fname in [
            (0, "row_lds128_80B"),
            (1, "quad_native_lds128"),
            (2, "ldmatrix_x4_80B"),
            (3, "ldmatrix_x4_64B_bankconf"),
        ]:
            r = [x for x in feed_rows if x["feed_mode"] == fm and x["threads"] == threads]
            meds = [statistics.median(x["cycles_per_hmma_per_warp"]) for x in r]
            med_w = statistics.median(meds)
            feed_summary.append(
                {
                    "feed_mode": fm,
                    "feed_name": fname,
                    "threads": threads,
                    "warps_per_smsp": w_smsp,
                    "launches": len(r),
                    "cycles_per_hmma_per_warp": med_w,
                    "cycles_per_hmma_per_smsp": med_w / w_smsp,
                    "min_per_warp": min(meds),
                    "max_per_warp": max(meds),
                }
            )

    print(
        f"PROBE PASS max_diff={max_diff:.1f} # mma-sync-hmma tile_cases={tile_cases} tile_elements={tile_elements}",
        flush=True,
    )
    res = {
        "tile_cases": tile_cases,
        "tile_elements": tile_elements,
        "max_diff": max_diff,
        "dist_summary": dist_summary,
        "feed_summary": feed_summary,
        "clocks_during_run": clocks,
        "dist_rows": dist_rows,
        "feed_rows": feed_rows,
    }
    (ROOT / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    for x in dist_summary:
        print("[[N]]dist " + json.dumps(x), flush=True)
    for x in feed_summary:
        print("[[N]]feed " + json.dumps(x), flush=True)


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
    for which, budget in [("compile", 180), ("run", 60)]:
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
