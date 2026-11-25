#!/usr/bin/env python3
"""Compile with the unmodified repository builder; run cached binary separately."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
SIZES = (1, 31, 255, 256, 257, 1023, 4097)


def stage(name):
    print(f"[[BEGIN]]{name}", flush=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be 0")
    sys.path.insert(0, str(ROOT / "builder"))
    from leaderboard import load_cuda_entry, load_binary_entry, cuda_kernel_flags
    source = ROOT / "cuda_smoke.cu"
    flags = cuda_kernel_flags(source.read_text())
    print(f"[[N]]flags={flags}", flush=True)
    assert flags == ["-O3", "--use_fast_math", "-arch=sm_120", "-lineinfo"]
    if name == "compile":
        fn = load_cuda_entry(source, "copy_probe")
        binaries = list((Path(os.environ["FK_KERNEL_BUILD_DIR"]) / fn.__module__).glob("*.so"))
        assert len(binaries) == 1, binaries
        manifest = {"module": fn.__module__, "binary": str(binaries[0]),
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        (ROOT / "artifact.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"[[N]]artifact={manifest}", flush=True)
        print("[[N]]compile=PASS builder=load_cuda_entry", flush=True)
    else:
        manifest = json.loads((ROOT / "artifact.json").read_text())
        assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["source_sha256"]
        # No compilation in the GPU process: same binary produced by load_cuda_entry.
        fn = load_binary_entry(Path(manifest["binary"]), manifest["module"], "copy_probe")
        maximum = 0.0
        for n in SIZES:
            # Unique exact float32 integers in each sample; includes negatives and zero.
            reference = [float(i - n // 2) for i in range(n)]
            got = fn(reference)
            assert len(got) == n + 2
            assert got[0] == got[-1] == -8192.0, "guard overwritten"
            assert all(math.isfinite(v) for v in got)
            diff = max(abs(a - b) for a, b in zip(got[1:-1], reference))
            maximum = max(maximum, diff)
            print(f"[[N]]n={n} elements={n} max_diff={diff} guards=PASS finite=PASS", flush=True)
            assert diff == 0.0
        print(f"PROBE PASS max_diff={maximum} # launch-readback samples=7 elements={sum(SIZES)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("all", "compile", "run"), default="all", nargs="?")
    args = parser.parse_args()
    if args.stage != "all":
        try:
            stage(args.stage)
        except Exception:
            traceback.print_exc()
            print(f"PROBE FAIL max_diff=nan # {args.stage}", flush=True)
            return 1
        return 0
    outcomes = []
    for name, budget in (("compile", 180), ("run", 30)):
        started = time.monotonic()
        logfile = ROOT / f"{name}.log"
        with logfile.open("x") as stream:
            child = subprocess.Popen([sys.executable, "-u", __file__, name],
                                     stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                rc = child.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                # Only our new probe process group, never existing service processes.
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                rc = 124
        body = logfile.read_text()
        print(body, end="", flush=True)
        expected = "[[N]]compile=PASS builder=load_cuda_entry" if name == "compile" else "PROBE PASS max_diff=0.0 # launch-readback"
        ok = rc == 0 and expected in body
        outcomes.append({"stage": name, "exit": rc, "wall_seconds": round(time.monotonic()-started, 3), "pass": ok})
        if not ok:
            print(f"PROBE FAIL max_diff=nan # {name} exit={rc}", flush=True)
            break
    print("DIGEST " + json.dumps(outcomes), flush=True)
    return 0 if len(outcomes) == 2 and all(x["pass"] for x in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
