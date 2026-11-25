#!/usr/bin/env python3
"""017: SM120 compiler lowering & codegen probe (dynamic smem addressing, LDG prologue clamping, and branch-free select mask)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent


def stage(name: str):
    print(f"[[BEGIN]]{name}", flush=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be 0")
    sys.path.insert(0, str(ROOT / "builder"))
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    source = ROOT / "codegen_lowering_opts.cu"
    flags = cuda_kernel_flags(source.read_text(encoding="utf-8"))
    print(f"[[N]]flags={flags}", flush=True)
    assert flags == ["-O3", "--use_fast_math", "-arch=sm_120", "-lineinfo"], flags

    if name == "compile":
        fn = load_cuda_entry(source, "run_smem_addr")
        binaries = list((Path(os.environ["FK_KERNEL_BUILD_DIR"]) / fn.__module__).glob("*.so"))
        assert len(binaries) == 1, binaries
        manifest = {
            "module": fn.__module__,
            "binary": str(binaries[0]),
            "binary_sha256": hashlib.sha256(binaries[0].read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }
        (ROOT / "artifact.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[[N]]compile=PASS {json.dumps(manifest)}", flush=True)
        return

    manifest = json.loads((ROOT / "artifact.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["source_sha256"]
    run_smem_addr = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_smem_addr")
    run_ptr_chase = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_ptr_chase")
    run_ldg_prologue = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_ldg_prologue")
    run_select_mask = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_select_mask")

    max_diff = 0.0

    # =========================================================================
    # 1) Dynamic shared memory addressing (4 spellings + pointer chase)
    # =========================================================================
    idx = [(i * 37 + 13) & 255 for i in range(256)]
    ref_out = []
    for tid in range(256):
        s_i = (tid % 37) + 1
        idx0 = idx[tid]
        for k in range(8):
            pos = (idx0 + k * 19) & 255
            s_i += pos * 3 + 7
        f_id = tid & 63
        f_sum = float(f_id) + float(f_id + 1) + float(f_id + 2) + float(f_id + 3)
        ref_out.append(float(s_i) + f_sum)

    smem_addr_results = []
    for mode, mname in (
        (0, "anti_uintptr_roundtrip"),
        (1, "spelling_A_ptr_offset"),
        (2, "spelling_B_align1024"),
        (3, "spelling_C_inline_ptx"),
    ):
        res = run_smem_addr(mode, idx)
        got = list(res["out"])
        rem = int(res["rem1024"])
        diff = max(abs(a - b) for a, b in zip(got, ref_out))
        max_diff = max(max_diff, diff)
        assert diff == 0.0, f"smem_addr {mname} diff={diff}"
        if mode == 2:
            assert rem == 0, f"spelling B expected rem1024==0, got {rem}"
        rec = {"mode": mode, "name": mname, "rem1024": rem, "max_diff": diff}
        smem_addr_results.append(rec)
        print(f"[[N]]smem_addr {json.dumps(rec)}", flush=True)

    # Single-lane pointer chase (512 iters x 8 hops = 4096 hops, 10 launches)
    chase_iters = 512
    chase_hops = chase_iters * 8
    cur_ref = 0
    for _ in range(chase_hops):
        cur_ref = (cur_ref * 5 + 1) & 255

    ptr_chase_results = []
    for mode, mname in ((0, "anti_generic_LDE"), (1, "spelling_A_shared_LDS")):
        for _ in range(2):
            r = run_ptr_chase(mode, chase_iters)
            assert int(r["val"]) == cur_ref
        hops_list = []
        for _ in range(10):
            r = run_ptr_chase(mode, chase_iters)
            assert int(r["val"]) == cur_ref
            hops_list.append(float(r["cycles"]) / chase_hops)
        rec = {
            "mode": mode,
            "name": mname,
            "hops": chase_hops,
            "median_cycles_per_hop": statistics.median(hops_list),
            "min_cycles_per_hop": min(hops_list),
            "max_cycles_per_hop": max(hops_list),
        }
        ptr_chase_results.append(rec)
        print(f"[[N]]ptr_chase {json.dumps(rec)}", flush=True)

    # =========================================================================
    # 2) Predicated zero-fill LDG vs address-clamped LDG before HMMA
    # =========================================================================
    # Allocate 160 rows x 32 uint32 (each row has 4 blocks of 8 uint32, 32B aligned)
    buf = []
    for r in range(160):
        val = 0x38003800 if (r % 2 == 0) else 0x3C003C00
        buf.extend([val] * 32)

    ldg_prologue_results = []
    for M in (64, 96, 128):
        r0 = run_ldg_prologue(0, buf, M, 1.25)
        r1 = run_ldg_prologue(1, buf, M, 1.25)
        out0 = list(r0["out"])
        out1 = list(r1["out"])
        diff = max(abs(a - b) for a, b in zip(out0, out1))
        max_diff = max(max_diff, diff)
        assert diff == 0.0, f"ldg_prologue mismatch at M={M}: diff={diff}"
        c0_meds = []
        c1_meds = []
        for _ in range(10):
            c0 = list(run_ldg_prologue(0, buf, M, 1.25)["cycles"])
            c1 = list(run_ldg_prologue(1, buf, M, 1.25)["cycles"])
            c0_meds.append(statistics.median(c0))
            c1_meds.append(statistics.median(c1))
        rec = {
            "M": M,
            "max_diff_vs_zerofill": diff,
            "zerofill_median_cycles": statistics.median(c0_meds),
            "clamped_median_cycles": statistics.median(c1_meds),
        }
        ldg_prologue_results.append(rec)
        print(f"[[N]]ldg_prologue {json.dumps(rec)}", flush=True)

    # =========================================================================
    # 3) Branch-free select mask (4 forms x 2 downstreams x {128, 256} threads)
    # =========================================================================
    sel_iters = 512
    sel_launches = 15
    packed_mask = 0x01000101
    park = -16.0
    select_results = []
    for down, dname in ((0, "fma_bound"), (1, "alu_fmnmx_bound")):
        for threads in (128, 256):
            ref_vals = None
            for form, fname in (
                (0, "cpp_ternary"),
                (1, "ptx_selp"),
                (2, "bitmask_lop3"),
                (3, "float_mul_add"),
            ):
                r_warm = run_select_mask(form, down, threads, sel_iters, packed_mask, park)
                vals = list(r_warm["val"])
                assert all(math.isfinite(v) for v in vals)
                if ref_vals is None:
                    ref_vals = vals
                    diff = 0.0
                else:
                    diff = max(abs(a - b) for a, b in zip(vals, ref_vals))
                max_diff = max(max_diff, diff)
                assert diff <= 1e-5, f"select_mask mismatch {fname} {dname}: {diff}"
                meds = []
                for _ in range(sel_launches):
                    r = run_select_mask(form, down, threads, sel_iters, packed_mask, park)
                    meds.append(statistics.median([c / sel_iters for c in r["cycles"]]))
                rec = {
                    "downstream": dname,
                    "threads": threads,
                    "form": form,
                    "name": fname,
                    "iters": sel_iters,
                    "launches": sel_launches,
                    "median_cycles_per_iter": statistics.median(meds),
                    "min_cycles_per_iter": min(meds),
                    "max_cycles_per_iter": max(meds),
                    "max_diff_vs_ternary": diff,
                }
                select_results.append(rec)
                print(f"[[N]]select_mask {json.dumps(rec)}", flush=True)

    results = {
        "overall_max_diff": max_diff,
        "smem_addr": smem_addr_results,
        "ptr_chase": ptr_chase_results,
        "ldg_prologue": ldg_prologue_results,
        "select_mask": select_results,
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"PROBE PASS max_diff={max_diff} # codegen-lowering-opts cases=23", flush=True)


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
    for name, budget in (("compile", 180), ("run", 60)):
        started = time.monotonic()
        logfile = ROOT / f"{name}.log"
        with logfile.open("x", encoding="utf-8") as stream:
            child = subprocess.Popen(
                [sys.executable, "-u", __file__, name],
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = child.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                rc = 124
        body = logfile.read_text(encoding="utf-8")
        print(body, end="", flush=True)
        expected = "[[N]]compile=PASS" if name == "compile" else "PROBE PASS max_diff="
        ok = rc == 0 and expected in body
        outcomes.append(
            {"stage": name, "exit": rc, "wall_seconds": round(time.monotonic() - started, 3), "pass": ok}
        )
        if not ok:
            print(f"PROBE FAIL max_diff=nan # {name} exit={rc}", flush=True)
            break
    print("DIGEST " + json.dumps(outcomes), flush=True)
    return 0 if len(outcomes) == 2 and all(x["pass"] for x in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
