#!/usr/bin/env python3
"""015: SM120 compile-time instruction boundary matrix + runtime GPU probe for elect.sync, mbarrier wait encodings, and cp.async.bulk."""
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
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parent

COMPILE_SNIPPETS = {
    "elect_sync": r"""
#include <cstdint>
__global__ void k(uint32_t* out) {
  uint32_t rx = 0, px = 0;
  asm volatile("{\n.reg .b32 r;\n.reg .pred p;\nelect.sync r|p, %2;\n@p mov.b32 %1, 1;\nmov.b32 %0, r;\n}" : "+r"(rx), "+r"(px) : "r"(0xffffffffu));
  *out = (px << 8) | rx;
}
""",
    "mbarrier_cta": r"""
#include <cstdint>
__global__ void k(uint32_t* out) {
  __shared__ __align__(8) uint64_t bar;
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(a) : "memory");
  __syncthreads();
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
  uint32_t ok1 = 0, ok2 = 0, ok3 = 0;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok1) : "r"(a) : "memory");
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0, 1000;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok2) : "r"(a) : "memory");
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(ok3) : "r"(a) : "memory");
  if (threadIdx.x == 0) *out = ok1 + ok2 + ok3;
}
""",
    "cp_async_bulk_shared_cluster": r"""
#include <cstdint>
__global__ void k(const void* src, uint32_t* out) {
  __shared__ __align__(16) uint32_t dst[32];
  __shared__ __align__(8) uint64_t bar;
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 128;" :: "r"(b) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" :: "r"(d), "l"(src), "r"(b) : "memory");
  }
  __syncthreads();
  *out = dst[0];
}
""",
    "cp_async_bulk_shared_cta": r"""
#include <cstdint>
__global__ void k(const void* src, uint32_t* out) {
  __shared__ __align__(16) uint32_t dst[32];
  __shared__ __align__(8) uint64_t bar;
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 128;" :: "r"(b) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" :: "r"(d), "l"(src), "r"(b) : "memory");
  }
  __syncthreads();
  *out = dst[0];
}
""",
    "clusterlaunchcontrol_try_cancel": r"""
#include <cstdint>
__global__ void k(uint32_t* out) {
  __shared__ __align__(16) uint32_t resp[4];
  __shared__ __align__(8) uint64_t bar;
  uint32_t r = static_cast<uint32_t>(__cvta_generic_to_shared(resp));
  uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  if (threadIdx.x == 0) {
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%0], [%1];" :: "r"(r), "r"(b) : "memory");
  }
  __syncthreads();
  *out = resp[0];
}
""",
    "tcgen05_alloc": r"""
#include <cstdint>
__global__ void k(uint32_t* out) {
  __shared__ uint32_t holder;
  uint32_t h = static_cast<uint32_t>(__cvta_generic_to_shared(&holder));
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" :: "r"(h) : "memory");
  *out = holder;
}
""",
    "tcgen05_mma": r"""
#include <cstdint>
__global__ void k(uint32_t d_tmem, uint64_t da, uint64_t db, uint32_t idesc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\ntcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}" :: "r"(d_tmem), "l"(da), "l"(db), "r"(idesc) : "memory");
}
""",
}


def run_compile_matrix():
    matrix = []
    with tempfile.TemporaryDirectory(prefix="fk_isa_015_") as tmp:
        tmp_dir = Path(tmp)
        for name, src in COMPILE_SNIPPETS.items():
            cu_path = tmp_dir / f"{name}.cu"
            cu_path.write_text(src.strip() + "\n", encoding="utf-8")
            for arch in ("sm_120", "sm_120a"):
                obj_path = tmp_dir / f"{name}_{arch}.o"
                cmd = ["nvcc", "-O3", f"-arch={arch}", "-c", str(cu_path), "-o", str(obj_path)]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
                sass_lines = []
                if proc.returncode == 0 and obj_path.is_file():
                    dump = subprocess.run(
                        ["cuobjdump", "--dump-sass", str(obj_path)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=20,
                    )
                    for ln in dump.stdout.splitlines():
                        s = ln.strip()
                        if s.startswith("/*") and "*/" in s:
                            sass_lines.append(s)
                entry = {
                    "snippet": name,
                    "arch": arch,
                    "exit_code": proc.returncode,
                    "output": proc.stdout.strip(),
                    "sass_instructions": sass_lines,
                }
                matrix.append(entry)
                print(
                    f"[[N]]isa_matrix snippet={name} arch={arch} exit={proc.returncode} sass_count={len(sass_lines)}",
                    flush=True,
                )
    (ROOT / "compile_matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    return matrix


def stage(name: str):
    print(f"[[BEGIN]]{name}", flush=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be 0")
    sys.path.insert(0, str(ROOT / "builder"))
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    source = ROOT / "arch_boundary_sync.cu"
    flags = cuda_kernel_flags(source.read_text(encoding="utf-8"))
    print(f"[[N]]flags={flags}", flush=True)
    assert flags == ["-O3", "--use_fast_math", "-arch=sm_120", "-lineinfo"], flags

    if name == "compile":
        matrix = run_compile_matrix()
        # Verify expected compile boundaries
        by_key = {(x["snippet"], x["arch"]): x for x in matrix}
        for ok_name in (
            "elect_sync",
            "mbarrier_cta",
            "cp_async_bulk_shared_cluster",
            "cp_async_bulk_shared_cta",
            "clusterlaunchcontrol_try_cancel",
        ):
            for arch in ("sm_120", "sm_120a"):
                assert by_key[(ok_name, arch)]["exit_code"] == 0, by_key[(ok_name, arch)]
        for reject_name in ("tcgen05_alloc", "tcgen05_mma"):
            for arch in ("sm_120", "sm_120a"):
                assert by_key[(reject_name, arch)]["exit_code"] != 0, by_key[(reject_name, arch)]
                assert "not supported on .target 'sm_120'" in by_key[(reject_name, arch)]["output"]

        fn = load_cuda_entry(source, "run_elect_contracts")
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
    run_elect_contracts = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_elect_contracts")
    run_timing_bench = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_timing_bench")
    run_bulk_gather = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_bulk_gather")

    # 1) Verify elect_one + mbarrier publication contracts (R0..R4 + parity convention)
    c_res = run_elect_contracts(20261125)
    counts = list(c_res["counts"])
    leaders = list(c_res["leaders"])
    pub = list(c_res["pub"])
    r0 = counts[0:4]
    r1 = counts[4:8]
    r2 = counts[8:12]
    par_conv = counts[12:16]
    r4 = counts[16:20]
    assert r0 == [32, 32, 32, 32], f"R0 mismatch: {r0}"
    assert r1 == [1, 1, 1, 1], f"R1 mismatch: {r1}"
    assert r2 == [1, 0, 0, 0], f"R2 mismatch: {r2}"
    assert par_conv == [1, 0, 1, 0], f"parity convention mismatch: {par_conv}"
    assert r4 == [1, 1, 1, 1], f"R4 mismatch: {r4}"
    for w, l in enumerate(leaders):
        assert 0 <= l < 13 + w, f"leader lane {l} outside active mask for warp {w}"
    assert all(x == 20261125 for x in pub), "mbarrier publish mismatch"
    print(
        f"[[N]]elect_contracts R0={r0} R1={r1} R2={r2} parity={par_conv} R4={r4} leaders={leaders} pub_ok=True",
        flush=True,
    )

    # 2) Verify cp.async.bulk 1D gather ring (both .shared::cluster and .shared::cta spellings)
    num_rows = 32
    A_table = [float(r * 1000 + i) for r in range(num_rows) for i in range(256)]
    B_table = [float(-(r * 100 + i)) for r in range(num_rows) for i in range(32)]
    bulk_cases = 0
    bulk_elements = 0
    max_diff = 0.0
    for scope_mode, scope_name in ((0, "shared_cluster"), (1, "shared_cta")):
        for ctas in (1, 4):
            for ntile in (1, 3, 4):
                total_rows = ctas * ntile * 4
                idx = []
                for p in range(total_rows):
                    if p % 5 == 2 or p == total_rows - 1:
                        idx.append(-1)  # negative sentinel clamped to row 0
                    else:
                        idx.append((p * 7 + 3) % num_rows)
                got = run_bulk_gather(A_table, B_table, idx, ctas, ntile, scope_mode)
                out_elems = total_rows * 288
                assert len(got) == out_elems + 8
                assert got[:4] == [-16384.0] * 4 and got[-4:] == [-16384.0] * 4, "bulk guard overwritten"
                payload = got[4:-4]
                assert all(math.isfinite(x) for x in payload)
                ref = []
                for rid in idx:
                    clamped = 0 if rid < 0 else rid
                    ref.extend(A_table[clamped * 256 : (clamped + 1) * 256])
                    ref.extend(B_table[clamped * 32 : (clamped + 1) * 32])
                diff = max(abs(a - b) for a, b in zip(payload, ref))
                max_diff = max(max_diff, diff)
                assert diff == 0.0, f"bulk mismatch scope={scope_name} ctas={ctas} ntile={ntile} diff={diff}"
                bulk_cases += 1
                bulk_elements += out_elems
    print(f"[[N]]bulk_gather cases={bulk_cases} elements={bulk_elements} max_diff={max_diff}", flush=True)

    # 3) Timing & clock64 measurements (20 launches per setting after 2 warmups)
    iters = 1024
    launches = 20
    elect_summary = []
    for mode, mode_name in ((0, "elect_sync"), (1, "lane0_branch")):
        for _ in range(2):
            r = run_timing_bench(0, mode, 1, 128, iters)
            assert list(r["val"]) == [iters + 1] * 4
        launch_medians = []
        for _ in range(launches):
            r = run_timing_bench(0, mode, 1, 128, iters)
            assert list(r["val"]) == [iters + 1] * 4
            per_warp = [c / iters for c in r["cycles"]]
            launch_medians.append(statistics.median(per_warp))
        rec = {
            "mode": mode,
            "name": mode_name,
            "iters": iters,
            "launches": launches,
            "median_cycles_per_iter": statistics.median(launch_medians),
            "min_cycles_per_iter": min(launch_medians),
            "max_cycles_per_iter": max(launch_medians),
        }
        elect_summary.append(rec)
        print(f"[[N]]elect_timing {json.dumps(rec)}", flush=True)

    fastpath_summary = []
    for mode, mode_name in ((0, "try_wait_nohint"), (1, "try_wait_hint1000"), (2, "test_wait_spin")):
        for _ in range(2):
            r = run_timing_bench(1, mode, 1, 128, iters)
            assert list(r["val"]) == [iters * 2] * 4
        launch_medians = []
        for _ in range(launches):
            r = run_timing_bench(1, mode, 1, 128, iters)
            assert list(r["val"]) == [iters * 2] * 4
            per_warp = [c / iters for c in r["cycles"]]
            launch_medians.append(statistics.median(per_warp))
        rec = {
            "mode": mode,
            "name": mode_name,
            "iters": iters,
            "launches": launches,
            "median_cycles_per_wait": statistics.median(launch_medians),
            "min_cycles_per_wait": min(launch_medians),
            "max_cycles_per_wait": max(launch_medians),
        }
        fastpath_summary.append(rec)
        print(f"[[N]]mbar_fastpath {json.dumps(rec)}", flush=True)

    pingpong_summary = []
    pp_iters = 512
    expected_sum = pp_iters * (pp_iters + 1) // 2
    for ctas in (1, 32):
        for mode, mode_name in ((0, "try_wait_nohint"), (1, "try_wait_hint1000"), (2, "test_wait_spin")):
            for _ in range(2):
                r = run_timing_bench(2, mode, ctas, 64, pp_iters)
                vals = list(r["val"])
                assert vals[0::2] == [0] * ctas and vals[1::2] == [expected_sum] * ctas
            prod_medians = []
            cons_medians = []
            both_medians = []
            for _ in range(launches):
                r = run_timing_bench(2, mode, ctas, 64, pp_iters)
                vals = list(r["val"])
                cycs = list(r["cycles"])
                assert vals[0::2] == [0] * ctas and vals[1::2] == [expected_sum] * ctas
                prod_c = [c / pp_iters for c in cycs[0::2]]
                cons_c = [c / pp_iters for c in cycs[1::2]]
                both_c = [c / pp_iters for c in cycs]
                prod_medians.append(statistics.median(prod_c))
                cons_medians.append(statistics.median(cons_c))
                both_medians.append(statistics.median(both_c))
            rec = {
                "ctas": ctas,
                "mode": mode,
                "name": mode_name,
                "iters": pp_iters,
                "launches": launches,
                "median_cycles_per_handshake": statistics.median(both_medians),
                "min_cycles_per_handshake": min(both_medians),
                "max_cycles_per_handshake": max(both_medians),
                "producer_median_cycles": statistics.median(prod_medians),
                "consumer_median_cycles": statistics.median(cons_medians),
            }
            pingpong_summary.append(rec)
            print(f"[[N]]mbar_pingpong {json.dumps(rec)}", flush=True)

    results = {
        "overall_max_diff": max_diff,
        "elect_contracts": {
            "R0_no_elect": r0,
            "R1_warp_elect": r1,
            "R2_cta_elect": r2,
            "parity_convention_fresh_count1": {
                "before_arrive_parity1": par_conv[0],
                "before_arrive_parity0": par_conv[1],
                "after_arrive_parity0": par_conv[2],
                "after_arrive_parity1": par_conv[3],
            },
            "R4_divergent_activemask_counts": r4,
            "R4_divergent_leaders": leaders,
            "R3_published_all_128": True,
        },
        "bulk_gather": {
            "cases": bulk_cases,
            "elements": bulk_elements,
            "max_diff": max_diff,
        },
        "elect_timing": elect_summary,
        "mbar_fastpath": fastpath_summary,
        "mbar_pingpong": pingpong_summary,
        "compile_matrix": json.loads((ROOT / "compile_matrix.json").read_text(encoding="utf-8")),
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        f"PROBE PASS max_diff={max_diff} # arch-boundary-sync bulk_cases={bulk_cases} bulk_elements={bulk_elements}",
        flush=True,
    )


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
        expected = "[[N]]compile=PASS" if name == "compile" else "PROBE PASS max_diff=0.0 # arch-boundary-sync"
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
