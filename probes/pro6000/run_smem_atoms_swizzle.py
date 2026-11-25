#!/usr/bin/env python3
"""016: SM120 shared-memory matrix atoms (stmatrix/ldmatrix), SW128/SW64 swizzle, merge-face LDS.128, and NCU counter probe."""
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


def probe_ncu_permissions():
    with tempfile.TemporaryDirectory(prefix="fk_ncu_016_") as tmp:
        tmp_dir = Path(tmp)
        cu_path = tmp_dir / "tiny.cu"
        bin_path = tmp_dir / "tiny"
        cu_path.write_text(
            r"""
#include <cuda_runtime.h>
__global__ void k(int* out) {
  __shared__ int s[32];
  s[threadIdx.x] = threadIdx.x;
  __syncthreads();
  out[threadIdx.x] = s[threadIdx.x ^ 1];
}
int main() {
  int* d = nullptr;
  cudaMalloc(&d, 128);
  k<<<1, 32>>>(d);
  cudaDeviceSynchronize();
  cudaFree(d);
  return 0;
}
""".strip()
            + "\n",
            encoding="utf-8",
        )
        subprocess.run(["nvcc", "-O3", "-arch=sm_120", str(cu_path), "-o", str(bin_path)], check=True, timeout=30)
        metrics = ",".join(
            [
                "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
                "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
            ]
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        proc = subprocess.run(
            ["ncu", "--metrics", metrics, "--csv", str(bin_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            timeout=25,
        )
        res = {
            "command": f"ncu --metrics {metrics} --csv <binary>",
            "exit_code": proc.returncode,
            "output": proc.stdout.strip(),
            "permission_granted": proc.returncode == 0 and "ERR_NVGPUCTRPERM" not in proc.stdout,
        }
        (ROOT / "ncu_probe.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(
            f"[[N]]ncu_probe exit={proc.returncode} permission_granted={res['permission_granted']}",
            flush=True,
        )
        return res


def expected_reg_val(tile, lane, q, st_trans, ld_trans):
    rb = q & 1
    cb = q >> 1
    r_sub = lane // 4
    c_sub = 2 * (lane % 4)
    # Effective transpose is XOR of st_trans and ld_trans within each 8x8 submatrix q
    eff_trans = st_trans ^ ld_trans
    if eff_trans == 0:
        r0, c0 = 8 * rb + r_sub, 8 * cb + c_sub
        r1, c1 = 8 * rb + r_sub, 8 * cb + c_sub + 1
    else:
        r0, c0 = 8 * rb + c_sub, 8 * cb + r_sub
        r1, c1 = 8 * rb + c_sub + 1, 8 * cb + r_sub
    v0 = tile[r0 * 16 + c0]
    v1 = tile[r1 * 16 + c1]
    return (v0 & 0xFFFF) | ((v1 & 0xFFFF) << 16)


def expected_smem_tile(tile, st_trans):
    out = [0] * 256
    for rb in range(2):
        for cb in range(2):
            for r in range(8):
                for c in range(8):
                    src_r = 8 * rb + (c if st_trans else r)
                    src_c = 8 * cb + (r if st_trans else c)
                    out[(8 * rb + r) * 16 + (8 * cb + c)] = tile[src_r * 16 + src_c]
    return out


def stage(name: str):
    print(f"[[BEGIN]]{name}", flush=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be 0")
    sys.path.insert(0, str(ROOT / "builder"))
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    source = ROOT / "smem_atoms_swizzle.cu"
    flags = cuda_kernel_flags(source.read_text(encoding="utf-8"))
    print(f"[[N]]flags={flags}", flush=True)
    assert flags == ["-O3", "--use_fast_math", "-arch=sm_120", "-lineinfo"], flags

    if name == "compile":
        probe_ncu_permissions()
        fn = load_cuda_entry(source, "run_bijection")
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
    run_bijection = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_bijection")
    run_cfrag_stsm_mma = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_cfrag_stsm_mma")
    run_smem_bench = load_binary_entry(Path(manifest["binary"]), manifest["module"], "run_smem_bench")

    # 1) Bijection tests for stmatrix.x4[.trans] and ldmatrix.x4[.trans] with row ramp, col ramp, and asymmetric coordinate ID
    row_ramp = [r for r in range(16) for _ in range(16)]
    col_ramp = [c for _ in range(16) for c in range(16)]
    coord_id = [r * 257 + c * 17 + 5 for r in range(16) for c in range(16)]
    bijection_cases = 0
    for pat_name, tile in (("row_ramp", row_ramp), ("col_ramp", col_ramp), ("coord_id", coord_id)):
        for use_sw128 in (0, 1):
            for st_trans in (0, 1):
                for ld_trans in (0, 1):
                    res = run_bijection(tile, use_sw128, st_trans, ld_trans)
                    regs = list(res["regs"])
                    smem = list(res["smem"])
                    exp_smem = expected_smem_tile(tile, st_trans)
                    assert smem == exp_smem, f"smem mismatch {pat_name} sw={use_sw128} st_t={st_trans}"
                    for lane in range(32):
                        for q in range(4):
                            got_w = regs[lane * 4 + q]
                            exp_w = expected_reg_val(tile, lane, q, st_trans, ld_trans)
                            assert got_w == exp_w, (
                                f"reg mismatch {pat_name} sw={use_sw128} st_t={st_trans} ld_t={ld_trans} "
                                f"lane={lane} q={q}: got={got_w:#x} exp={exp_w:#x}"
                            )
                    bijection_cases += 1
    print(f"[[N]]stsm_ldsm_bijection cases={bijection_cases} max_diff=0.0", flush=True)

    # 2) End-to-end C-fragment -> stmatrix.x4 -> SW128 B-face -> ldmatrix.x4.trans -> mma.sync.m16n8k16
    mma_cases = 0
    max_diff = 0.0
    # Identity, basis, row/col ramps, signed asymmetric integers
    test_pairs = [
        (
            [1.0 if r == c else 0.0 for r in range(16) for c in range(16)],
            [float(r * 16 + c - 128) for r in range(16) for c in range(16)],
        ),
        (
            [float((r + 1) * (c - 7)) for r in range(16) for c in range(16)],
            [1.0 if r == c else 0.0 for r in range(16) for c in range(16)],
        ),
        (
            [float(r) for r in range(16) for _ in range(16)],
            [float(c) for _ in range(16) for c in range(16)],
        ),
        (
            [float(((r * 5 + c * 3) % 11) - 5) for r in range(16) for c in range(16)],
            [float(((r * 7 - c * 2) % 9) - 4) for r in range(16) for c in range(16)],
        ),
    ]
    for a_mat, b_mat in test_pairs:
        got = run_cfrag_stsm_mma(a_mat, b_mat)
        assert len(got) == 256 and all(math.isfinite(x) for x in got)
        ref = []
        for r in range(16):
            for c in range(16):
                s = 0.0
                for k in range(16):
                    s += a_mat[r * 16 + k] * b_mat[k * 16 + c]
                ref.append(s)
        diff = max(abs(x - y) for x, y in zip(got, ref))
        max_diff = max(max_diff, diff)
        assert diff == 0.0, f"cfrag_stsm_mma diff={diff}"
        mma_cases += 1
    print(f"[[N]]cfrag_stsm_mma cases={mma_cases} elements={mma_cases * 256} max_diff={max_diff}", flush=True)

    # 3) Timing & byte-equality verification for:
    #    (a) stsm_ldsm_timing_k: unswizzled 128B pitch vs SW128 (4 stmatrix.x4 + 4 ldmatrix.x4.trans per iter)
    #    (b) merge_face_lds128_k: V0 (row map P=64, 8-way conflict) vs V1 (row map P=68, +16B pad) vs V2 (chunk map P=64)
    #    (c) sw64_store_width_k: narrow st.shared.u32 (16 writes/lane, 4-way conflict) vs wide st.shared.v4.b32 (4 writes/lane)
    iters = 512
    launches = 15

    stsm_timing = []
    for threads in (128, 256):
        for mode, mname in ((0, "unswizzled_128B"), (1, "sw128_xor")):
            for _ in range(2):
                run_smem_bench(0, mode, threads, iters)
            meds = []
            for _ in range(launches):
                r = run_smem_bench(0, mode, threads, iters)
                meds.append(statistics.median([c / iters for c in r["cycles"]]))
            rec = {
                "threads": threads,
                "mode": mode,
                "name": mname,
                "iters": iters,
                "launches": launches,
                "median_cycles_per_iter": statistics.median(meds),
                "min_cycles_per_iter": min(meds),
                "max_cycles_per_iter": max(meds),
                "cycles_per_stsm_ldsm_pair": statistics.median(meds) / 4.0,
            }
            stsm_timing.append(rec)
            print(f"[[N]]stsm_timing {json.dumps(rec)}", flush=True)

    merge_timing = []
    ref_merge_data = None
    for threads in (128, 256):
        for mode, mname in ((0, "V0_rowmap_P64_8way"), (1, "V1_rowmap_P68_pad16B"), (2, "V2_chunkmap_P64")):
            r_warm = run_smem_bench(1, mode, threads, iters)
            data = list(r_warm["data"])
            if ref_merge_data is None:
                ref_merge_data = data
            else:
                assert data == ref_merge_data, f"merge face data mismatch in {mname}"
            meds = []
            for _ in range(launches):
                r = run_smem_bench(1, mode, threads, iters)
                meds.append(statistics.median([c / iters for c in r["cycles"]]))
            rec = {
                "threads": threads,
                "mode": mode,
                "name": mname,
                "iters": iters,
                "launches": launches,
                "median_cycles_per_iter": statistics.median(meds),
                "min_cycles_per_iter": min(meds),
                "max_cycles_per_iter": max(meds),
                "cycles_per_lds128": statistics.median(meds) / 8.0,
            }
            merge_timing.append(rec)
            print(f"[[N]]merge_timing {json.dumps(rec)}", flush=True)

    sw64_timing = []
    for threads in (128, 256):
        ref_face = None
        for mode, mname in ((0, "sw64_u32_narrow_16x"), (1, "sw64_v4_wide_4x")):
            r_warm = run_smem_bench(2, mode, threads, iters)
            face = list(r_warm["face"])
            if ref_face is None:
                ref_face = face
            else:
                assert face == ref_face, f"SW64 face bitwise mismatch between u32 and v4 at threads={threads}"
            meds = []
            for _ in range(launches):
                r = run_smem_bench(2, mode, threads, iters)
                meds.append(statistics.median([c / iters for c in r["cycles"]]))
            rec = {
                "threads": threads,
                "mode": mode,
                "name": mname,
                "iters": iters,
                "launches": launches,
                "median_cycles_per_iter": statistics.median(meds),
                "min_cycles_per_iter": min(meds),
                "max_cycles_per_iter": max(meds),
                "bitwise_identical_to_u32": True,
            }
            sw64_timing.append(rec)
            print(f"[[N]]sw64_timing {json.dumps(rec)}", flush=True)

    results = {
        "overall_max_diff": max_diff,
        "bijection_cases": bijection_cases,
        "cfrag_stsm_mma_cases": mma_cases,
        "stsm_ldsm_timing": stsm_timing,
        "merge_face_lds128_timing": merge_timing,
        "sw64_store_width_timing": sw64_timing,
        "ncu_probe": json.loads((ROOT / "ncu_probe.json").read_text(encoding="utf-8")),
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    total_cases = bijection_cases + mma_cases + 6 + 4
    print(
        f"PROBE PASS max_diff={max_diff} # smem-atoms-swizzle cases={total_cases}",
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
        expected = "[[N]]compile=PASS" if name == "compile" else "PROBE PASS max_diff=0.0 # smem-atoms-swizzle"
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
