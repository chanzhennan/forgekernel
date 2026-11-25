#!/usr/bin/env python3
"""018: PDL (griddepcontrol), Softmax segment ILP & named-barrier handoff, RMEM runtime-index local frame, and RMEM BF16 widen transient on SM120."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "builder"))


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_mod(binary_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, binary_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage(which: str):
    print("[[BEGIN]]" + which, flush=True)
    import torch
    from leaderboard import cuda_kernel_flags, load_cuda_entry

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    src = ROOT / "pdl_ilp_rmem.cu"
    print("[[N]]flags=" + str(cuda_kernel_flags(src.read_text())), flush=True)
    if which == "compile":
        fn = load_cuda_entry(src, "run_pdl_pair")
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
    mod = load_mod(Path(artifact["binary"]), artifact["module"])
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0)
    torch.manual_seed(20261125)

    overall_max_diff = 0.0

    # =========================================================================
    # 1) PDL (griddepcontrol.launch_dependents / griddepcontrol.wait)
    # =========================================================================
    pdl_results = {"numeric": [], "early_launch_timestamps": [], "paired_timing": []}
    # 1a: Numeric & early-launch globaltimer overlap check (small co-resident grid: 32 blocks * 128 threads * 8 elems = 32,768 floats)
    blocks_small = 32
    elems_pt = 8
    n_small = blocks_small * 128 * elems_pt
    x_small = torch.randint(-512, 513, (n_small,), dtype=torch.int32).float().cuda()
    ref_small = (x_small * 1.25 + 3.0) * 2.0 - 1.0
    mid_small = torch.empty_like(x_small)
    out_small = torch.empty_like(x_small)
    ts_a = torch.zeros((blocks_small,), dtype=torch.int64, device="cuda")
    ts_b = torch.zeros((blocks_small,), dtype=torch.int64, device="cuda")

    for mode, mname in [
        (0, "plain_launch"),
        (1, "pdl_end_trigger"),
        (2, "pdl_early_trigger"),
        (3, "pdl_insns_numAttrs0"),
    ]:
        # Spin ~300,000 cycles (~130 us at 2.3 GHz) after early trigger in A to measure B prologue overlap
        gaps_ns = []
        max_d = 0.0
        for rep in range(6):
            mid_small.fill_(-9999.0)
            out_small.fill_(-9999.0)
            ts_a.zero_()
            ts_b.zero_()
            mod.run_pdl_pair(x_small, mid_small, out_small, ts_a, ts_b, mode, elems_pt, 300000)
            torch.cuda.synchronize()
            d = (out_small - ref_small).abs().max().item()
            assert d == 0.0, f"PDL numeric mismatch in {mname}: {d}"
            max_d = max(max_d, d)
            if rep >= 1:
                # B prologue earliest timestamp minus A end latest timestamp (in ns, %globaltimer)
                a_end_max = int(ts_a.max().item())
                b_pro_min = int(ts_b.min().item())
                gaps_ns.append(b_pro_min - a_end_max)
        overall_max_diff = max(overall_max_diff, max_d)
        row = {
            "mode": mode,
            "name": mname,
            "blocks": blocks_small,
            "elements": n_small,
            "max_diff": max_d,
            "b_prologue_minus_a_end_ns_median": statistics.median(gaps_ns),
            "b_prologue_minus_a_end_ns_samples": gaps_ns,
        }
        pdl_results["early_launch_timestamps"].append(row)
        print("[[N]]pdl_timestamp " + json.dumps(row), flush=True)

    # Verify that with early trigger + attr=1, B's prologue starts BEFORE A's end (negative gap),
    # whereas plain launch and numAttrs=0 start AFTER A's end (positive gap).
    assert pdl_results["early_launch_timestamps"][0]["b_prologue_minus_a_end_ns_median"] > 0
    assert pdl_results["early_launch_timestamps"][2]["b_prologue_minus_a_end_ns_median"] < 0
    assert pdl_results["early_launch_timestamps"][3]["b_prologue_minus_a_end_ns_median"] > 0

    # 1b: Paired timing with original timing.py (no spin, A writes 4,194,304 floats = 16 MiB, B reads & writes 16 MiB)
    n_pdl = 4194304
    elems_pt_big = 32
    x_pdl = torch.randint(-512, 513, (n_pdl,), dtype=torch.int32).float().cuda()
    ref_pdl = (x_pdl * 1.25 + 3.0) * 2.0 - 1.0
    mid_ref = torch.empty_like(x_pdl)
    out_ref = torch.empty_like(x_pdl)
    mid_ker = torch.empty_like(x_pdl)
    out_ker = torch.empty_like(x_pdl)
    empty_ts = torch.empty((0,), dtype=torch.int64, device="cuda")

    for cand_mode, cand_name in [(1, "pdl_end_trigger"), (2, "pdl_early_trigger")]:
        ref_fn = lambda: mod.run_pdl_pair(x_pdl, mid_ref, out_ref, empty_ts, empty_ts, 0, elems_pt_big, 0)
        ker_fn = lambda: mod.run_pdl_pair(x_pdl, mid_ker, out_ker, empty_ts, empty_ts, cand_mode, elems_pt_big, 0)
        ref_fn()
        ker_fn()
        torch.cuda.synchronize()
        assert torch.equal(out_ref, ref_pdl) and torch.equal(out_ker, ref_pdl)
        for repeat in range(2):
            paired = timing.measure_paired(ker_fn, ref_fn)
            perf = timing.paired_performance(paired, e2e_key="pdl_pair_median_ms", ndigits=8)
            valid = all(
                paired[side].get("host_bound_ratio", float("inf")) < timing.HOST_BOUND_RATIO_WARN
                for side in ["kernel", "ref"]
            )
            t_row = {
                "n_floats": n_pdl,
                "candidate": cand_name,
                "reference": "plain_launch",
                "repeat": repeat,
                "paired": paired,
                "performance": perf,
                "device_window_valid": valid,
            }
            pdl_results["paired_timing"].append(t_row)
            print("[[N]]pdl_paired " + json.dumps(t_row), flush=True)
    del x_pdl, ref_pdl, mid_ref, out_ref, mid_ker, out_ker
    torch.cuda.empty_cache()

    # =========================================================================
    # 2) Softmax Segment ILP & Named-Barrier Handoff
    # =========================================================================
    softmax_results = {"handoff": [], "ilp": [], "byte_flags": []}
    # 2a: Named-barrier handoff (kOrder=0 after vs kOrder=1 before bar.arrive 1, 256)
    acc_in = torch.randint(-64, 65, (128 * 32,), dtype=torch.int32).float().cuda()
    mold = torch.randint(-8, 0, (128,), dtype=torch.int32).float().cuda()
    mnew = mold + torch.randint(0, 4, (128,), dtype=torch.int32).float().cuda()
    acc_out0 = torch.empty_like(acc_in)
    m_out0 = torch.empty_like(mold)
    acc_out1 = torch.empty_like(acc_in)
    m_out1 = torch.empty_like(mold)
    clk8 = torch.zeros((8,), dtype=torch.int64, device="cuda")

    mod.run_softmax_handoff(acc_in, mold, mnew, acc_out0, m_out0, clk8, 0)
    mod.run_softmax_handoff(acc_in, mold, mnew, acc_out1, m_out1, clk8, 1)
    torch.cuda.synchronize()
    diff_handoff_01 = max(
        (acc_out0 - acc_out1).abs().max().item(),
        (m_out0 - m_out1).abs().max().item(),
        (m_out0 - mnew).abs().max().item(),
    )
    assert diff_handoff_01 == 0.0
    ref_scale = torch.exp2(mold - mnew).unsqueeze(1)
    ref_acc = (acc_in.view(128, 32) * ref_scale).view(-1)
    diff_handoff_ref = (acc_out0 - ref_acc).abs().max().item()
    assert diff_handoff_ref <= 1e-5
    overall_max_diff = max(overall_max_diff, diff_handoff_ref)
    softmax_results["handoff"] = {
        "order0_vs_order1_max_diff": diff_handoff_01,
        "vs_fp32_exp2_ref_max_diff": diff_handoff_ref,
    }
    print("[[N]]softmax_handoff " + json.dumps(softmax_results["handoff"]), flush=True)

    # 2b: Running max (ternary vs fmaxf) & online softmax segment ILP (1-chain vs 4-chain)
    sm_in = (torch.randint(-32, 33, (128 * 16,), dtype=torch.int32).float() * 0.25).cuda()
    sm_out_ref = torch.empty((128 * 2,), dtype=torch.float32, device="cuda")
    sm_out = torch.empty((128 * 2,), dtype=torch.float32, device="cuda")
    clk4 = torch.zeros((4,), dtype=torch.int64, device="cuda")
    iters_sm = 512

    mod.run_softmax_ilp(sm_in, sm_out_ref, clk4, 0, iters_sm)
    torch.cuda.synchronize()
    for var, vname in [
        (0, "ternary_max_serial_1chain"),
        (1, "fmaxf_FMNMX_serial_1chain"),
        (2, "fmaxf_FMNMX_unrolled_4chain_ILP"),
    ]:
        cyc_list = []
        for rep in range(16):
            mod.run_softmax_ilp(sm_in, sm_out, clk4, var, iters_sm)
            torch.cuda.synchronize()
            if rep >= 1:
                cyc_list.append(float(clk4.float().median().item()) / iters_sm)
        d = (sm_out - sm_out_ref).abs().max().item()
        rel_d = ((sm_out - sm_out_ref).abs() / (sm_out_ref.abs() + 1e-6)).max().item()
        assert rel_d <= 1e-4, f"softmax_ilp {vname} diff={d} rel_diff={rel_d}"
        overall_max_diff = max(overall_max_diff, rel_d)
        row = {
            "variant": var,
            "name": vname,
            "iters": iters_sm,
            "launches": 15,
            "median_cycles_per_iter": statistics.median(cyc_list),
            "min_cycles_per_iter": min(cyc_list),
            "max_cycles_per_iter": max(cyc_list),
            "max_abs_diff_vs_v0": d,
            "max_rel_diff_vs_v0": rel_d,
        }
        softmax_results["ilp"].append(row)
        print("[[N]]softmax_ilp " + json.dumps(row), flush=True)

    # 2c: 16 byte flags per thread in shared memory (runtime offset 16x LDS.U8 vs aligned/uint4 1x LDS.128)
    flags_in = torch.randint(0, 255, (128 * 16,), dtype=torch.uint8, device="cuda")
    sum_ref = torch.empty((128,), dtype=torch.int32, device="cuda")
    sum_out = torch.empty((128,), dtype=torch.int32, device="cuda")
    mod.run_softmax_flags(flags_in, sum_ref, clk4, 0, 0, iters_sm)
    torch.cuda.synchronize()
    for fmode, fname in [
        (0, "runtime_offset_16x_LDS_U8"),
        (1, "aligned_const_offset_LDS_128"),
        (2, "explicit_uint4_LDS_128"),
    ]:
        cyc_list = []
        for rep in range(16):
            mod.run_softmax_flags(flags_in, sum_out, clk4, fmode, 0, iters_sm)
            torch.cuda.synchronize()
            if rep >= 1:
                cyc_list.append(float(clk4.float().median().item()) / iters_sm)
        assert torch.equal(sum_out, sum_ref)
        row = {
            "mode": fmode,
            "name": fname,
            "iters": iters_sm,
            "launches": 15,
            "median_cycles_per_iter": statistics.median(cyc_list),
            "min_cycles_per_iter": min(cyc_list),
            "max_cycles_per_iter": max(cyc_list),
            "max_diff": 0.0,
        }
        softmax_results["byte_flags"].append(row)
        print("[[N]]softmax_byte_flags " + json.dumps(row), flush=True)

    # =========================================================================
    # 3) RMEM Array Runtime Index -> Local Frame Spill
    # =========================================================================
    rmem_local_results = []
    in_int = torch.randint(0, 32, (128 * 16,), dtype=torch.int32, device="cuda")
    out_int_ref = torch.empty((128,), dtype=torch.int32, device="cuda")
    out_int = torch.empty((128,), dtype=torch.int32, device="cuda")
    iters_rmem = 256

    mod.run_rmem_local_frame(in_int, out_int_ref, clk4, 0, 10, iters_rmem)
    torch.cuda.synchronize()
    for rmode, rname in [
        (0, "lesion_T_runtime_table_stack_spill"),
        (1, "fix_K_scalar_cursor_no_table"),
        (2, "fix_U_unrolled_constant_index_guard"),
        (3, "fact_P_peek16_single_runtime_read"),
    ]:
        cyc_list = []
        for rep in range(16):
            mod.run_rmem_local_frame(in_int, out_int, clk4, rmode, 10, iters_rmem)
            torch.cuda.synchronize()
            if rep >= 1:
                cyc_list.append(float(clk4.float().median().item()) / iters_rmem)
        if rmode in (0, 1, 2):
            assert torch.equal(out_int, out_int_ref), f"rmem_local_frame mismatch in {rname}"
        row = {
            "mode": rmode,
            "name": rname,
            "iters": iters_rmem,
            "launches": 15,
            "median_cycles_per_iter": statistics.median(cyc_list),
            "min_cycles_per_iter": min(cyc_list),
            "max_cycles_per_iter": max(cyc_list),
            "bitwise_equal_to_lesion": bool(torch.equal(out_int, out_int_ref)) if rmode < 3 else None,
        }
        rmem_local_results.append(row)
        print("[[N]]rmem_local_frame " + json.dumps(row), flush=True)

    # =========================================================================
    # 4) RMEM BF16 Widen Transient
    # =========================================================================
    bf16_widen_results = []
    rows_bf16 = 188 * 4 * 8  # 6016 rows across 188 blocks (4 warps/block -> 8 rows/warp)
    blocks_bf16 = 188
    x_f32 = (torch.randint(-64, 65, (rows_bf16 * 1024,), dtype=torch.int32, device="cuda").float() * 0.125).to(torch.bfloat16)
    w_f32 = (torch.randint(-32, 33, (1024,), dtype=torch.int32, device="cuda").float() * 0.125).to(torch.bfloat16)
    x_packed = x_f32.view(torch.int32)
    w_packed = w_f32.view(torch.int32)
    out_packed_ref = torch.empty_like(x_packed)
    out_packed = torch.empty_like(x_packed)

    mod.run_rmem_bf16_widen(x_packed, w_packed, out_packed_ref, clk4, 0, blocks_bf16, rows_bf16)
    torch.cuda.synchronize()
    for wmode, wname in [
        (0, "naive_cpp_merged_hoisted"),
        (1, "opaque_identical_asm_still_merged"),
        (2, "split_prmt_shl_late_w_unmerged"),
        (3, "capped_launch_bounds_128_12_spills"),
    ]:
        cyc_list = []
        for rep in range(16):
            mod.run_rmem_bf16_widen(x_packed, w_packed, out_packed, clk4, wmode, blocks_bf16, rows_bf16)
            torch.cuda.synchronize()
            if rep >= 1:
                cyc_list.append(float(clk4.float().median().item()) / 8.0)  # cycles per row on block 0
        assert torch.equal(out_packed, out_packed_ref), f"bf16_widen bitwise mismatch in {wname}"
        row = {
            "mode": wmode,
            "name": wname,
            "blocks": blocks_bf16,
            "rows": rows_bf16,
            "launches": 15,
            "median_cycles_per_row": statistics.median(cyc_list),
            "min_cycles_per_row": min(cyc_list),
            "max_cycles_per_row": max(cyc_list),
            "bitwise_identical_to_naive": True,
        }
        bf16_widen_results.append(row)
        print("[[N]]rmem_bf16_widen " + json.dumps(row), flush=True)

    (ROOT / "results.json").write_text(
        json.dumps(
            {
                "overall_max_diff": overall_max_diff,
                "pdl": pdl_results,
                "softmax": softmax_results,
                "rmem_local_frame": rmem_local_results,
                "rmem_bf16_widen": bf16_widen_results,
                "seed": 20261125,
                "timing_sha256": sha(ROOT / "builder/timing.py"),
                "builder_sha256": sha(ROOT / "builder/leaderboard.py"),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PROBE PASS max_diff={overall_max_diff:.6e} # pdl-ilp-rmem cases=20", flush=True)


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
        ok = rc == 0 and ("[[N]]compile=PASS" if which == "compile" else "PROBE PASS max_diff=") in text
        outcomes.append({"stage": which, "exit": rc, "wall_seconds": round(time.monotonic() - t, 3), "pass": ok})
        if not ok:
            print("PROBE FAIL max_diff=nan # stage incomplete", flush=True)
            break
    print("DIGEST " + json.dumps(outcomes), flush=True)
    return 0 if len(outcomes) == 2 and all(x["pass"] for x in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
