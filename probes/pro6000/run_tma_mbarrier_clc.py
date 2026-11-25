#!/usr/bin/env python3
"""019: TMA 2D/3D Tiled Load/Store, mbarrier Ring Loop shapes, and CLC dynamic work queue on SM120."""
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
    src = ROOT / "tma_mbarrier_clc.cu"
    print("[[N]]flags=" + str(cuda_kernel_flags(src.read_text())), flush=True)
    if which == "compile":
        fn = load_cuda_entry(src, "test_tma_box_limits")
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

    artifact = json.loads((ROOT / "artifact.json").read_text())
    assert sha(src) == artifact["source_sha256"]
    assert sha(Path(artifact["binary"])) == artifact["binary_sha256"]
    mod = load_mod(Path(artifact["binary"]), artifact["module"])
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0)
    torch.manual_seed(20261125)

    overall_max_diff = 0.0

    # =========================================================================
    # 1) TMA Box Limits, 2D Round-Trip (__grid_constant__ vs gmem, .shared::cta vs .shared::cluster,
    #    SW128 vs SWIZZLE_NONE) & 3D Flat Restage (256, 8, 1)
    # =========================================================================
    tma_results = {"box_limits": {}, "tma_2d": [], "tma_3d_flat": []}
    box_codes = mod.test_tma_box_limits()
    # CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1
    assert box_codes[0] == 0, f"expected valid {256,8} to return 0, got {box_codes}"
    assert box_codes[1] == 1 and box_codes[2] == 1 and box_codes[3] == 1, f"expected invalid box dims to return 1, got {box_codes}"
    tma_results["box_limits"] = {
        "valid_u16_256x8_CUresult": box_codes[0],
        "invalid_u16_512x1_CUresult": box_codes[1],
        "invalid_u8_512x1_CUresult": box_codes[2],
        "invalid_sw128_u16_128x16_CUresult": box_codes[3],
    }
    print("[[N]]tma_box_limits " + json.dumps(tma_results["box_limits"]), flush=True)

    # 1a: TMA 2D Round-Trip across 4x4 tiles (H=64, W=256 uint16)
    H, W = 64, 256
    in_u16 = torch.randint(1, 30000, (H, W), dtype=torch.int16, device="cuda")
    ref_u16 = (in_u16.to(torch.int32) + 1).to(torch.int16)
    out_u16 = torch.zeros_like(in_u16)
    dump_none = torch.zeros((16 * 64,), dtype=torch.int16, device="cuda")
    dump_sw128 = torch.zeros((16 * 64,), dtype=torch.int16, device="cuda")
    clk1 = torch.zeros((1,), dtype=torch.int64, device="cuda")

    for scope_mode, sname in [
        (0, "grid_const_shared_cta"),
        (1, "grid_const_shared_cluster"),
        (2, "gmem_desc_acquire_fence_shared_cta"),
    ]:
        for swz_mode, swz_name in [(0, "SWIZZLE_NONE"), (1, "SWIZZLE_128B")]:
            cyc_list = []
            for rep in range(16):
                out_u16.zero_()
                dump_buf = dump_sw128 if swz_mode == 1 else dump_none
                mod.run_tma_2d(in_u16, out_u16, dump_buf, clk1, scope_mode, swz_mode)
                torch.cuda.synchronize()
                if rep >= 1 and scope_mode < 2:
                    cyc_list.append(float(clk1.item()) / 16.0)  # cycles per tile (16 tiles total)
            diff = (out_u16.to(torch.int32) - ref_u16.to(torch.int32)).abs().max().item()
            assert diff == 0, f"TMA 2D mismatch in {sname}/{swz_name}: {diff}"
            row = {
                "scope_mode": scope_mode,
                "scope_name": sname,
                "swizzle": swz_name,
                "H": H,
                "W": W,
                "tiles": 16,
                "max_diff": float(diff),
                "median_cycles_per_tile": statistics.median(cyc_list) if cyc_list else None,
                "min_cycles_per_tile": min(cyc_list) if cyc_list else None,
                "max_cycles_per_tile": max(cyc_list) if cyc_list else None,
            }
            tma_results["tma_2d"].append(row)
            print("[[N]]tma_2d " + json.dumps(row), flush=True)

    # Confirm that SWIZZLE_128B actually permutes shared memory 16B chunks compared to SWIZZLE_NONE,
    # while the TMA store with SWIZZLE_128B unswizzles back to exact identity in global memory!
    sw128_permuted_in_smem = not bool(torch.equal(dump_none, dump_sw128))
    assert sw128_permuted_in_smem, "Expected SWIZZLE_128B to permute smem layout vs SWIZZLE_NONE"
    tma_results["sw128_permuted_in_smem_verified"] = sw128_permuted_in_smem

    # 1b: TMA 3D Flat Restage (RUN=2048, C0=4, C1=3 -> 24,576 uint16 elements)
    RUN, C0, C1 = 2048, 4, 3
    scratch_u16 = torch.randint(1, 30000, (C1 * C0 * RUN,), dtype=torch.int16, device="cuda")
    out_run = torch.zeros((RUN,), dtype=torch.int16, device="cuda")
    for c1 in range(C1):
        for c0 in range(C0):
            out_run.zero_()
            mod.run_tma_3d_flat(scratch_u16, out_run, c0, c1)
            torch.cuda.synchronize()
            seg_start = (c1 * C0 + c0) * RUN
            expected_seg = scratch_u16[seg_start : seg_start + RUN]
            d3 = (out_run.to(torch.int32) - expected_seg.to(torch.int32)).abs().max().item()
            assert d3 == 0, f"TMA 3D flat mismatch at c0={c0}, c1={c1}: {d3}"
            tma_results["tma_3d_flat"].append({"c0": c0, "c1": c1, "elements": RUN, "max_diff": float(d3)})
    print(f"[[N]]tma_3d_flat segments={len(tma_results['tma_3d_flat'])} max_diff=0.0", flush=True)

    # =========================================================================
    # 2) mbarrier Ring Loop: S=3 (non-pow2) vs S=4 (pow2) x 4 loop shapes
    # =========================================================================
    ring_results = []
    K_test = 24
    src_ring = torch.randint(-1000, 1001, (K_test * 256,), dtype=torch.int32, device="cuda")
    # CPU reference per consumer lane (lane 0..31 reads 8 ints per beat k: lane*2 and lane*2+1 int4s)
    src_view = src_ring.view(K_test, 32, 8).to(torch.int64)
    ref_ring = src_view.sum(dim=(0, 2))  # shape (32,)
    out_ring = torch.zeros((32,), dtype=torch.int64, device="cuda")
    clk2 = torch.zeros((2,), dtype=torch.int64, device="cuda")

    shape_names = {
        0: "rolled_modulo_k_mod_S",
        1: "rolled_running_counter",
        2: "round_unrolled_by_S_const_addr",
        3: "fully_unrolled_const_K24",
    }
    for S in (3, 4):
        for sh in range(4):
            prod_cycs = []
            cons_cycs = []
            for rep in range(16):
                out_ring.zero_()
                clk2.zero_()
                mod.run_mbarrier_ring(src_ring, out_ring, clk2, S, sh, K_test)
                torch.cuda.synchronize()
                if rep >= 1:
                    prod_cycs.append(float(clk2[0].item()) / K_test)
                    cons_cycs.append(float(clk2[1].item()) / K_test)
            assert torch.equal(out_ring, ref_ring), f"mbarrier ring mismatch at S={S}, shape={sh}"
            # Also verify non-divisible trip count K=23 for shapes 0, 1, 2
            if sh < 3:
                out_23 = torch.zeros((32,), dtype=torch.int64, device="cuda")
                mod.run_mbarrier_ring(src_ring, out_23, clk2, S, sh, 23)
                torch.cuda.synchronize()
                assert torch.equal(out_23, src_view[:23].sum(dim=(0, 2)))
            r_row = {
                "S": S,
                "shape": sh,
                "name": shape_names[sh],
                "K": K_test,
                "non_divisible_K23_verified": (sh < 3),
                "max_diff": 0.0,
                "producer_cycles_per_beat_median": statistics.median(prod_cycs),
                "producer_cycles_per_beat_min": min(prod_cycs),
                "producer_cycles_per_beat_max": max(prod_cycs),
                "consumer_cycles_per_beat_median": statistics.median(cons_cycs),
                "consumer_cycles_per_beat_min": min(cons_cycs),
                "consumer_cycles_per_beat_max": max(cons_cycs),
            }
            ring_results.append(r_row)
            print("[[N]]mbarrier_ring " + json.dumps(r_row), flush=True)

    # =========================================================================
    # 3) Cluster Launch Control (CLC) Work Queue on SM120
    # =========================================================================
    clc_results = []
    # Use 64 KiB dynamic smem per CTA (with 99 KiB/SM max on SM120, this forces 1 CTA/SM = 188 resident CTAs)
    # and declare total_items = 2048 work items, plus a small spin (4000 cycles) so resident CTAs actively cancel >1800 items.
    total_items = 2048
    in_clc = torch.randint(-1000, 1001, (total_items * 128,), dtype=torch.int32, device="cuda")
    ref_clc = in_clc * 3 + 7
    out_clc = torch.zeros_like(in_clc)
    claim_count = torch.zeros((total_items,), dtype=torch.int32, device="cuda")
    claimed_by_cta = torch.zeros((total_items,), dtype=torch.int32, device="cuda")
    first_wave_flag = torch.zeros((total_items,), dtype=torch.int32, device="cuda")
    clk_clc = torch.zeros((total_items,), dtype=torch.int64, device="cuda")

    for cfg_idx, (dyn_smem, spin_cyc) in enumerate([(65536, 4000), (65536, 0)]):
        launched_ctas_list = []
        canceled_items_list = []
        max_claimed_list = []
        for rep in range(4):
            out_clc.zero_()
            claim_count.zero_()
            claimed_by_cta.zero_()
            first_wave_flag.zero_()
            clk_clc.zero_()
            mod.run_clc_queue(
                in_clc, out_clc, claim_count, claimed_by_cta, first_wave_flag, clk_clc,
                total_items, dyn_smem, spin_cyc,
            )
            torch.cuda.synchronize()
            assert torch.equal(out_clc, ref_clc), "CLC output mismatch"
            assert (claim_count == 1).all().item(), "CLC coverage error: some item not claimed exactly once"
            launched = int(first_wave_flag.sum().item())
            total_claimed = int(claimed_by_cta.sum().item())
            assert total_claimed == total_items
            canceled = total_items - launched
            launched_ctas_list.append(launched)
            canceled_items_list.append(canceled)
            max_claimed_list.append(int(claimed_by_cta.max().item()))
        # Ensure cancellation path was genuinely exercised (launched < total_items)
        assert max(canceled_items_list) > 0, f"CLC cancellation path was not exercised: {launched_ctas_list}"
        c_row = {
            "config_index": cfg_idx,
            "declared_grid_items": total_items,
            "dynamic_smem_bytes": dyn_smem,
            "spin_cycles_per_item": spin_cyc,
            "launched_ctas_samples": launched_ctas_list,
            "canceled_items_samples": canceled_items_list,
            "max_items_claimed_by_single_cta_samples": max_claimed_list,
            "every_item_claimed_exactly_once": True,
            "max_diff": 0.0,
        }
        clc_results.append(c_row)
        print("[[N]]clc_queue " + json.dumps(c_row), flush=True)

    (ROOT / "results.json").write_text(
        json.dumps(
            {
                "overall_max_diff": overall_max_diff,
                "tma": tma_results,
                "mbarrier_ring": ring_results,
                "clc_work_queue": clc_results,
                "seed": 20261125,
                "builder_sha256": sha(ROOT / "builder/leaderboard.py"),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"PROBE PASS max_diff={overall_max_diff:.1f} # tma-mbarrier-clc cases=28", flush=True)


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
