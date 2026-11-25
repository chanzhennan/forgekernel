#!/usr/bin/env python3
"""Op-01A Cold DRAM Benchmark: >1 GiB KV Pool rotating ring ABBA comparison on PRO 6000 (SM120).

Defeats the 128 MB L2 cache by allocating:
  - KV Pool `buf`: num_pages = 131,072 x 8,448 B = 1,107,296,256 B (~1.031 GiB)
  - Non-overlapping shuffled `page_indices` slices across the 131,072 pages
  - Output ring buffers (`k_out` + `scale_out`) >= 512 MiB (~536.9 MB)

All three kernels (aiak_sglang Triton ref, SM120 CUDA 256-bit NC, SM120 CUDA 256-bit NA/EF)
traverse the exact same rotating ring sequence under mirrored ABBA pairing.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "builder"))

PAGE_SIZE = 64
HEAD_DIM = 128
PAGE_BYTES = PAGE_SIZE * (HEAD_DIM + 4)  # 8448 B
NUM_POOL_PAGES = 131072                  # 131072 * 8448 = 1,107,296,256 B (~1.031 GiB)
PEAK_DRAM_GBPS = 1792.0                  # PRO 6000 GDDR7 theoretical peak (~1.79 TB/s)


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_triton_ref():
    import triton
    import triton.language as tl

    # Verbatim from /ssd3/zhennanc/baidu/hac-aiacc/aiak_sglang/python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py:68-100
    @triton.jit
    def _gather_index_k_scale_prefix_into_kernel(
        buf_u8_ptr,
        buf_fp32_ptr,
        page_indices_ptr,
        k_out_ptr,
        scale_out_ptr,
        PAGE_SIZE_C: tl.constexpr,
        BUF_NUMEL_PER_PAGE: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
        S_OFFSET_NBYTES_IN_PAGE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        token_id = tl.program_id(0)
        page_idx = token_id // PAGE_SIZE_C
        token_offset_in_page = token_id % PAGE_SIZE_C
        page = tl.load(page_indices_ptr + page_idx)

        offs = tl.arange(0, BLOCK_D)
        mask = offs < HEAD_DIM_C
        src_k_offsets = page * BUF_NUMEL_PER_PAGE + token_offset_in_page * HEAD_DIM_C + offs
        dst_k_offsets = token_id * HEAD_DIM_C + offs
        k = tl.load(buf_u8_ptr + src_k_offsets, mask=mask)
        tl.store(k_out_ptr + dst_k_offsets, k, mask=mask)

        src_s_offset = (
            page * BUF_NUMEL_PER_PAGE // 4
            + S_OFFSET_NBYTES_IN_PAGE // 4
            + token_offset_in_page
        )
        scale = tl.load(buf_fp32_ptr + src_s_offset)
        tl.store(scale_out_ptr + token_id, scale)

    def gather_triton_ref(pool, buf, buf_f32, page_indices, seq_len, k_out, scale_out):
        if seq_len == 0:
            return
        _gather_index_k_scale_prefix_into_kernel[(seq_len,)](
            buf,
            buf_f32,
            page_indices,
            k_out,
            scale_out,
            PAGE_SIZE_C=pool.page_size,
            BUF_NUMEL_PER_PAGE=buf.shape[1],
            HEAD_DIM_C=HEAD_DIM,
            S_OFFSET_NBYTES_IN_PAGE=pool.page_size * HEAD_DIM,
            BLOCK_D=128,
        )

    return gather_triton_ref


def measure_rotating_window(step_fn, num_in_slots: int, num_out_slots: int, batch_steps: int = 64, windows: int = 5):
    import torch

    # Warmup across the full input/output ring to fault/JIT and warm clocks
    warmup_steps = max(32, num_in_slots)
    for i in range(warmup_steps):
        step_fn(i % num_in_slots, i % num_out_slots)
    torch.cuda.synchronize()

    # Host enqueue check (no sync inside loop)
    t0 = time.perf_counter()
    for i in range(batch_steps):
        step_fn(i % num_in_slots, i % num_out_slots)
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    host_enqueue_us = ((t1 - t0) * 1e6) / batch_steps

    # Device amortized rotating batch windows (CUDA events)
    dev_samples_us = []
    cursor = 0
    for _ in range(windows):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for _ in range(batch_steps):
            step_fn(cursor % num_in_slots, cursor % num_out_slots)
            cursor += 1
        ev_end.record()
        torch.cuda.synchronize()
        dev_samples_us.append((ev_start.elapsed_time(ev_end) * 1000.0) / batch_steps)

    # Per-call e2e rotating latency (sync each step, while still rotating slots so L2 stays cold)
    e2e_steps = 32
    e2e_samples_us = []
    for _ in range(e2e_steps):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        step_fn(cursor % num_in_slots, cursor % num_out_slots)
        cursor += 1
        ev_end.record()
        torch.cuda.synchronize()
        e2e_samples_us.append(ev_start.elapsed_time(ev_end) * 1000.0)

    dev_med_us = statistics.median(dev_samples_us)
    e2e_med_us = statistics.median(e2e_samples_us)
    return {
        "device_median_us": dev_med_us,
        "device_min_us": min(dev_samples_us),
        "device_max_us": max(dev_samples_us),
        "e2e_median_us": e2e_med_us,
        "host_enqueue_us": host_enqueue_us,
        "host_bound_ratio": host_enqueue_us / dev_med_us if dev_med_us > 0 else 0.0,
    }


def measure_abba_rotating(cand_step, ref_step, num_in_slots: int, num_out_slots: int, batch_steps: int = 64):
    import torch

    # Burn-in ~1.0s on candidate to stabilize SM/GDDR7 clocks before ABBA
    t_end = time.monotonic() + 1.0
    c = 0
    while time.monotonic() < t_end:
        for _ in range(16):
            cand_step(c % num_in_slots, c % num_out_slots)
            c += 1
        torch.cuda.synchronize()

    # Mirrored ABBA: ref -> cand -> cand -> ref
    r1 = measure_rotating_window(ref_step, num_in_slots, num_out_slots, batch_steps=batch_steps)
    c1 = measure_rotating_window(cand_step, num_in_slots, num_out_slots, batch_steps=batch_steps)
    c2 = measure_rotating_window(cand_step, num_in_slots, num_out_slots, batch_steps=batch_steps)
    r2 = measure_rotating_window(ref_step, num_in_slots, num_out_slots, batch_steps=batch_steps)

    ref_dev_us = 0.5 * (r1["device_median_us"] + r2["device_median_us"])
    cand_dev_us = 0.5 * (c1["device_median_us"] + c2["device_median_us"])
    ref_e2e_us = 0.5 * (r1["e2e_median_us"] + r2["e2e_median_us"])
    cand_e2e_us = 0.5 * (c1["e2e_median_us"] + c2["e2e_median_us"])
    ref_hb = 0.5 * (r1["host_bound_ratio"] + r2["host_bound_ratio"])
    cand_hb = 0.5 * (c1["host_bound_ratio"] + c2["host_bound_ratio"])

    return {
        "ref_device_us": ref_dev_us,
        "cand_device_us": cand_dev_us,
        "vs_ref_device": ref_dev_us / cand_dev_us,
        "ref_e2e_us": ref_e2e_us,
        "cand_e2e_us": cand_e2e_us,
        "vs_ref_e2e": ref_e2e_us / cand_e2e_us,
        "ref_host_bound_ratio": ref_hb,
        "cand_host_bound_ratio": cand_hb,
        "abba_raw": {"r1": r1, "c1": c1, "c2": c2, "r2": r2},
    }


def stage(which: str):
    print("[[BEGIN]]" + which, flush=True)
    import torch
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    src = ROOT / "fp8_gather_index_k.cu"
    flags = cuda_kernel_flags(src.read_text())
    print("[[N]]flags=" + str(flags), flush=True)
    if which == "compile":
        fn = load_cuda_entry(src, "gather_index_k_scale_prefix_into")
        binaries = list((Path(os.environ["FK_KERNEL_BUILD_DIR"]) / fn.__module__).glob("*.so"))
        assert len(binaries) == 1
        artifact = {
            "module": fn.__module__,
            "binary": str(binaries[0]),
            "binary_sha256": sha(binaries[0]),
            "source_sha256": sha(src),
            "flags": flags,
        }
        (ROOT / "artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
        print("[[N]]compile=PASS " + json.dumps(artifact), flush=True)
        return

    artifact = json.loads((ROOT / "artifact.json").read_text())
    assert sha(src) == artifact["source_sha256"]
    assert sha(Path(artifact["binary"])) == artifact["binary_sha256"]
    fn_na_ef = load_binary_entry(Path(artifact["binary"]), artifact["module"], "gather_index_k_scale_prefix_into")
    fn_nc = load_binary_entry(Path(artifact["binary"]), artifact["module"], "gather_index_k_scale_prefix_into_nc")
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0)

    gather_triton = make_triton_ref()
    pool = SimpleNamespace(page_size=PAGE_SIZE)
    torch.manual_seed(20261125)

    # Allocate >1 GiB KV Pool: 131,072 pages * 8,448 B = 1,107,296,256 B (~1.031 GiB)
    buf = torch.randint(0, 256, (NUM_POOL_PAGES, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    buf_f32 = buf.view(torch.float32)
    buf_f32[:, (PAGE_SIZE * HEAD_DIM) // 4 :] = (
        torch.randn((NUM_POOL_PAGES, PAGE_SIZE), device="cuda") * 2.0 + 0.5
    ).float()
    torch.cuda.synchronize()

    pool_bytes = buf.numel() * buf.element_size()
    print(f"[[N]]kv_pool pages={NUM_POOL_PAGES} bytes={pool_bytes} gib={pool_bytes / (1024**3):.4f}", flush=True)

    # Global shuffled permutation of all 131,072 pages -> non-overlapping input slices
    global_perm = torch.randperm(NUM_POOL_PAGES, device="cuda").to(torch.int32).contiguous()

    seq_lens = [2048, 8192, 32768, 65536, 131072]
    # Target ~512 MiB output ring buffer per tensor set so writes also rotate well past 128 MB L2
    target_out_ring_bytes = 512 * 1024 * 1024

    results = []
    for seq_len in seq_lens:
        n_pages = seq_len // PAGE_SIZE
        num_in_slots = NUM_POOL_PAGES // n_pages  # 64 slots at 131072, up to 4096 slots at 2048
        per_call_out_bytes = seq_len * (HEAD_DIM + 4)
        num_out_slots = max(32, (target_out_ring_bytes + per_call_out_bytes - 1) // per_call_out_bytes)

        # Slice non-overlapping page_indices [num_in_slots, n_pages]
        in_slices = [
            global_perm[s * n_pages : (s + 1) * n_pages].contiguous()
            for s in range(num_in_slots)
        ]

        # Allocate output ring buffers (>= 512 MiB)
        k_ring = torch.empty((num_out_slots, seq_len, HEAD_DIM), dtype=torch.uint8, device="cuda")
        s_ring = torch.empty((num_out_slots, seq_len), dtype=torch.float32, device="cuda")
        out_ring_bytes = k_ring.numel() + s_ring.numel() * 4

        # Exact bitwise correctness verification on 2 distinct slots before timing
        k_ref_chk = torch.empty((seq_len, HEAD_DIM), dtype=torch.uint8, device="cuda")
        s_ref_chk = torch.empty((seq_len,), dtype=torch.float32, device="cuda")
        for chk_slot in (0, num_in_slots - 1):
            gather_triton(pool, buf, buf_f32, in_slices[chk_slot], seq_len, k_ref_chk, s_ref_chk)
            for fn in (fn_na_ef, fn_nc):
                fn(buf, in_slices[chk_slot], seq_len, k_ring[0], s_ring[0])
                torch.cuda.synchronize()
                assert torch.equal(k_ring[0], k_ref_chk), f"cold k mismatch seq_len={seq_len}"
                assert torch.equal(s_ring[0].view(torch.int32), s_ref_chk.view(torch.int32)), (
                    f"cold scale mismatch seq_len={seq_len}"
                )
        del k_ref_chk, s_ref_chk

        # Logical payload bytes + page_indices bytes moved per call:
        # Payload: read (128B K + 4B scale) + write (128B K + 4B scale) = 264 B/token
        payload_bytes = seq_len * (HEAD_DIM + 4) * 2
        index_bytes = n_pages * 4
        total_dram_bytes = payload_bytes + index_bytes

        # Ensure one batch window sweeps well past 128 MB L2 (at least 64 steps, or >= 512 MiB swept)
        min_steps_for_512mb = max(64, (512 * 1024 * 1024) // max(1, payload_bytes))
        batch_steps = min(256, min_steps_for_512mb)

        def ref_step(in_s, out_s):
            gather_triton(pool, buf, buf_f32, in_slices[in_s], seq_len, k_ring[out_s], s_ring[out_s])

        def na_ef_step(in_s, out_s):
            fn_na_ef(buf, in_slices[in_s], seq_len, k_ring[out_s], s_ring[out_s])

        def nc_step(in_s, out_s):
            fn_nc(buf, in_slices[in_s], seq_len, k_ring[out_s], s_ring[out_s])

        # 1) Pair cuda_256_na_ef vs Triton (3 independent ABBA repeats)
        # 2) Pair cuda_256_nc vs Triton (3 independent ABBA repeats)
        # 3) Direct head-to-head cuda_256_na_ef vs cuda_256_nc (3 independent ABBA repeats)
        for pair_name, cand_fn, base_fn in (
            ("cuda_256_na_ef_vs_triton", na_ef_step, ref_step),
            ("cuda_256_nc_vs_triton", nc_step, ref_step),
            ("cuda_256_na_ef_vs_nc", na_ef_step, nc_step),
        ):
            for rep in range(3):
                m = measure_abba_rotating(cand_fn, base_fn, num_in_slots, num_out_slots, batch_steps=batch_steps)
                base_gbps = (payload_bytes / (m["ref_device_us"] * 1e-6)) / 1e9
                cand_gbps = (payload_bytes / (m["cand_device_us"] * 1e-6)) / 1e9
                cand_total_gbps = (total_dram_bytes / (m["cand_device_us"] * 1e-6)) / 1e9
                pct_peak = (cand_gbps / PEAK_DRAM_GBPS) * 100.0

                # Sanity check: cold DRAM bandwidth must be strictly below physical 1792 GB/s peak!
                assert cand_gbps < PEAK_DRAM_GBPS and base_gbps < PEAK_DRAM_GBPS, (
                    f"Bandwidth {cand_gbps:.1f} GB/s exceeded 1792 GB/s physical GDDR7 peak — L2 not defeated!"
                )

                row = {
                    "seq_len": seq_len,
                    "n_pages": n_pages,
                    "num_in_slots": num_in_slots,
                    "num_out_slots": num_out_slots,
                    "out_ring_mib": round(out_ring_bytes / (1024**2), 2),
                    "batch_steps": batch_steps,
                    "payload_bytes": payload_bytes,
                    "total_dram_bytes": total_dram_bytes,
                    "pair": pair_name,
                    "rep": rep,
                    "base_device_us": round(m["ref_device_us"], 4),
                    "cand_device_us": round(m["cand_device_us"], 4),
                    "vs_base_device": round(m["vs_ref_device"], 4),
                    "base_e2e_us": round(m["ref_e2e_us"], 4),
                    "cand_e2e_us": round(m["cand_e2e_us"], 4),
                    "vs_base_e2e": round(m["vs_ref_e2e"], 4),
                    "base_payload_gbps": round(base_gbps, 2),
                    "cand_payload_gbps": round(cand_gbps, 2),
                    "cand_total_gbps": round(cand_total_gbps, 2),
                    "cand_pct_of_1792gbps": round(pct_peak, 2),
                    "base_host_bound_ratio": round(m["ref_host_bound_ratio"], 4),
                    "cand_host_bound_ratio": round(m["cand_host_bound_ratio"], 4),
                    "abba_raw": m["abba_raw"],
                }
                results.append(row)
                print(
                    f"[[N]]cold_dram seq_len={seq_len} pair={pair_name} rep={rep} "
                    f"base_us={m['ref_device_us']:.3f} cand_us={m['cand_device_us']:.3f} "
                    f"speedup={m['vs_ref_device']:.4f}x "
                    f"base_gbps={base_gbps:.1f} cand_gbps={cand_gbps:.1f} ({pct_peak:.1f}% of 1.79TB/s) "
                    f"hb_base={m['ref_host_bound_ratio']:.3f} hb_cand={m['cand_host_bound_ratio']:.3f}",
                    flush=True,
                )

        del k_ring, s_ring, in_slices
        torch.cuda.empty_cache()

    print("PROBE PASS max_diff=0.0 # fp8-gather-cold-dram sizes=5 pool_gib=1.031", flush=True)
    (ROOT / "cold_results.json").write_text(
        json.dumps(
            {
                "kv_pool_pages": NUM_POOL_PAGES,
                "kv_pool_bytes": pool_bytes,
                "kv_pool_gib": round(pool_bytes / (1024**3), 4),
                "peak_dram_gbps_ref": PEAK_DRAM_GBPS,
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    if len(sys.argv) == 2 and sys.argv[1] in ("compile", "run"):
        try:
            stage(sys.argv[1])
            return 0
        except Exception:
            traceback.print_exc()
            print(f"PROBE FAIL max_diff=nan # {sys.argv[1]}", flush=True)
            return 1

    outcomes = []
    for name, budget in (("compile", 180), ("run", 150)):
        started = time.monotonic()
        logfile = ROOT / f"cold_{name}.log"
        with logfile.open("x") as stream:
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
        body = logfile.read_text()
        print(body, end="", flush=True)
        expected = "[[N]]compile=PASS" if name == "compile" else "PROBE PASS max_diff=0.0 # fp8-gather-cold-dram"
        ok = rc == 0 and expected in body
        outcomes.append({"stage": name, "exit": rc, "wall_seconds": round(time.monotonic() - started, 3), "pass": ok})
        if not ok:
            print(f"PROBE FAIL max_diff=nan # {name} exit={rc}", flush=True)
            break
    print("DIGEST " + json.dumps(outcomes), flush=True)
    return 0 if len(outcomes) == 2 and all(x["pass"] for x in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
