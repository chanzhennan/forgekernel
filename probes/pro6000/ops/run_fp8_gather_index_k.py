#!/usr/bin/env python3
"""Op-01A: SM120 256-bit CUDA FP8 gather_index_k_scale_prefix_into vs aiak_sglang Triton baseline."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "builder"))

PAGE_SIZE = 64
HEAD_DIM = 128
PAGE_BYTES = PAGE_SIZE * (HEAD_DIM + 4)  # 8448 bytes = 64 * 132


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

    def gather_triton_ref(pool, buf, page_indices, seq_len, k_out, scale_out):
        if seq_len == 0:
            return
        _gather_index_k_scale_prefix_into_kernel[(seq_len,)](
            buf,
            buf.view(buf.new_empty(0).float().dtype),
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

    import timing

    artifact = json.loads((ROOT / "artifact.json").read_text())
    assert sha(src) == artifact["source_sha256"]
    assert sha(Path(artifact["binary"])) == artifact["binary_sha256"]
    fn_na_ef = load_binary_entry(Path(artifact["binary"]), artifact["module"], "gather_index_k_scale_prefix_into")
    fn_nc = load_binary_entry(Path(artifact["binary"]), artifact["module"], "gather_index_k_scale_prefix_into_nc")
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (12, 0)

    gather_triton = make_triton_ref()
    pool = SimpleNamespace(page_size=PAGE_SIZE)
    torch.manual_seed(20261125)

    # 1) Correctness: seq_len in {0, 1, 63, 64, 65, 255, 2048, 8192, 65536},
    #    both int32 and int64 shuffled page_indices, both NA/EF and plain NC variants,
    #    plus extra guard rows (k_out.shape[0] > seq_len, scale_out.shape[0] > seq_len).
    num_pool_pages = 1200  # 1200 * 8448 B = 10.14 MB
    buf = torch.randint(0, 256, (num_pool_pages, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    # Fill scale regions with finite non-trivial float32 values so scale comparison is exact
    buf_f32 = buf.view(torch.float32)
    scales_init = (torch.randn((num_pool_pages, PAGE_SIZE), device="cuda") * 2.5 + 0.25).float()
    buf_f32[:, (PAGE_SIZE * HEAD_DIM) // 4 :] = scales_init

    correct_cases = []
    total_tokens_checked = 0
    seq_lens_test = [0, 1, 63, 64, 65, 255, 2048, 8192, 65536]
    for seq_len in seq_lens_test:
        n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        extra = 17  # guard tail rows
        if n_pages > 0:
            perm = torch.randperm(num_pool_pages, device="cuda")[:n_pages]
        else:
            perm = torch.empty((0,), dtype=torch.int64, device="cuda")

        for idx_dtype in (torch.int32, torch.int64):
            page_indices = perm.to(idx_dtype).contiguous()
            k_ref = torch.full((seq_len + extra, HEAD_DIM), 0xA5, dtype=torch.uint8, device="cuda")
            s_ref = torch.full((seq_len + extra,), -777.0, dtype=torch.float32, device="cuda")
            gather_triton(pool, buf, page_indices, seq_len, k_ref, s_ref)
            torch.cuda.synchronize()

            for vname, fn in (("cuda_256_na_ef", fn_na_ef), ("cuda_256_nc", fn_nc)):
                k_got = torch.full((seq_len + extra, HEAD_DIM), 0xA5, dtype=torch.uint8, device="cuda")
                s_got = torch.full((seq_len + extra,), -777.0, dtype=torch.float32, device="cuda")
                fn(buf, page_indices, seq_len, k_got, s_got)
                torch.cuda.synchronize()

                # Bitwise identical check on payload + guard rows
                assert torch.equal(k_got, k_ref), f"k mismatch seq_len={seq_len} dtype={idx_dtype} var={vname}"
                assert torch.equal(s_got.view(torch.int32), s_ref.view(torch.int32)), (
                    f"scale bitwise mismatch seq_len={seq_len} dtype={idx_dtype} var={vname}"
                )
                assert (k_got[seq_len:] == 0xA5).all().item(), "k guard overwritten"
                assert (s_got[seq_len:] == -777.0).all().item(), "scale guard overwritten"
                correct_cases.append({
                    "seq_len": seq_len,
                    "idx_dtype": str(idx_dtype),
                    "variant": vname,
                    "max_diff": 0.0,
                })
                total_tokens_checked += seq_len

    del buf, buf_f32, scales_init
    torch.cuda.empty_cache()

    print(
        f"PROBE PASS max_diff=0.0 # fp8-gather-index-k cases={len(correct_cases)} tokens={total_tokens_checked}",
        flush=True,
    )

    # 2) Paired timing using unmodified ForgeKernel timing.py (measure_paired / paired_performance)
    #    seq_len in {2048, 8192, 32768, 65536, 131072}
    #    Explicit memory check at max seq_len=131072:
    #      num_pages = 2560 -> buf = 2560 * 8448 = 21.63 MB
    #      k_out (ref + cand) = 2 * 131072 * 128 = 33.55 MB
    #      scale_out (ref + cand) = 2 * 131072 * 4 = 1.05 MB
    #      Total explicit buffers ~ 56.3 MB <= 128 MiB budget.
    timing_seq_lens = [2048, 8192, 32768, 65536, 131072]
    num_pool_pages_perf = 2560
    buf_perf = torch.randint(0, 256, (num_pool_pages_perf, PAGE_BYTES), dtype=torch.uint8, device="cuda")
    buf_perf_f32 = buf_perf.view(torch.float32)
    buf_perf_f32[:, (PAGE_SIZE * HEAD_DIM) // 4 :] = (
        torch.randn((num_pool_pages_perf, PAGE_SIZE), device="cuda") * 2.0 + 1.0
    ).float()

    measurements = []
    for seq_len in timing_seq_lens:
        n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        page_indices = torch.randperm(num_pool_pages_perf, device="cuda")[:n_pages].to(torch.int32).contiguous()
        k_ref = torch.empty((seq_len, HEAD_DIM), dtype=torch.uint8, device="cuda")
        s_ref = torch.empty((seq_len,), dtype=torch.float32, device="cuda")
        k_cand = torch.empty((seq_len, HEAD_DIM), dtype=torch.uint8, device="cuda")
        s_cand = torch.empty((seq_len,), dtype=torch.float32, device="cuda")

        # Pre-check exact equality before timing
        gather_triton(pool, buf_perf, page_indices, seq_len, k_ref, s_ref)
        torch.cuda.synchronize()

        bytes_moved = seq_len * (HEAD_DIM + 4) * 2  # read + write payload bytes

        for vname, fn in (("cuda_256_na_ef", fn_na_ef), ("cuda_256_nc", fn_nc)):
            fn(buf_perf, page_indices, seq_len, k_cand, s_cand)
            torch.cuda.synchronize()
            assert torch.equal(k_cand, k_ref) and torch.equal(s_cand.view(torch.int32), s_ref.view(torch.int32))

            # Use shorter burn_in_s=1.0 to keep 5 sizes x 2 variants x 3 reps comfortably within 90s budget
            for rep in range(3):
                paired = timing.measure_paired(
                    lambda: fn(buf_perf, page_indices, seq_len, k_cand, s_cand),
                    lambda: gather_triton(pool, buf_perf, page_indices, seq_len, k_ref, s_ref),
                    burn_in_s=1.0,
                )
                perf = timing.paired_performance(paired, e2e_key="gather_median_ms", ndigits=8)
                ref_dev_s = perf["ref_device_ms"] * 1e-3
                cand_dev_s = perf["device_median_ms"] * 1e-3
                ref_gbps = (bytes_moved / ref_dev_s) / 1e9
                cand_gbps = (bytes_moved / cand_dev_s) / 1e9
                row = {
                    "seq_len": seq_len,
                    "n_pages": n_pages,
                    "bytes_moved": bytes_moved,
                    "candidate": vname,
                    "rep": rep,
                    "performance": perf,
                    "ref_gbps": round(ref_gbps, 2),
                    "cand_gbps": round(cand_gbps, 2),
                    "paired": paired,
                }
                measurements.append(row)
                print(
                    f"[[N]]paired seq_len={seq_len} cand={vname} rep={rep} "
                    f"ref_us={perf['ref_device_ms']*1000:.3f} cand_us={perf['device_median_ms']*1000:.3f} "
                    f"vs_ref={perf['vs_ref_device']:.4f} "
                    f"hb_ref={paired['ref']['host_bound_ratio']:.3f} hb_cand={paired['kernel']['host_bound_ratio']:.3f} "
                    f"ref_gbps={ref_gbps:.1f} cand_gbps={cand_gbps:.1f}",
                    flush=True,
                )

            # Post-check exact equality
            assert torch.equal(k_cand, k_ref) and torch.equal(s_cand.view(torch.int32), s_ref.view(torch.int32))

        del page_indices, k_ref, s_ref, k_cand, s_cand

    (ROOT / "results.json").write_text(
        json.dumps(
            {
                "correct_cases_count": len(correct_cases),
                "total_tokens_checked": total_tokens_checked,
                "correct_cases": correct_cases,
                "measurements": measurements,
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
    for name, budget in (("compile", 180), ("run", 90)):
        started = time.monotonic()
        logfile = ROOT / f"{name}.log"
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
        expected = "[[N]]compile=PASS" if name == "compile" else "PROBE PASS max_diff=0.0 # fp8-gather-index-k"
        ok = rc == 0 and expected in body
        outcomes.append({"stage": name, "exit": rc, "wall_seconds": round(time.monotonic() - started, 3), "pass": ok})
        if not ok:
            print(f"PROBE FAIL max_diff=nan # {name} exit={rc}", flush=True)
            break
    print("DIGEST " + json.dumps(outcomes), flush=True)
    return 0 if len(outcomes) == 2 and all(x["pass"] for x in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
