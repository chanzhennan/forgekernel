#!/usr/bin/env python3
"""012: MUFU.EX2, F2FP, HFMA2 (bf16x2) & f32x2 (lowered to 2x FFMA on SM120) cycle/overlap probe."""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent

MODES = [
    (0, "mufu_issue", True, False, False, False, False),
    (1, "mufu_lat", True, False, False, False, True),
    (2, "f2fp_issue", False, True, False, False, False),
    (3, "f2fp_lat", False, True, False, False, True),
    (4, "bf16x2_issue", False, False, True, False, False),
    (5, "bf16x2_lat", False, False, True, False, True),
    (6, "f32x2_issue", False, False, False, True, False),
    (7, "f32x2_lat", False, False, False, True, True),
    (8, "mix_mufu_f2fp", True, True, False, False, False),
    (9, "mix_mufu_bf16x2", True, False, True, False, False),
    (10, "mix_f2fp_bf16x2", False, True, True, False, False),
    (11, "mix_mufu_f32x2", True, False, False, True, False),
    (12, "mix_f2fp_f32x2", False, True, False, True, False),
    (13, "seg_211_bf16x2", True, True, True, False, False),
    (14, "seg_211_f32x2", True, True, False, True, False),
]


def f32_to_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def f32_to_bf16_rn_bits(val_bits: int) -> int:
    exp = (val_bits >> 23) & 0xFF
    mant = val_bits & 0x7FFFFF
    if exp == 0xFF and mant != 0:
        return 0x7FFF  # canonical NaN on SM120 / Blackwell
    if exp == 0xFF and mant == 0:
        return (val_bits >> 16) & 0xFFFF
    lsb = (val_bits >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    rounded = (val_bits + rounding_bias) >> 16
    return rounded & 0xFFFF


def cvt_pk_ref(hi_f: float, lo_f: float) -> int:
    hi_b = f32_to_bf16_rn_bits(f32_to_bits(hi_f))
    lo_b = f32_to_bf16_rn_bits(f32_to_bits(lo_f))
    return ((hi_b & 0xFFFF) << 16) | (lo_b & 0xFFFF)


def bf16_bits_to_f32(b16: int) -> float:
    return bits_to_f32((b16 & 0xFFFF) << 16)


def hfma2_ref(a_u32: int, b_u32: int, c_u32: int) -> int:
    alo = bf16_bits_to_f32(a_u32 & 0xFFFF)
    ahi = bf16_bits_to_f32((a_u32 >> 16) & 0xFFFF)
    blo = bf16_bits_to_f32(b_u32 & 0xFFFF)
    bhi = bf16_bits_to_f32((b_u32 >> 16) & 0xFFFF)
    clo = bf16_bits_to_f32(c_u32 & 0xFFFF)
    chi = bf16_bits_to_f32((c_u32 >> 16) & 0xFFFF)
    dlo = f32_to_bf16_rn_bits(f32_to_bits(alo * blo + clo))
    dhi = f32_to_bf16_rn_bits(f32_to_bits(ahi * bhi + chi))
    return ((dhi & 0xFFFF) << 16) | (dlo & 0xFFFF)


def compute_expected_16(iters: int, kMu: bool, kCv: bool, kBf: bool, kF2: bool, kLat: bool, is_seg: bool = False):
    nch = 16
    init = [0.0625 * float(i + 1) for i in range(nch)]
    x = list(init)
    p = list(init)
    b = [cvt_pk_ref(v, v) for v in init]
    v = [(v, v + 0.125) for v in init]
    kb = cvt_pk_ref(0.5, 0.5)
    cb = cvt_pk_ref(0.25, 0.25)

    if not is_seg:
        for _ in range(iters):
            for i in range(nch):
                j = 0 if kLat else i
                if kMu:
                    x[j] = math.pow(2.0, -x[j])
                if kCv:
                    p[j] = bits_to_f32(cvt_pk_ref(p[j], 1.0))
                if kBf:
                    b[j] = hfma2_ref(b[j], kb, cb)
                if kF2:
                    lo, hi = v[j]
                    v[j] = (bits_to_f32(f32_to_bits(lo * 0.5 + 0.25)), bits_to_f32(f32_to_bits(hi * 0.5 + 0.25)))
        out = []
        for i in range(nch):
            res = 0.0
            if kMu:
                res = bits_to_f32(f32_to_bits(res + x[i]))
            if kCv:
                res = bits_to_f32(f32_to_bits(res + p[i]))
            if kBf:
                res = bits_to_f32(f32_to_bits(res + bits_to_f32(b[i])))
            if kF2:
                lo, hi = v[i]
                s = bits_to_f32(f32_to_bits(lo + hi))
                res = bits_to_f32(f32_to_bits(res + s))
            out.append(res)
        return out
    else:
        for _ in range(iters):
            for i in range(8):
                x[2 * i] = math.pow(2.0, -x[2 * i])
                x[2 * i + 1] = math.pow(2.0, -x[2 * i + 1])
                p[i] = bits_to_f32(cvt_pk_ref(p[i], 1.0))
                if kBf:
                    b[i] = hfma2_ref(b[i], kb, cb)
                else:
                    lo, hi = v[i]
                    v[i] = (bits_to_f32(f32_to_bits(lo * 0.5 + 0.25)), bits_to_f32(f32_to_bits(hi * 0.5 + 0.25)))
        out = [0.0] * 16
        for i in range(8):
            res1 = bits_to_f32(f32_to_bits(x[2 * i] + p[i]))
            res2 = x[2 * i + 1]
            if kBf:
                res2 = bits_to_f32(f32_to_bits(res2 + bits_to_f32(b[i])))
            else:
                lo, hi = v[i]
                s = bits_to_f32(f32_to_bits(lo + hi))
                res2 = bits_to_f32(f32_to_bits(res2 + s))
            out[2 * i] = res1
            out[2 * i + 1] = res2
        return out


def stage(s: str):
    print("[[BEGIN]]" + s, flush=True)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    sys.path.insert(0, str(ROOT / "builder"))
    from leaderboard import cuda_kernel_flags, load_binary_entry, load_cuda_entry

    src = ROOT / "mufu_f2fp.cu"
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    print("[[N]]flags=" + str(cuda_kernel_flags(src.read_text())), flush=True)
    if s == "compile":
        fn = load_cuda_entry(src, "probe_timing")
        bins = list((Path(os.environ["FK_KERNEL_BUILD_DIR"]) / fn.__module__).glob("*.so"))
        assert len(bins) == 1
        m = {"module": fn.__module__, "binary": str(bins[0]), "source_sha256": sha}
        (ROOT / "artifact.json").write_text(json.dumps(m, indent=2) + "\n")
        print("[[N]]compile=PASS " + str(m), flush=True)
        return

    m = json.loads((ROOT / "artifact.json").read_text())
    assert sha == m["source_sha256"]
    fn_timing = load_binary_entry(Path(m["binary"]), m["module"], "probe_timing")
    fn_pack = load_binary_entry(Path(m["binary"]), m["module"], "probe_pack")

    # 1. N2 bitwise pack checks (normal, tie-to-even, subnormal, signed zero, inf, NaN)
    hi_cases = [
        f32_to_bits(1.0),
        f32_to_bits(-2.5),
        0x00018000,  # subnormal round-to-even -> 0x0002
        0x00008000,  # subnormal tie to even -> 0x0000
        0x3F808000,  # 1.0 + tie to even -> 0x3F80
        0x3F818000,  # round up to even -> 0x3F82
        0x7FC00001,  # quiet NaN -> 0x7FFF
        0xFF800000,  # -inf -> 0xFF80
    ]
    lo_cases = [
        f32_to_bits(0.5),
        f32_to_bits(0.25),
        f32_to_bits(0.0),
        0x80000000,  # -0.0
        0x00018000,
        0x7F800000,  # +inf
        0x7F800001,  # signaling NaN -> 0x7FFF
        f32_to_bits(-0.125),
    ]
    got_pack = fn_pack(hi_cases, lo_cases)
    exp_pack = [
        ((f32_to_bf16_rn_bits(h) & 0xFFFF) << 16) | (f32_to_bf16_rn_bits(l) & 0xFFFF)
        for h, l in zip(hi_cases, lo_cases)
    ]
    pack_mismatch = sum(1 for a, b in zip(got_pack, exp_pack) if a != b)
    assert pack_mismatch == 0, (got_pack, exp_pack)
    print(f"[[N]]pack_bitwise cases={len(hi_cases)} mismatch={pack_mismatch} subnormal_0x00018000={hex(got_pack[2]>>16)} nan={hex(got_pack[6]>>16)}", flush=True)

    # 2. Timing + N1 numeric verification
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

    iters = 1024
    ref_map = {}
    for mode_id, name, kMu, kCv, kBf, kF2, kLat in MODES:
        ref_map[mode_id] = compute_expected_16(iters, kMu, kCv, kBf, kF2, kLat, is_seg=(mode_id >= 13))

    rows = []
    max_diff_by_mode = {m[1]: 0.0 for m in MODES}
    overall_max_diff = 0.0
    samples = 0
    elements = 0

    try:
        for threads in (128, 256):
            for repeat in range(8):
                order = MODES if repeat % 2 == 0 else list(reversed(MODES))
                for mode_id, name, kMu, kCv, kBf, kF2, kLat in order:
                    out, ticks = fn_timing(mode_id, threads, iters)
                    ref16 = ref_map[mode_id]
                    assert len(out) == threads * 16
                    assert all(math.isfinite(v) for v in out)
                    # Check thread 0 and tail thread
                    err = max(abs(out[i] - ref16[i % 16]) for i in range(len(out)))
                    max_diff_by_mode[name] = max(max_diff_by_mode[name], err)
                    overall_max_diff = max(overall_max_diff, err)
                    # MUFU has ~4.4e-8 ulp diff vs math.pow; pure F2FP/HFMA2/FFMA2 are exact 0.0
                    tol = 1e-6 if kMu else 0.0
                    assert err <= tol, (name, threads, err, tol)
                    assert len(ticks) == threads // 32 and all(0 < t < 10**9 for t in ticks)
                    samples += 1
                    elements += len(out)
                    if repeat > 0:
                        rows.append(
                            {
                                "mode_id": mode_id,
                                "name": name,
                                "threads": threads,
                                "iters": iters,
                                "repeat": repeat,
                                "warp_ticks": ticks,
                                "cycles_per_iter": [t / iters for t in ticks],
                            }
                        )
    finally:
        stop.set()
        sampler.join(timeout=4)

    summary = []
    by_key = {}
    for threads in (128, 256):
        for mode_id, name, kMu, kCv, kBf, kF2, kLat in MODES:
            r = [x for x in rows if x["mode_id"] == mode_id and x["threads"] == threads]
            medians = [statistics.median(x["cycles_per_iter"]) for x in r]
            med = statistics.median(medians)
            item = {
                "mode_id": mode_id,
                "name": name,
                "threads": threads,
                "warps_per_smsp": threads // 128,
                "iters": iters,
                "launches": len(r),
                "median_cycles_per_iter": med,
                "per_op_or_hop_cycles": med / 16.0,
                "min_cycles_per_iter": min(medians),
                "max_cycles_per_iter": max(medians),
                "max_numeric_diff": max_diff_by_mode[name],
            }
            summary.append(item)
            by_key[(name, threads)] = med

    overlaps = []
    for threads in (128, 256):
        for a_name, b_name, mix_name in [
            ("mufu_issue", "f2fp_issue", "mix_mufu_f2fp"),
            ("mufu_issue", "bf16x2_issue", "mix_mufu_bf16x2"),
            ("f2fp_issue", "bf16x2_issue", "mix_f2fp_bf16x2"),
            ("mufu_issue", "f32x2_issue", "mix_mufu_f32x2"),
            ("f2fp_issue", "f32x2_issue", "mix_f2fp_f32x2"),
        ]:
            ta = by_key[(a_name, threads)]
            tb = by_key[(b_name, threads)]
            tab = by_key[(mix_name, threads)]
            denom = ta + tb - max(ta, tb)
            ov = (ta + tb - tab) / denom if denom > 0 else 0.0
            overlaps.append(
                {
                    "mix": mix_name,
                    "threads": threads,
                    "warps_per_smsp": threads // 128,
                    "t_a": ta,
                    "t_b": tb,
                    "t_sum": ta + tb,
                    "t_max": max(ta, tb),
                    "t_ab": tab,
                    "overlap": ov,
                }
            )

    segments = []
    for threads in (128, 256):
        t_mu = by_key[("mufu_issue", threads)]
        t_cv = by_key[("f2fp_issue", threads)]
        for fma_name, seg_name in [("bf16x2_issue", "seg_211_bf16x2"), ("f32x2_issue", "seg_211_f32x2")]:
            t_fma = by_key[(fma_name, threads)]
            t_seg = by_key[(seg_name, threads)]
            segments.append(
                {
                    "segment": seg_name,
                    "threads": threads,
                    "warps_per_smsp": threads // 128,
                    "measured": t_seg,
                    "mufu_only": t_mu,
                    "alone_sum": t_mu + 0.5 * t_cv + 0.5 * t_fma,
                    "delta_vs_mufu": t_seg - t_mu,
                }
            )

    print(
        f"PROBE PASS max_diff={overall_max_diff:.6e} # mufu-f2fp samples={samples} elements={elements} pack_cases={len(hi_cases)}",
        flush=True,
    )

    result = {
        "summary": summary,
        "overlaps": overlaps,
        "segments": segments,
        "max_diff_by_mode": max_diff_by_mode,
        "overall_max_diff": overall_max_diff,
        "pack_bitwise_cases": len(hi_cases),
        "pack_bitwise_mismatch": pack_mismatch,
        "samples_including_warmup": samples,
        "output_elements": elements,
        "clocks_during_run": clocks,
        "rows": rows,
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for x in summary:
        print("[[N]]summary " + json.dumps(x), flush=True)
    for x in overlaps:
        print("[[N]]overlap " + json.dumps(x), flush=True)
    for x in segments:
        print("[[N]]segment " + json.dumps(x), flush=True)


def main():
    if len(sys.argv) > 1:
        try:
            stage(sys.argv[1])
            return 0
        except Exception:
            traceback.print_exc()
            print("PROBE FAIL max_diff=nan # " + sys.argv[1], flush=True)
            return 1
    results = []
    for s, budget in [("compile", 180), ("run", 60)]:
        start = time.monotonic()
        p = ROOT / (s + ".log")
        with p.open("x") as out:
            child = subprocess.Popen(
                [sys.executable, "-u", __file__, s],
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = child.wait(timeout=budget)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                rc = 124
        text = p.read_text()
        print(text, end="", flush=True)
        ok = rc == 0 and ("[[N]]compile=PASS" if s == "compile" else "PROBE PASS max_diff=") in text
        results.append({"stage": s, "exit": rc, "wall_seconds": round(time.monotonic() - start, 3), "pass": ok})
        if not ok:
            print("PROBE FAIL max_diff=nan # stage incomplete", flush=True)
            break
    print("DIGEST " + json.dumps(results), flush=True)
    return 0 if len(results) == 2 and all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
