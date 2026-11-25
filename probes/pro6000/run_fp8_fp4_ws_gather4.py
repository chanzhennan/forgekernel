#!/usr/bin/env python3
"""021: SM120/SM120a compile-time matrix + runtime probe for FP8/FP4 block-scaled mma.sync,
setmaxnreg warp specialization, and TMA gather4 indexed rows.
"""
import argparse
import hashlib
import json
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
    "mma_fp8_e4m3_e4m3": r"""
#include <cstdint>
__global__ void k(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float* out) {
  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  out[threadIdx.x] = c0 + c1 + c2 + c3;
}
""",
    "mma_fp8_e5m2_e4m3": r"""
#include <cstdint>
__global__ void k(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float* out) {
  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  out[threadIdx.x] = c0 + c1 + c2 + c3;
}
""",
    "mma_mxfp8_bs_e4m3": r"""
#include <cstdint>
__global__ void k(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                  uint32_t sfa, uint32_t sfb, float* out) {
  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  out[threadIdx.x] = c0 + c1 + c2 + c3;
}
""",
    "mma_nvfp4_bs_e2m1": r"""
#include <cstdint>
__global__ void k(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                  uint32_t sfa, uint32_t sfb, float* out) {
  float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  out[threadIdx.x] = c0 + c1 + c2 + c3;
}
""",
    "tcgen05_alloc_check": r"""
#include <cstdint>
__global__ void k(uint32_t* out) {
  __shared__ uint32_t addr;
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(&addr));
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;" :: "r"(a) : "memory");
  out[0] = addr;
}
""",
    "setmaxnreg_inc_dec": r"""
#include <cstdint>
__global__ void __launch_bounds__(256, 1) k(uint32_t* out) {
  if ((threadIdx.x >> 7) == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    out[threadIdx.x] = 1u;
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 168;");
    out[threadIdx.x] = 2u;
  }
}
""",
    "tma_gather4_cta": r"""
#include <cstdint>
__global__ void k(uint64_t tmap, int r0, int r1, int r2, int r3, uint32_t* out) {
  __shared__ __align__(1024) uint16_t dst[4 * 64];
  __shared__ __align__(8) uint64_t bar;
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  uint32_t b = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 512;" :: "r"(b) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
        :: "r"(d), "l"(tmap), "r"(0), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(b) : "memory");
  }
  __syncthreads();
  out[0] = dst[0];
}
""",
}

# Exact small-integer encodings for FP8 E4M3FN, FP8 E5M2, and FP4 E2M1.
# E4M3FN (bias=7): 0->0x00, 1->0x38, 2->0x40, 3->0x44, 4->0x48, -1->0xB8, -2->0xC0, -3->0xC4
E4M3_INT = {0: 0x00, 1: 0x38, 2: 0x40, 3: 0x44, 4: 0x48, -1: 0xB8, -2: 0xC0, -3: 0xC4, -4: 0xC8}
# E5M2 (bias=15): 0->0x00, 1->0x3C, 2->0x40, 3->0x42, 4->0x44, -1->0xBC, -2->0xC0, -3->0xC2
E5M2_INT = {0: 0x00, 1: 0x3C, 2: 0x40, 3: 0x42, 4: 0x44, -1: 0xBC, -2: 0xC0, -3: 0xC2, -4: 0xC4}
# E2M1 (bias=1): 0->0x0, 1->0x2, 2->0x4, 3->0x5, 4->0x6, -1->0xA, -2->0xC, -3->0xD, -4->0xE
E2M1_INT = {0: 0x0, 1: 0x2, 2: 0x4, 3: 0x5, 4: 0x6, -1: 0xA, -2: 0xC, -3: 0xD, -4: 0xE}
# Scale factors = 1.0: UE8M0(1.0) = 0x7F (127), UE4M3(1.0) = 0x38 (56)
SFA_UE8M0_ONE = 0x7F7F7F7F
SFA_UE4M3_ONE = 0x38383838


def run_compile_matrix():
    matrix = []
    targets = (
        ("sm_120", ["-arch=sm_120"]),
        ("arch_sm_120a", ["-arch=sm_120a"]),
        ("gencode_compute_120a_sm_120a", ["-gencode=arch=compute_120a,code=sm_120a"]),
    )
    with tempfile.TemporaryDirectory(prefix="fk_isa_021_") as tmp:
        tmp_dir = Path(tmp)
        for name, src in COMPILE_SNIPPETS.items():
            cu_path = tmp_dir / f"{name}.cu"
            cu_path.write_text(src.strip() + "\n", encoding="utf-8")
            for tname, tflags in targets:
                obj_path = tmp_dir / f"{name}_{tname}.o"
                cmd = ["nvcc", "-O3", *tflags, "-c", str(cu_path), "-o", str(obj_path)]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
                sass_lines = []
                if proc.returncode == 0 and obj_path.is_file():
                    dump = subprocess.run(
                        ["cuobjdump", "--dump-sass", str(obj_path)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
                    )
                    for line in dump.stdout.splitlines():
                        if any(
                            tok in line
                            for tok in ("HMMA", "QMMA", "QGMMA", "OMMA", "GMMA", "MMA", "USETMAXREG", "SETMAXREG", "UTMALDG", "CALL")
                        ):
                            sass_lines.append(line.strip())
                rec = {
                    "snippet": name,
                    "arch": tname,
                    "nvcc_flags": tflags,
                    "exit_code": proc.returncode,
                    "passed": proc.returncode == 0,
                    "compiler_output": proc.stdout.strip()[:1200],
                    "key_sass": sass_lines[:16],
                }
                matrix.append(rec)
                print(
                    f"[[N]]compile_matrix snippet={name} arch={tname} exit={proc.returncode} key_sass_count={len(sass_lines)}",
                    flush=True,
                )
    (ROOT / "compile_matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    return matrix


def pack_e2m1_matrix(mat_int):
    rows = len(mat_int)
    cols = len(mat_int[0])
    assert cols == 64
    out = []
    for r in range(rows):
        for c in range(0, 64, 2):
            lo = E2M1_INT[mat_int[r][c]] & 0xF
            hi = E2M1_INT[mat_int[r][c + 1]] & 0xF
            out.append((hi << 4) | lo)
    return out


def cpu_gemm(A, B_cm, C):
    M = len(A)
    K = len(A[0])
    N = len(B_cm)
    D = [[0.0] * N for _ in range(M)]
    for i in range(M):
        for j in range(N):
            acc = float(C[i][j])
            for k in range(K):
                acc += float(A[i][k]) * float(B_cm[j][k])
            D[i][j] = acc
    return D


def build_fp8_cases(k_dim=32):
    cases = []
    # 1) Identity-like + zero C
    A1 = [[1 if (k == i) else 0 for k in range(k_dim)] for i in range(16)]
    B1 = [[1 if (k == j) else 0 for k in range(k_dim)] for j in range(8)]
    C1 = [[0.0 for _ in range(8)] for _ in range(16)]
    cases.append(("identity_zero_c", A1, B1, C1))

    # 2) Non-zero C with distinct row/col ramp
    C2 = [[float(i * 10 - j * 3 + 5) for j in range(8)] for i in range(16)]
    cases.append(("identity_nonzero_c", A1, B1, C2))

    # 3) Basis vector probing upper K half (k = 16..31)
    A3 = [[2 if (k == 16 + i) else 0 for k in range(k_dim)] for i in range(16)]
    B3 = [[-1 if (k == 16 + j) else (1 if k == 24 + j else 0) for k in range(k_dim)] for j in range(8)]
    C3 = [[float(i - j) for j in range(8)] for i in range(16)]
    cases.append(("upper_k_basis", A3, B3, C3))

    # 4) Signed dense small-integer pattern (exact in FP32)
    vals = (-3, -2, -1, 0, 1, 2, 3)
    A4 = [[vals[(i * 7 + k * 5 + 1) % len(vals)] for k in range(k_dim)] for i in range(16)]
    B4 = [[vals[(j * 11 + k * 3 + 2) % len(vals)] for k in range(k_dim)] for j in range(8)]
    C4 = [[float((i - 8) * (j - 4)) for j in range(8)] for i in range(16)]
    cases.append(("signed_dense", A4, B4, C4))
    return cases


def stage(name):
    print(f"[[BEGIN]]{name}", flush=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be 0")
    sys.path.insert(0, str(ROOT / "builder"))
    from leaderboard import load_cuda_entry, load_binary_entry, cuda_kernel_flags

    source = ROOT / "fp8_fp4_ws_gather4.cu"
    if name == "compile":
        matrix = run_compile_matrix()
        bs_mxfp8_ok = any(
            r["snippet"] == "mma_mxfp8_bs_e4m3" and r["arch"] == "gencode_compute_120a_sm_120a" and r["passed"]
            for r in matrix
        )
        bs_nvfp4_ok = any(
            r["snippet"] == "mma_nvfp4_bs_e2m1" and r["arch"] == "gencode_compute_120a_sm_120a" and r["passed"]
            for r in matrix
        )
        enable_bs = bs_mxfp8_ok and bs_nvfp4_ok
        # Build staged source with macro enabled only if compile matrix verified both block-scaled ops on compute_120a/sm_120a.
        staged_cu = ROOT / "fp8_fp4_ws_gather4_staged.cu"
        raw_src = source.read_text(encoding="utf-8")
        if enable_bs:
            staged_src = raw_src.replace(
                "// fk-cuda-cflags: -gencode=arch=compute_120a,code=sm_120a -lineinfo",
                "// fk-cuda-cflags: -gencode=arch=compute_120a,code=sm_120a -lineinfo -DENABLE_SM120A_BLOCKSCALED=1",
                1,
            )
        else:
            staged_src = raw_src
        staged_cu.write_text(staged_src, encoding="utf-8")
        flags = cuda_kernel_flags(staged_src)
        print(f"[[N]]flags={flags} enable_bs={enable_bs}", flush=True)
        fn = load_cuda_entry(staged_cu, "has_sm120a_blockscaled")
        binaries = list((Path(os.environ["FK_KERNEL_BUILD_DIR"]) / fn.__module__).glob("*.so"))
        assert len(binaries) == 1, binaries
        so_path = binaries[0]
        manifest = {
            "module": fn.__module__,
            "binary": str(so_path),
            "binary_sha256": hashlib.sha256(so_path.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "staged_source_sha256": hashlib.sha256(staged_cu.read_bytes()).hexdigest(),
            "flags": flags,
            "enable_bs": enable_bs,
        }
        (ROOT / "artifact.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[[N]]compile=PASS {json.dumps(manifest)}", flush=True)
        return

    import torch

    manifest = json.loads((ROOT / "artifact.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["source_sha256"]
    so_path = Path(manifest["binary"])
    mod_name = manifest["module"]

    has_bs = load_binary_entry(so_path, mod_name, "has_sm120a_blockscaled")
    run_fp8_tile = load_binary_entry(so_path, mod_name, "run_fp8_tile_verify")
    run_nvfp4_tile = load_binary_entry(so_path, mod_name, "run_nvfp4_tile_verify")
    run_mma_dist = load_binary_entry(so_path, mod_name, "run_mma_dist")
    run_ws_ring = load_binary_entry(so_path, mod_name, "run_ws_ring")
    run_tma_gather4 = load_binary_entry(so_path, mod_name, "run_tma_gather4")

    bs_enabled = bool(has_bs())
    assert bs_enabled == bool(manifest["enable_bs"])
    overall_max_diff = 0.0
    total_cases = 0

    # --- Part A1: FP8 (e4m3x e4m3, e5m2 x e4m3) & optional MXFP8 tile verify ---
    fp8_modes = [(0, "fp8_e4m3_e4m3", E4M3_INT, E4M3_INT), (1, "fp8_e5m2_e4m3", E5M2_INT, E4M3_INT)]
    if bs_enabled:
        fp8_modes.append((2, "mxfp8_bs_e4m3", E4M3_INT, E4M3_INT))

    fp8_cases = build_fp8_cases(32)
    tile_summary = []
    for mode, mname, enc_a, enc_b in fp8_modes:
        mode_max = 0.0
        for cname, A, B_cm, C in fp8_cases:
            a_bytes = [enc_a[v] for row in A for v in row]
            b_bytes = [enc_b[v] for row in B_cm for v in row]
            c_flat = [v for row in C for v in row]
            A_t = torch.tensor(a_bytes, dtype=torch.uint8, device="cuda").view(16, 32)
            B_t = torch.tensor(b_bytes, dtype=torch.uint8, device="cuda").view(8, 32)
            C_t = torch.tensor(c_flat, dtype=torch.float32, device="cuda").view(16, 8)
            D_t = run_fp8_tile(A_t, B_t, C_t, SFA_UE8M0_ONE, SFA_UE8M0_ONE, mode).cpu()
            ref = torch.tensor(cpu_gemm(A, B_cm, C), dtype=torch.float32)
            diff = float((D_t - ref).abs().max().item())
            assert torch.isfinite(D_t).all() and diff == 0.0, (mname, cname, diff)
            mode_max = max(mode_max, diff)
            overall_max_diff = max(overall_max_diff, diff)
            total_cases += 1
        tile_summary.append({"mode": mname, "cases": len(fp8_cases), "max_diff": mode_max})
        print(f"[[N]]tile_verify mode={mname} cases={len(fp8_cases)} max_diff={mode_max}", flush=True)

    # --- Part A2: Optional NVFP4 m16n8k64 block-scaled tile verify ---
    if bs_enabled:
        nvfp4_cases = build_fp8_cases(64)
        nv_max = 0.0
        for cname, A, B_cm, C in nvfp4_cases:
            A_t = torch.tensor(pack_e2m1_matrix(A), dtype=torch.uint8, device="cuda").view(16, 32)
            B_t = torch.tensor(pack_e2m1_matrix(B_cm), dtype=torch.uint8, device="cuda").view(8, 32)
            C_t = torch.tensor([v for row in C for v in row], dtype=torch.float32, device="cuda").view(16, 8)
            D_t = run_nvfp4_tile(A_t, B_t, C_t, SFA_UE4M3_ONE, SFA_UE4M3_ONE).cpu()
            ref = torch.tensor(cpu_gemm(A, B_cm, C), dtype=torch.float32)
            diff = float((D_t - ref).abs().max().item())
            assert torch.isfinite(D_t).all() and diff == 0.0, ("nvfp4_bs_e2m1", cname, diff)
            nv_max = max(nv_max, diff)
            overall_max_diff = max(overall_max_diff, diff)
            total_cases += 1
        tile_summary.append({"mode": "nvfp4_bs_e2m1", "cases": len(nvfp4_cases), "max_diff": nv_max})
        print(f"[[N]]tile_verify mode=nvfp4_bs_e2m1 cases={len(nvfp4_cases)} max_diff={nv_max}", flush=True)

    # --- Part A3: Same-accumulator distance D = 1, 2, 4 clock64 cycles ---
    dist_kinds = [(0, "fp8_e4m3_e4m3"), (1, "fp8_e5m2_e4m3")]
    if bs_enabled:
        dist_kinds.extend([(2, "mxfp8_bs_e4m3"), (3, "nvfp4_bs_e2m1")])
    dist_summary = []
    nrep = 512
    launches = 7
    in_u32 = torch.tensor(
        [0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, 0x38383838, SFA_UE8M0_ONE, SFA_UE8M0_ONE],
        dtype=torch.uint32,
        device="cuda",
    )
    in_u32_nvfp4 = torch.tensor(
        [0x22222222, 0x22222222, 0x22222222, 0x22222222, 0x22222222, 0x22222222, SFA_UE4M3_ONE, SFA_UE4M3_ONE],
        dtype=torch.uint32,
        device="cuda",
    )
    for kind, kname in dist_kinds:
        inp = in_u32_nvfp4 if kind == 3 else in_u32
        for threads in (128, 256):
            for dist in (1, 2, 4):
                for _ in range(2):
                    r = run_mma_dist(inp, kind, dist, threads, nrep)
                    assert torch.isfinite(r["out"]).all()
                meds = []
                for _ in range(launches):
                    r = run_mma_dist(inp, kind, dist, threads, nrep)
                    assert torch.isfinite(r["out"]).all()
                    cycs = [float(c) / (nrep * dist) for c in r["cycles"].tolist()]
                    meds.append(statistics.median(cycs))
                rec = {
                    "kind": kname,
                    "threads": threads,
                    "dist": dist,
                    "nrep": nrep,
                    "launches": launches,
                    "median_cycles_per_mma": statistics.median(meds),
                    "min_cycles_per_mma": min(meds),
                    "max_cycles_per_mma": max(meds),
                }
                dist_summary.append(rec)
                print(f"[[N]]mma_dist {json.dumps(rec)}", flush=True)

    # --- Part B: Warp Specialization (setmaxnreg dec 40 / inc 168 + mbarrier 2-slot ring) ---
    ws_summary = []
    for n_tiles in (1, 2, 7, 32):
        x = torch.arange(n_tiles * 128, dtype=torch.float32, device="cuda") - 512.0
        ref = x * 2.0 + 3.0
        for use_smr in (False, True):
            y = run_ws_ring(x, n_tiles, use_smr)
            diff = float((y - ref).abs().max().item())
            assert torch.isfinite(y).all() and diff == 0.0, (n_tiles, use_smr, diff)
            overall_max_diff = max(overall_max_diff, diff)
            total_cases += 1
            ws_summary.append({"n_tiles": n_tiles, "use_setmaxnreg": use_smr, "max_diff": diff})
    print(f"[[N]]ws_ring cases={len(ws_summary)} max_diff={overall_max_diff}", flush=True)

    # --- Part C: TMA gather4 indexed rows (box {64, 1}, SW128, .shared::cta) ---
    nrows = 64
    table = torch.tensor(
        [[(r * 97 + c * 13 + 7) & 0xFFFF for c in range(64)] for r in range(nrows)],
        dtype=torch.uint16,
        device="cuda",
    )
    gather_cases = [
        ("in_range_4rows", [5, 0, 63, 19]),
        ("in_range_16rows_dup", [0, 15, 15, 31, 62, 1, 44, 7, 3, 2, 1, 0, 55, 40, 22, 9]),
        ("oob_mix_8rows", [-1, 12, 64, 100000, -5, -2, 65, 999]),
    ]
    gather_summary = []
    for cname, idxs in gather_cases:
        idx_t = torch.tensor(idxs, dtype=torch.int32, device="cuda")
        res = run_tma_gather4(table, idx_t)
        got = res["out"]
        ref_rows = []
        table_cpu = table.cpu()
        for r in idxs:
            if 0 <= r < nrows:
                ref_rows.append(table_cpu[r])
            else:
                ref_rows.append(torch.zeros(64, dtype=torch.uint16))
        ref = torch.stack(ref_rows, dim=0)
        mismatches = int((got != ref).sum().item())
        assert mismatches == 0, (cname, mismatches)
        total_cases += 1
        rec = {
            "case": cname,
            "rows": len(idxs),
            "mismatches": mismatches,
            "cycles": int(res["cycles"].item()),
        }
        gather_summary.append(rec)
        print(f"[[N]]tma_gather4 {json.dumps(rec)}", flush=True)

    results = {
        "overall_max_diff": overall_max_diff,
        "total_cases": total_cases,
        "sm120a_blockscaled_enabled": bs_enabled,
        "compile_matrix": json.loads((ROOT / "compile_matrix.json").read_text(encoding="utf-8")),
        "tile_verify": tile_summary,
        "mma_dist": dist_summary,
        "ws_ring": ws_summary,
        "tma_gather4": gather_summary,
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"PROBE PASS max_diff={overall_max_diff} # fp8-fp4-ws-gather4 cases={total_cases}", flush=True)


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
        expected = "[[N]]compile=PASS" if name == "compile" else "PROBE PASS max_diff=0.0 # fp8-fp4-ws-gather4"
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
