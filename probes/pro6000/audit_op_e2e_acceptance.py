#!/usr/bin/env python3
"""020: Audit end-to-end SM120 operators (Fused BF16 RMSNorm & BF16 GEMM) SASS, res-usage, verdict, and timings."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-020"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_020", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text()
parts = re.split(r"Function\s*:\s*(\S+)", text)
report = {}

for name, body in zip(parts[1::2], parts[2::2]):
    parsed = sass.parse_sass(body)
    assert not parsed.errors, (name, parsed.errors)
    ins = parsed.instructions
    allh = dict(sass.opcode_histogram(ins))
    ldl = sum(v for k, v in allh.items() if k.startswith("LDL"))
    stl = sum(v for k, v in allh.items() if k.startswith("STL"))
    hmma = sum(v for k, v in allh.items() if k.startswith("HMMA"))
    ldsm = sum(v for k, v in allh.items() if k.startswith("LDSM"))
    ldgsts = sum(v for k, v in allh.items() if k.startswith("LDGSTS"))
    ldg256 = sum(v for k, v in allh.items() if "LDG" in k and "256" in k)
    stg256 = sum(v for k, v in allh.items() if "STG" in k and "256" in k)
    f2fp = sum(v for k, v in allh.items() if k.startswith("F2FP"))
    shfl = sum(v for k, v in allh.items() if k.startswith("SHFL"))
    report[name] = {
        "all_static_instructions": len(ins),
        "all_histogram": allh,
        "key_counts": {
            "LDL": ldl,
            "STL": stl,
            "HMMA": hmma,
            "LDSM": ldsm,
            "LDGSTS": ldgsts,
            "LDG_256": ldg256,
            "STG_256": stg256,
            "F2FP": f2fp,
            "SHFL": shfl,
        },
    }

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_020", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff == 0.0, v
(LOG / "parser-audit.log").write_text(str(v) + "\n")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/op_e2e_acceptance.cu",
        ROOT / "probes/pro6000/run_op_e2e_acceptance.py",
        ROOT / "probes/pro6000/audit_op_e2e_acceptance.py",
        ROOT / "src/forgekernel/card_template/eval/leaderboard.py",
        ROOT / "src/forgekernel/card_template/eval/timing.py",
        ROOT / "skills/sass/sass_tools.py",
        ROOT / "src/forgekernel/loop/parse.py",
    ]
}
(LOG / "local-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")

print("PARSER_VERDICT", v)
for k, v_rep in sorted(report.items()):
    print("FUNC", k, "STATIC", v_rep["all_static_instructions"], "KEY", v_rep["key_counts"])

r = json.loads((LOG / "results.json").read_text())
print("\n--- RMSNORM TIMINGS ---")
by_key = {}
for row in r["rmsnorm_timings"]:
    by_key.setdefault((row["label"], row["reference"]), []).append(row)
for (label, ref), rows in sorted(by_key.items()):
    devs = [x["performance"]["device_median_ms"] * 1e3 for x in rows]
    refs = [x["performance"]["ref_device_ms"] * 1e3 for x in rows]
    ratios = [x["performance"]["vs_ref_device"] for x in rows]
    gbps = [x["effective_gbps"] for x in rows]
    hbr_k = [x["paired"]["kernel"]["host_bound_ratio"] for x in rows]
    hbr_r = [x["paired"]["ref"]["host_bound_ratio"] for x in rows]
    print(
        f"RMSNORM {label} vs {ref}: dev={statistics.median(devs):.3f}us [{min(devs):.3f},{max(devs):.3f}] "
        f"ref={statistics.median(refs):.3f}us [{min(refs):.3f},{max(refs):.3f}] "
        f"speedup={statistics.median(ratios):.3f}x [{min(ratios):.3f},{max(ratios):.3f}] "
        f"gbps={statistics.median(gbps):.1f} hbr=({max(hbr_k):.3f},{max(hbr_r):.3f})"
    )

print("\n--- GEMM TIMINGS ---")
by_gemm = {}
for row in r["gemm_timings"]:
    by_gemm.setdefault(row["label"], []).append(row)
for label, rows in sorted(by_gemm.items()):
    devs = [x["performance"]["device_median_ms"] * 1e3 for x in rows]
    refs = [x["performance"]["ref_device_ms"] * 1e3 for x in rows]
    ratios = [x["performance"]["vs_ref_device"] for x in rows]
    kt = [x["kernel_tflops"] for x in rows]
    rt = [x["ref_tflops"] for x in rows]
    hbr_k = [x["paired"]["kernel"]["host_bound_ratio"] for x in rows]
    hbr_r = [x["paired"]["ref"]["host_bound_ratio"] for x in rows]
    print(
        f"GEMM {label}: dev={statistics.median(devs):.3f}us [{min(devs):.3f},{max(devs):.3f}] "
        f"ref={statistics.median(refs):.3f}us [{min(refs):.3f},{max(refs):.3f}] "
        f"vs_cublas={statistics.median(ratios):.3f}x [{min(ratios):.3f},{max(ratios):.3f}] "
        f"tflops={statistics.median(kt):.1f} vs {statistics.median(rt):.1f} "
        f"hbr=({max(hbr_k):.3f},{max(hbr_r):.3f})"
    )
