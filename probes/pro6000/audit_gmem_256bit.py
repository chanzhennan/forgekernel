#!/usr/bin/env python3
"""013: Audit 256-bit global memory SASS histograms, verdict, and paired timing summaries."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-013"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_013", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text()
parts = re.split(r"Function\s*:\s*(\S+)", text)
report = {}

for name, body in zip(parts[1::2], parts[2::2]):
    parsed = sass.parse_sass(body)
    assert not parsed.errors, (name, parsed.errors)
    ins = parsed.instructions
    allh = dict(sass.opcode_histogram(ins))
    assert all(not x.opcode.startswith(("LDL", "STL")) for x in ins), f"spill in {name}"
    ldg_ops = [f"{x.opcode} {x.operands}" for x in ins if x.opcode.startswith("LDG")]
    stg_ops = [f"{x.opcode} {x.operands}" for x in ins if x.opcode.startswith("STG")]
    report[name] = {
        "all_static_instructions": len(ins),
        "all_histogram": allh,
        "ldg_instructions": ldg_ops,
        "stg_instructions": stg_ops,
        "spills": 0,
    }

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_013", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff == 0.0, v
(LOG / "parser-audit.log").write_text(str(v) + "\n")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/gmem_256bit.cu",
        ROOT / "probes/pro6000/run_gmem_256bit.py",
        ROOT / "probes/pro6000/audit_gmem_256bit.py",
        ROOT / "src/forgekernel/card_template/eval/leaderboard.py",
        ROOT / "src/forgekernel/card_template/eval/timing.py",
        ROOT / "skills/sass/sass_tools.py",
        ROOT / "src/forgekernel/loop/parse.py",
    ]
}
(LOG / "local-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")

r = json.loads((LOG / "results.json").read_text())
print("PARSER_VERDICT", v)
for k, v_rep in sorted(report.items()):
    print("FUNC", k, "STATIC_INS", v_rep["all_static_instructions"], "HIST", v_rep["all_histogram"])
for n in (4194304, 14680064):
    for cand in ("ptx256_nc", "ptx256_na_ef"):
        rows = [x for x in r["measurements"] if x["n"] == n and x["candidate"] == cand]
        ref_dev = [x["performance"]["ref_device_ms"] * 1000.0 for x in rows]
        ker_dev = [x["performance"]["device_median_ms"] * 1000.0 for x in rows]
        ratios = [x["performance"]["vs_ref_device"] for x in rows]
        ref_hb = [x["paired"]["ref"]["host_bound_ratio"] for x in rows]
        ker_hb = [x["paired"]["kernel"]["host_bound_ratio"] for x in rows]
        print(
            f"TIMING n={n} cand={cand} ref_us={statistics.median(ref_dev):.3f}[{min(ref_dev):.3f},{max(ref_dev):.3f}] "
            f"cand_us={statistics.median(ker_dev):.3f}[{min(ker_dev):.3f},{max(ker_dev):.3f}] "
            f"vs_ref={statistics.median(ratios):.4f}[{min(ratios):.4f},{max(ratios):.4f}] "
            f"hb_ref={min(ref_hb):.3f}..{max(ref_hb):.3f} hb_cand={min(ker_hb):.3f}..{max(ker_hb):.3f}"
        )
