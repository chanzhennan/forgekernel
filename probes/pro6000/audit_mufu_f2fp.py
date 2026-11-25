#!/usr/bin/env python3
"""012: Audit MUFU/F2FP/HFMA2/FFMA2 SASS histograms and verdict using original ForgeKernel tools."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-012"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_012", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text()
parts = re.split(r"Function\s*:\s*(\S+)", text)
report = {}

for name, body in zip(parts[1::2], parts[2::2]):
    parsed = sass.parse_sass(body)
    assert not parsed.errors, (name, parsed.errors)
    ins = parsed.instructions
    allh = dict(sass.opcode_histogram(ins))
    assert all(not x.opcode.startswith(("LDL", "STL")) for x in ins), f"spill in {name}"
    clocks = [i for i, x in enumerate(ins) if "SR_CLOCKLO" in x.operands]
    if "pack_probe_k" in name:
        report[name] = {
            "all_static_instructions": len(ins),
            "all_histogram": allh,
            "spills": 0,
        }
        continue
    assert len(clocks) == 2, (name, clocks)
    mid = ins[clocks[0] + 1 : clocks[1]]
    h = dict(sass.opcode_histogram(mid))
    backedges = [x for x in mid if x.opcode.startswith("BRA") and "0x" in x.operands]
    loop = []
    if backedges:
        back = backedges[-1]
        m_addr = re.search(r"0x([0-9a-fA-F]+)", back.operands)
        assert m_addr, back
        start = int(m_addr.group(1), 16)
        end = int(back.addr, 16)
        loop = [x for x in mid if start <= int(x.addr, 16) <= end]
    lh = dict(sass.opcode_histogram(loop))
    report[name] = {
        "all_static_instructions": len(ins),
        "all_histogram": allh,
        "between_clocks_instructions": len(mid),
        "between_clocks_histogram": h,
        "loop_static_instructions": len(loop),
        "loop_histogram": lh,
        "clock_reads": [str(ins[i]) for i in clocks],
        "spills": 0,
    }

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_012", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff is not None and v.max_diff <= 1e-6, v
(LOG / "parser-audit.log").write_text(str(v) + "\n")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/mufu_f2fp.cu",
        ROOT / "probes/pro6000/run_mufu_f2fp.py",
        ROOT / "probes/pro6000/audit_mufu_f2fp.py",
        ROOT / "src/forgekernel/card_template/eval/leaderboard.py",
        ROOT / "skills/sass/sass_tools.py",
        ROOT / "src/forgekernel/loop/parse.py",
    ]
}
(LOG / "local-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")

r = json.loads((LOG / "results.json").read_text())
print("OVERALL_MAX_DIFF", r["overall_max_diff"])
print("SUMMARY_COUNT", len(r["summary"]), "OVERLAPS", len(r["overlaps"]), "SEGMENTS", len(r["segments"]))
print("PARSER_VERDICT", v)
for k, v_rep in sorted(report.items()):
    if "loop_histogram" in v_rep:
        print("LOOP", k, v_rep["loop_static_instructions"], v_rep["loop_histogram"])
