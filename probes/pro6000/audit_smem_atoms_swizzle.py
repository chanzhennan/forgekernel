#!/usr/bin/env python3
"""016: Audit SM120 shared-memory matrix atoms (STSM/LDSM), SW128/SW64 swizzle, and merge-face LDS.128 SASS histograms and verdict."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-016"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_016", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text(encoding="utf-8")
parts = re.split(r"Function\s*:\s*(\S+)", text)
report = {}

for name, body in zip(parts[1::2], parts[2::2]):
    parsed = sass.parse_sass(body)
    assert not parsed.errors, (name, parsed.errors)
    ins = parsed.instructions
    allh = dict(sass.opcode_histogram(ins))
    assert all(not x.opcode.startswith(("LDL", "STL")) for x in ins), f"spill in {name}"
    clocks = [i for i, x in enumerate(ins) if "SR_CLOCKLO" in x.operands]
    key_ops = [
        str(x)
        for x in ins
        if any(
            k in x.opcode
            for k in ("STSM", "LDSM", "STS", "LDS", "HMMA", "LOP3", "SHF", "BAR")
        )
    ]
    entry = {
        "all_static_instructions": len(ins),
        "all_histogram": allh,
        "key_smem_instructions": key_ops,
        "spills": 0,
    }
    if len(clocks) == 2:
        mid = ins[clocks[0] + 1 : clocks[1]]
        entry["between_clocks_instructions"] = len(mid)
        entry["between_clocks_histogram"] = dict(sass.opcode_histogram(mid))
    report[name] = entry

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_016", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(encoding="utf-8"), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff == 0.0, v
(LOG / "parser-audit.log").write_text(str(v) + "\n", encoding="utf-8")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/smem_atoms_swizzle.cu",
        ROOT / "probes/pro6000/run_smem_atoms_swizzle.py",
        ROOT / "probes/pro6000/audit_smem_atoms_swizzle.py",
        ROOT / "src/forgekernel/card_template/eval/leaderboard.py",
        ROOT / "skills/sass/sass_tools.py",
        ROOT / "src/forgekernel/loop/parse.py",
    ]
}
(LOG / "local-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

r = json.loads((LOG / "results.json").read_text(encoding="utf-8"))
print("OVERALL_MAX_DIFF", r["overall_max_diff"])
print("PARSER_VERDICT", v)
for k, v_rep in sorted(report.items()):
    print("FUNC", k, "static=", v_rep["all_static_instructions"], "hist=", v_rep["all_histogram"])
