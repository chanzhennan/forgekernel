#!/usr/bin/env python3
"""021: Audit SM120/SM120a FP8/FP4 block-scaled mma.sync, setmaxnreg warp specialization,
and TMA gather4 SASS histograms, cuobjdump -res-usage, and original verdict parser.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-021"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_021", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text(encoding="utf-8")
res_text = (LOG / "res-usage.log").read_text(encoding="utf-8")

res_map = {}
cur_func = None
for line in res_text.splitlines():
    m_fn = re.search(r"Function\s+(?:'([^']+)'|(\S+?)):", line)
    if m_fn:
        cur_func = m_fn.group(1) or m_fn.group(2)
    elif cur_func and "REG:" in line:
        m_reg = re.search(r"REG:(\d+)\s+STACK:(\d+)", line)
        if m_reg:
            res_map[cur_func] = {"REG": int(m_reg.group(1)), "STACK": int(m_reg.group(2))}

parts = re.split(r"Function\s*:\s*(\S+)", text)
report = {}

for name, body in zip(parts[1::2], parts[2::2]):
    parsed = sass.parse_sass(body)
    assert not parsed.errors, (name, parsed.errors)
    ins = parsed.instructions
    allh = dict(sass.opcode_histogram(ins))
    ldl = sum(v for k, v in allh.items() if k.startswith("LDL"))
    stl = sum(v for k, v in allh.items() if k.startswith("STL"))
    ru = res_map.get(name, {"REG": None, "STACK": None})
    if "ws_mbarrier_bulk_ring_k" in name:
        # Both ws_mbarrier_bulk_ring_k<false/true> index uint32_t parity[2] by runtime slot=tile&1,
        # which puts that 8-byte parity array in local STACK:8 (expected, documented per 018).
        assert ru["STACK"] <= 8, f"unexpected STACK in {name}: {ru}"
    else:
        assert ldl == 0 and stl == 0, f"spill in {name}: LDL={ldl}, STL={stl}"
        assert ru["STACK"] == 0, f"non-zero STACK in {name}: {ru}"

    clocks = [i for i, x in enumerate(ins) if "SR_CLOCKLO" in x.operands]
    entry = {
        "all_static_instructions": len(ins),
        "REG": ru["REG"],
        "STACK": ru["STACK"],
        "LDL": ldl,
        "STL": stl,
        "all_histogram": allh,
    }
    if len(clocks) == 2:
        mid = ins[clocks[0] + 1 : clocks[1]]
        entry["between_clocks_instructions"] = len(mid)
        entry["between_clocks_histogram"] = dict(sass.opcode_histogram(mid))

    if "fp8_tile_verify_k" in name or "nvfp4_tile_verify_k" in name or "mma_dist_k" in name:
        entry["mma_metrics"] = {
            "MMA_OPS": {k: v for k, v in allh.items() if any(tok in k for tok in ("HMMA", "QGMMA", "OMMA", "GMMA", "MMA"))},
            "MOV": sum(v for k, v in allh.items() if k.startswith("MOV")),
        }

    if "ws_mbarrier_bulk_ring_k" in name:
        entry["ws_metrics"] = {
            "USETMAXREG": sum(v for k, v in allh.items() if "SETMAXREG" in k),
            "UBLKCP": sum(v for k, v in allh.items() if k.startswith("UBLKCP")),
            "PHASECHK": sum(v for k, v in allh.items() if "PHASECHK" in k),
            "ARRIVE": sum(v for k, v in allh.items() if "ARRIVE" in k),
            "CALL": sum(v for k, v in allh.items() if k.startswith("CALL")),
        }

    if "tma_gather4_sw128_k" in name:
        entry["gather4_metrics"] = {
            "UTMALDG_GATHER4": sum(v for k, v in allh.items() if "UTMALDG" in k),
            "UTMACCTL_PF": sum(v for k, v in allh.items() if k.startswith("UTMACCTL.PF")),
            "CALL": sum(v for k, v in allh.items() if k.startswith("CALL")),
            "MOV": sum(v for k, v in allh.items() if k.startswith("MOV")),
        }

    report[name] = entry

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_021", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(encoding="utf-8"), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff == 0.0, v
(LOG / "parser-audit.log").write_text(str(v) + "\n", encoding="utf-8")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/fp8_fp4_ws_gather4.cu",
        ROOT / "probes/pro6000/run_fp8_fp4_ws_gather4.py",
        ROOT / "probes/pro6000/audit_fp8_fp4_ws_gather4.py",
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
    print("FUNC", k, "REG=", v_rep["REG"], "STACK=", v_rep["STACK"], "static=", v_rep["all_static_instructions"])
