#!/usr/bin/env python3
"""019: Audit SM120 TMA 2D/3D, mbarrier Ring Loop shapes, and CLC work queue SASS, res-usage, and verdict."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-019"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_019", ROOT / "skills/sass/sass_tools.py")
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
    # Only kScope=1 (.shared::cluster) is allowed to incur a stack/STL frame for its CALL.ABS.NOINC helper.
    if "tma_2d_roundtrip_kILi1E" not in name:
        assert ldl == 0 and stl == 0, f"spill in {name}: LDL={ldl}, STL={stl}"
        assert ru["STACK"] == 0, f"non-zero STACK in {name}: {ru}"

    entry = {
        "all_static_instructions": len(ins),
        "REG": ru["REG"],
        "STACK": ru["STACK"],
        "LDL": ldl,
        "STL": stl,
        "all_histogram": allh,
    }

    if "tma_2d_roundtrip_k" in name or "tma_3d_flat_restage_k" in name:
        entry["tma_metrics"] = {
            "UTMALDG_2D": sum(v for k, v in allh.items() if k.startswith("UTMALDG.2D")),
            "UTMALDG_3D": sum(v for k, v in allh.items() if k.startswith("UTMALDG.3D")),
            "UTMASTG_2D": sum(v for k, v in allh.items() if k.startswith("UTMASTG.2D")),
            "UTMACCTL_PF": sum(v for k, v in allh.items() if k.startswith("UTMACCTL.PF")),
            "UTMACCTL_IV": sum(v for k, v in allh.items() if k.startswith("UTMACCTL.IV")),
            "UTMACMDFLUSH": sum(v for k, v in allh.items() if k.startswith("UTMACMDFLUSH")),
            "CALL_ABS_NOINC": sum(v for k, v in allh.items() if k.startswith("CALL")),
            "MOV": sum(v for k, v in allh.items() if k.startswith("MOV")),
        }

    if "mbarrier_ring_shape_k" in name:
        imm_phasechk = sum(
            1
            for x in ins
            if "PHASECHK" in x.opcode and re.search(r"\+0x[0-9a-fA-F]+\]", x.operands)
        )
        entry["ring_metrics"] = {
            "UBLKCP": sum(v for k, v in allh.items() if k.startswith("UBLKCP")),
            "IMAD_HI": sum(v for k, v in allh.items() if "IMAD.HI" in k),
            "PHASECHK": sum(v for k, v in allh.items() if "PHASECHK" in k),
            "PHASECHK_with_imm_offset": imm_phasechk,
            "ARRIVE": sum(v for k, v in allh.items() if "ARRIVE" in k),
        }

    if "clc_work_queue_k" in name:
        entry["clc_metrics"] = {
            "UGETNEXTWORKID": sum(v for k, v in allh.items() if k.startswith("UGETNEXTWORKID")),
            "LDS_128": allh.get("LDS.128", 0),
            "PHASECHK": sum(v for k, v in allh.items() if "PHASECHK" in k),
            "ARRIVE": sum(v for k, v in allh.items() if "ARRIVE" in k),
        }

    report[name] = entry

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_019", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(encoding="utf-8"), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff == 0.0, v
(LOG / "parser-audit.log").write_text(str(v) + "\n", encoding="utf-8")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/tma_mbarrier_clc.cu",
        ROOT / "probes/pro6000/run_tma_mbarrier_clc.py",
        ROOT / "probes/pro6000/audit_tma_mbarrier_clc.py",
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
    extra = f"REG={v_rep['REG']} STACK={v_rep['STACK']}"
    for mkey in ("tma_metrics", "ring_metrics", "clc_metrics"):
        if mkey in v_rep:
            extra += f" {mkey}={v_rep[mkey]}"
    print("FUNC", k, "static=", v_rep["all_static_instructions"], extra)
