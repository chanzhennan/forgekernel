#!/usr/bin/env python3
"""018: Audit SM120 PDL, Softmax segment ILP, RMEM local frame & BF16 widen transient SASS, res-usage, and verdict."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-018"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_018", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text(encoding="utf-8")
res_text = (LOG / "res-usage.log").read_text(encoding="utf-8")

# Parse cuobjdump -res-usage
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

    entry = {
        "all_static_instructions": len(ins),
        "REG": ru["REG"],
        "STACK": ru["STACK"],
        "LDL": ldl,
        "STL": stl,
        "all_histogram": allh,
    }

    if "pdl_producer_k" in name or "pdl_consumer_k" in name:
        entry["pdl_metrics"] = {
            "PREEXIT": sum(v for k, v in allh.items() if k.startswith("PREEXIT")),
            "ACQBULK": sum(v for k, v in allh.items() if k.startswith("ACQBULK")),
            "LDG_CG": sum(v for k, v in allh.items() if "LDG" in k and "CG" in k),
        }

    if "softmax_handoff_k" in name:
        bar_arv_idx = next((i for i, x in enumerate(ins) if "BAR.ARV" in x.opcode or "BAR" in x.opcode), None)
        before_ins = ins[:bar_arv_idx] if bar_arv_idx is not None else []
        entry["handoff_metrics"] = {
            "bar_instruction_index": bar_arv_idx,
            "bar_opcode": ins[bar_arv_idx].opcode if bar_arv_idx is not None else None,
            "fmul_before_bar": sum(1 for x in before_ins if x.opcode.startswith("FMUL")),
            "mufu_before_bar": sum(1 for x in before_ins if x.opcode.startswith("MUFU")),
            "total_fmul": sum(v for k, v in allh.items() if k.startswith("FMUL")),
            "total_mufu": sum(v for k, v in allh.items() if k.startswith("MUFU")),
        }

    if "softmax_ilp_k" in name:
        entry["ilp_metrics"] = {
            "FMNMX": sum(v for k, v in allh.items() if k == "FMNMX" or k.startswith("FMNMX.")),
            "FMNMX3": sum(v for k, v in allh.items() if k.startswith("FMNMX3")),
            "FSETP": sum(v for k, v in allh.items() if k.startswith("FSETP")),
            "FSEL": sum(v for k, v in allh.items() if k.startswith("FSEL")),
            "MUFU": sum(v for k, v in allh.items() if k.startswith("MUFU")),
            "FADD": sum(v for k, v in allh.items() if k.startswith("FADD")),
        }

    if "softmax_byte_flags_k" in name:
        entry["byte_flags_metrics"] = {
            "LDS_U8": sum(v for k, v in allh.items() if "LDS.U8" in k or "LDS.S8" in k),
            "LDS_128": allh.get("LDS.128", 0),
            "PRMT": sum(v for k, v in allh.items() if k.startswith("PRMT")),
            "SHF": sum(v for k, v in allh.items() if k.startswith("SHF")),
        }

    if "rmem_bf16_widen_k" in name:
        widen_ops = sum(
            v
            for k, v in allh.items()
            if k.startswith(("SHF", "LOP3", "PRMT")) or k in ("IMAD.U32", "IMAD.SHL.U32")
        )
        entry["widen_metrics"] = {
            "widen_ops_total": widen_ops,
            "PRMT": sum(v for k, v in allh.items() if k.startswith("PRMT")),
            "SHF": sum(v for k, v in allh.items() if k.startswith("SHF")),
            "LOP3": sum(v for k, v in allh.items() if k.startswith("LOP3")),
            "F2FP": sum(v for k, v in allh.items() if k.startswith("F2FP")),
        }

    report[name] = entry

# Assertions for expected architectural properties
assert report["_Z14pdl_producer_kILi0EEvPKfPfPmii"]["pdl_metrics"]["PREEXIT"] == 0
assert report["_Z14pdl_producer_kILi1EEvPKfPfPmii"]["pdl_metrics"]["PREEXIT"] >= 1
assert report["_Z14pdl_producer_kILi2EEvPKfPfPmii"]["pdl_metrics"]["PREEXIT"] >= 1
assert report["_Z14pdl_consumer_kILi0EEvPKfPfPmi"]["pdl_metrics"]["ACQBULK"] == 0
assert report["_Z14pdl_consumer_kILi1EEvPKfPfPmi"]["pdl_metrics"]["ACQBULK"] >= 1

assert report["_Z18rmem_local_frame_kILi0EEvPKiPiPmii"]["STACK"] > 0
assert report["_Z18rmem_local_frame_kILi0EEvPKiPiPmii"]["STL"] > 0
assert report["_Z18rmem_local_frame_kILi1EEvPKiPiPmii"]["STACK"] == 0
assert report["_Z18rmem_local_frame_kILi2EEvPKiPiPmii"]["STACK"] == 0
assert report["_Z18rmem_local_frame_kILi3EEvPKiPiPmii"]["STACK"] == 0

assert report["_Z17rmem_bf16_widen_kILi0EEvPKjS1_PjPmi"]["STACK"] == 0
assert report["_Z17rmem_bf16_widen_kILi1EEvPKjS1_PjPmi"]["STACK"] == 0
assert report["_Z17rmem_bf16_widen_kILi2EEvPKjS1_PjPmi"]["STACK"] == 0
assert report["_Z17rmem_bf16_widen_kILi3EEvPKjS1_PjPmi"]["STACK"] > 0

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_018", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(encoding="utf-8"), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff <= 1e-4, v
(LOG / "parser-audit.log").write_text(str(v) + "\n", encoding="utf-8")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/pdl_ilp_rmem.cu",
        ROOT / "probes/pro6000/run_pdl_ilp_rmem.py",
        ROOT / "probes/pro6000/audit_pdl_ilp_rmem.py",
        ROOT / "src/forgekernel/card_template/eval/leaderboard.py",
        ROOT / "src/forgekernel/card_template/eval/timing.py",
        ROOT / "skills/sass/sass_tools.py",
        ROOT / "src/forgekernel/loop/parse.py",
    ]
}
(LOG / "local-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")

r = json.loads((LOG / "results.json").read_text(encoding="utf-8"))
print("OVERALL_MAX_DIFF", r["overall_max_diff"])
print("PARSER_VERDICT", v)
for k, v_rep in sorted(report.items()):
    extra = f"REG={v_rep['REG']} STACK={v_rep['STACK']} LDL={v_rep['LDL']} STL={v_rep['STL']}"
    for mkey in ("pdl_metrics", "handoff_metrics", "ilp_metrics", "byte_flags_metrics", "widen_metrics"):
        if mkey in v_rep:
            extra += f" {mkey}={v_rep[mkey]}"
    print("FUNC", k, "static=", v_rep["all_static_instructions"], extra)
