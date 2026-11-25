#!/usr/bin/env python3
"""017: Audit SM120 compiler lowering & codegen SASS histograms and verdict."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "probes/pro6000/logs-017"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_017", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text(encoding="utf-8")
parts = re.split(r"Function\s*:\s*(\S+)", text)
report = {}

for name, body in zip(parts[1::2], parts[2::2]):
    parsed = sass.parse_sass(body)
    assert not parsed.errors, (name, parsed.errors)
    ins = parsed.instructions
    allh = dict(sass.opcode_histogram(ins))
    assert all(not x.opcode.startswith(("LDL", "STL")) for x in ins), f"spill in {name}"

    gen_ld = sum(v for k, v in allh.items() if k == "LD" or k.startswith("LD.E"))
    gen_st = sum(v for k, v in allh.items() if k == "ST" or k.startswith("ST.E"))
    lds_all = sum(v for k, v in allh.items() if k.startswith("LDS"))
    lds_128 = allh.get("LDS.128", 0)
    sts_all = sum(v for k, v in allh.items() if k.startswith("STS"))

    entry = {
        "all_static_instructions": len(ins),
        "all_histogram": allh,
        "generic_ld_count": gen_ld,
        "generic_st_count": gen_st,
        "shared_lds_count": lds_all,
        "shared_lds128_count": lds_128,
        "shared_sts_count": sts_all,
        "spills": 0,
    }

    if "ldg_prologue_mma_k" in name:
        hmma_idx = next((i for i, x in enumerate(ins) if "HMMA" in x.opcode), None)
        assert hmma_idx is not None, name
        seg_p = ins[:hmma_idx]
        zero_writes = 0
        for x in seg_p:
            if x.opcode in ("MOV", "IMAD.MOV.U32") and ("RZ" in x.operands or " 0x0" in x.operands):
                zero_writes += 1
            elif x.opcode == "CS2R" and "SRZ" in x.operands:
                zero_writes += 2
        entry["first_hmma_index"] = hmma_idx
        entry["segment_p_zero_writes"] = zero_writes
        entry["segment_p_histogram"] = dict(sass.opcode_histogram(seg_p))

    if "select_mask_k" in name:
        fsel = sum(v for k, v in allh.items() if k.startswith("FSEL"))
        i2f = sum(v for k, v in allh.items() if k.startswith("I2F"))
        fma_pipe = sum(v for k, v in allh.items() if k.startswith(("FFMA", "FMUL", "FADD")))
        fmnmx = sum(v for k, v in allh.items() if k.startswith("FMNMX"))
        lop3 = sum(v for k, v in allh.items() if k.startswith("LOP3"))
        bssy = sum(v for k, v in allh.items() if k.startswith("BSSY"))
        entry["select_metrics"] = {
            "FSEL": fsel,
            "I2F": i2f,
            "FMA_pipe_FFMA_FMUL_FADD": fma_pipe,
            "FMNMX": fmnmx,
            "LOP3": lop3,
            "BSSY": bssy,
        }

    report[name] = entry

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_017", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(encoding="utf-8"), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff <= 1e-5, v
(LOG / "parser-audit.log").write_text(str(v) + "\n", encoding="utf-8")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/codegen_lowering_opts.cu",
        ROOT / "probes/pro6000/run_codegen_lowering_opts.py",
        ROOT / "probes/pro6000/audit_codegen_lowering_opts.py",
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
    extra = ""
    if "segment_p_zero_writes" in v_rep:
        extra = f" first_hmma={v_rep['first_hmma_index']} segP_zero_writes={v_rep['segment_p_zero_writes']}"
    elif "select_metrics" in v_rep:
        extra = f" select_metrics={v_rep['select_metrics']}"
    else:
        extra = (
            f" genLD={v_rep['generic_ld_count']} genST={v_rep['generic_st_count']} "
            f"LDS={v_rep['shared_lds_count']} LDS128={v_rep['shared_lds128_count']} STS={v_rep['shared_sts_count']}"
        )
    print("FUNC", k, "static=", v_rep["all_static_instructions"], extra)
