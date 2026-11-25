#!/usr/bin/env python3
"""Op-01A: Audit FP8 gather_index_k_scale_prefix_into SASS, res-usage, verdict, and paired timings."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
LOG = ROOT / "probes/pro6000/ops/logs-op01a"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


sass = load("fk_sass_op01a", ROOT / "skills/sass/sass_tools.py")
text = (LOG / "sass.log").read_text()
parts = re.split(r"Function\s*:\s*(\S+)", text)

res_text = (LOG / "res-usage.log").read_text()
res_map = {}
cur_fn = None
for line in res_text.splitlines():
    m_fn = re.search(r"Function\s+(\S+):", line)
    if m_fn:
        cur_fn = m_fn.group(1)
        res_map[cur_fn] = {}
        continue
    if cur_fn:
        m_reg = re.search(r"REG:(\d+)", line)
        m_stack = re.search(r"STACK:(\d+)", line)
        m_smem = re.search(r"SHARED:(\d+)", line)
        m_local = re.search(r"LOCAL:(\d+)", line)
        if m_reg:
            res_map[cur_fn]["REG"] = int(m_reg.group(1))
        if m_stack:
            res_map[cur_fn]["STACK"] = int(m_stack.group(1))
        if m_smem:
            res_map[cur_fn]["SHARED"] = int(m_smem.group(1))
        if m_local:
            res_map[cur_fn]["LOCAL"] = int(m_local.group(1))

report = {}
for name, body in zip(parts[1::2], parts[2::2]):
    parsed = sass.parse_sass(body)
    assert not parsed.errors, (name, parsed.errors)
    ins = parsed.instructions
    allh = dict(sass.opcode_histogram(ins))
    spills = sum(1 for x in ins if x.opcode.startswith(("LDL", "STL")))
    assert spills == 0, f"unexpected spill in {name}: {spills}"
    ldg_ops = [f"{x.opcode} {x.operands}" for x in ins if x.opcode.startswith("LDG")]
    stg_ops = [f"{x.opcode} {x.operands}" for x in ins if x.opcode.startswith("STG")]
    rinfo = res_map.get(name, {})
    assert rinfo.get("STACK", 0) == 0, f"unexpected STACK in {name}: {rinfo}"
    assert rinfo.get("SHARED", 0) == 0, f"unexpected SHARED in {name}: {rinfo}"
    report[name] = {
        "all_static_instructions": len(ins),
        "all_histogram": allh,
        "ldg_instructions": ldg_ops,
        "stg_instructions": stg_ops,
        "spills": spills,
        "res_usage": rinfo,
    }

(LOG / "sass-counts.json").write_text(json.dumps(report, indent=2) + "\n")

sys.path.insert(0, str(ROOT / "src"))
load("forgekernel.inner.trajectory", ROOT / "src/forgekernel/inner/trajectory.py")
p = load("fk_parse_op01a", ROOT / "src/forgekernel/loop/parse.py")
v = p.parse_probe_verdict((LOG / "execution.log").read_text(), audit=True)
assert v.passed and v.found and v.numeric and v.max_diff == 0.0, v
(LOG / "parser-audit.log").write_text(str(v) + "\n")

hashes = {
    str(x.relative_to(ROOT)): hashlib.sha256(x.read_bytes()).hexdigest()
    for x in [
        ROOT / "probes/pro6000/ops/fp8_gather_index_k.cu",
        ROOT / "probes/pro6000/ops/run_fp8_gather_index_k.py",
        ROOT / "probes/pro6000/ops/audit_fp8_gather_index_k.py",
        ROOT / "src/forgekernel/card_template/eval/leaderboard.py",
        ROOT / "src/forgekernel/card_template/eval/timing.py",
        ROOT / "skills/sass/sass_tools.py",
        ROOT / "src/forgekernel/loop/parse.py",
    ]
}
(LOG / "local-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")

r = json.loads((LOG / "results.json").read_text())
lines = [f"PARSER_VERDICT {v}"]
for k, v_rep in sorted(report.items()):
    ru = v_rep["res_usage"]
    lines.append(
        f"FUNC {k} REG={ru.get('REG')} STACK={ru.get('STACK')} SHARED={ru.get('SHARED')} "
        f"STATIC={v_rep['all_static_instructions']} LDG={len(v_rep['ldg_instructions'])} STG={len(v_rep['stg_instructions'])}"
    )

for seq_len in (2048, 8192, 32768, 65536, 131072):
    for cand in ("cuda_256_na_ef", "cuda_256_nc"):
        rows = [x for x in r["measurements"] if x["seq_len"] == seq_len and x["candidate"] == cand]
        ref_dev = [x["performance"]["ref_device_ms"] * 1000.0 for x in rows]
        cand_dev = [x["performance"]["device_median_ms"] * 1000.0 for x in rows]
        ref_e2e = [x["performance"]["ref_median_ms"] * 1000.0 for x in rows]
        cand_e2e = [x["performance"]["gather_median_ms"] * 1000.0 for x in rows]
        ratios = [x["performance"]["vs_ref_device"] for x in rows]
        ref_hb = [x["paired"]["ref"]["host_bound_ratio"] for x in rows]
        cand_hb = [x["paired"]["kernel"]["host_bound_ratio"] for x in rows]
        ref_bw = [x["ref_gbps"] for x in rows]
        cand_bw = [x["cand_gbps"] for x in rows]
        lines.append(
            f"TIMING seq_len={seq_len} cand={cand} "
            f"ref_e2e={statistics.median(ref_e2e):.2f}us cand_e2e={statistics.median(cand_e2e):.2f}us "
            f"ref_dev={statistics.median(ref_dev):.3f}us[{min(ref_dev):.3f},{max(ref_dev):.3f}] "
            f"cand_dev={statistics.median(cand_dev):.3f}us[{min(cand_dev):.3f},{max(cand_dev):.3f}] "
            f"vs_ref={statistics.median(ratios):.4f}x[{min(ratios):.4f},{max(ratios):.4f}] "
            f"bw={statistics.median(ref_bw):.1f}->{statistics.median(cand_bw):.1f}GB/s "
            f"hb_ref={min(ref_hb):.3f}..{max(ref_hb):.3f} hb_cand={min(cand_hb):.3f}..{max(cand_hb):.3f}"
        )

summary = "\n".join(lines) + "\n"
(LOG / "audit.log").write_text(summary)
print(summary, end="")
