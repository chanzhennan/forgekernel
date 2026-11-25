#!/usr/bin/env python3
"""Use original SASS parsing/histogram and original numeric verdict parser."""
import sys,importlib.util,json,re,hashlib,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
LOG=ROOT/'probes/pro6000/logs-011'
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
sass=load('fk_sass_011',ROOT/'skills/sass/sass_tools.py')
text=(LOG/'sass.log').read_text();parts=re.split(r'Function\s*:\s*(\S+)',text);report={}
for name,body in zip(parts[1::2],parts[2::2]):
 parsed=sass.parse_sass(body);assert not parsed.errors
 ins=parsed.instructions; clocks=[i for i,x in enumerate(ins) if 'SR_CLOCKLO' in x.operands]
 assert len(clocks)==2,(name,clocks)
 mid=ins[clocks[0]+1:clocks[1]];h=dict(sass.opcode_histogram(mid));allh=dict(sass.opcode_histogram(ins))
 is_empty='chain_0' in name
 assert h.get('FFMA',0)==(0 if is_empty else 16)
 assert all(not x.opcode.startswith(('LDL','STL')) for x in ins)
 backedges=[x for x in mid if x.opcode=='BRA'];assert len(backedges)==(0 if is_empty else 1)
 loop=[]
 if backedges:
  start=int(backedges[0].operands.strip(),16);end=int(backedges[0].addr,16)
  loop=[x for x in mid if start<=int(x.addr,16)<=end]
 report[name]={'all_static_instructions':len(ins),'all_histogram':allh,'between_clocks_histogram':h,'loop_histogram':dict(sass.opcode_histogram(loop)),'clock_reads':[str(ins[i]) for i in clocks],'spills':0,'empty_loop_eliminated':is_empty}
(LOG/'sass-counts.json').write_text(json.dumps(report,indent=2))
# Direct-load unchanged modules avoids importing the full loop package on Python3.10.
sys.path.insert(0,str(ROOT/'src'))
load('forgekernel.inner.trajectory',ROOT/'src/forgekernel/inner/trajectory.py')
p=load('fk_parse_011',ROOT/'src/forgekernel/loop/parse.py')
v=p.parse_probe_verdict((LOG/'execution.log').read_text(),audit=True);assert v.passed and v.max_diff==0
(LOG/'parser-audit.log').write_text(str(v)+'\n')
hashes={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [ROOT/'probes/pro6000/reg_chain.cu',ROOT/'probes/pro6000/run_reg_chain.py',ROOT/'src/forgekernel/card_template/eval/leaderboard.py',ROOT/'skills/sass/sass_tools.py',ROOT/'src/forgekernel/loop/parse.py']}
(LOG/'local-hashes.json').write_text(json.dumps(hashes,indent=2))
r=json.loads((LOG/'results.json').read_text())
for s in r['summary']:
 if s['reps']==4096:print(s)
print('CLOCK_SAMPLES',r['clocks_during_run'])
print('SASS',json.dumps(report,indent=2));print(v)
