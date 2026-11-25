#!/usr/bin/env python3
"""003 shared-memory exchange: original builder, bounded isolated stages."""
import os,sys,json,hashlib,subprocess,signal,time,math,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SIZES=(1,3,4,5,31,32,33,63,64,65,127,128,129,255,256,257,1023,1024,1025,4095,4096,4097)
def stage(s):
 print('[[BEGIN]]'+s,flush=True)
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
 sys.path.insert(0,str(ROOT/'builder'))
 from leaderboard import load_cuda_entry,load_binary_entry,cuda_kernel_flags
 src=ROOT/'shared_exchange.cu'; sha=hashlib.sha256(src.read_bytes()).hexdigest()
 flags=cuda_kernel_flags(src.read_text());print('[[N]]flags='+str(flags),flush=True)
 assert flags==['-O3','--use_fast_math','-arch=sm_120','-lineinfo']
 if s=='compile':
  fn=load_cuda_entry(src,'probe'); binaries=list((Path(os.environ['FK_KERNEL_BUILD_DIR'])/fn.__module__).glob('*.so'));assert len(binaries)==1
  m={'module':fn.__module__,'binary':str(binaries[0]),'source_sha256':sha}
  (ROOT/'artifact.json').write_text(json.dumps(m,indent=2));print('[[N]]compile=PASS '+str(m),flush=True)
 else:
  m=json.loads((ROOT/'artifact.json').read_text());assert sha==m['source_sha256']
  fn=load_binary_entry(Path(m['binary']),m['module'],'probe');samples=elements=0
  for padded in range(2):
   for mode in range(3):
    for n in SIZES:
     x=[float(i-n//2) for i in range(n)]; expected=[]
     for i in range(n):
      lane=i%128;base=i-lane
      peer=(lane^65) if mode==0 else ((lane+33)%128 if mode==1 else 127-lane)
      expected.append(x[base+peer] if base+peer<n else -4096.0)
     got=fn(x,padded,mode)
     assert len(got)==n+8 and all(math.isfinite(v) for v in got)
     assert all(v==-8192.0 for v in got[:4]+got[4+n:])
     err=max(abs(a-b) for a,b in zip(expected,got[4:4+n]));assert err==0,(padded,mode,n,err)
     samples+=1;elements+=n
    print(f'[[N]]padded={padded} mode={mode} sizes={len(SIZES)} max_diff=0 guards=PASS finite=PASS',flush=True)
  print(f'PROBE PASS max_diff=0.0 # shared-exchange samples={samples} elements={elements}',flush=True)
def main():
 if len(sys.argv)>1:
  try:stage(sys.argv[1]);return 0
  except Exception:traceback.print_exc();print('PROBE FAIL max_diff=nan # '+sys.argv[1],flush=True);return 1
 results=[]
 for s,budget in [('compile',180),('run',30)]:
  start=time.monotonic();p=ROOT/(s+'.log')
  with p.open('x') as out:
   child=subprocess.Popen([sys.executable,'-u',__file__,s],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=child.wait(timeout=budget)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait();rc=124
  text=p.read_text();print(text,end='',flush=True)
  ok=rc==0 and ('[[N]]compile=PASS' if s=='compile' else 'PROBE PASS max_diff=0.0') in text
  results.append({'stage':s,'exit':rc,'wall_seconds':round(time.monotonic()-start,3),'pass':ok})
  if not ok:print('PROBE FAIL max_diff=nan # stage incomplete',flush=True);break
 print('DIGEST '+json.dumps(results),flush=True)
 return 0 if len(results)==2 and all(r['pass'] for r in results) else 1
if __name__=='__main__':sys.exit(main())
