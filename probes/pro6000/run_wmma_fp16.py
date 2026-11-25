#!/usr/bin/env python3
"""006 public WMMA FP16/FP32, original builder and bounded isolated stages."""
import os,sys,json,hashlib,subprocess,signal,time,math,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def cases():
 z=[0.0]*256; eye=[float(i==j) for i in range(16) for j in range(16)]
 ramp=[float(16*i+j-128) for i in range(16) for j in range(16)]
 acc=[float((3*i+5*j)%17-8) for i in range(16) for j in range(16)]
 yield 'identity-left',eye,ramp,z
 yield 'identity-right',ramp,eye,acc
 yield 'zero-product-nonzero-C',z,ramp,acc
 for k in range(16):
  a=z.copy();b=z.copy();i=(3*k+1)%16;j=(5*k+2)%16
  a[i*16+k]=float(-2 if k%2 else 3);b[k*16+j]=float(k%5-2)
  yield f'basis-k{k}',a,b,acc
 for variant in range(4):
  a=[float((i*3+k*5+variant)%9-4) for i in range(16) for k in range(16)]
  b=[float((k*7+j*3+variant*2)%11-5) for k in range(16) for j in range(16)]
  yield f'signed-pattern-{variant}',a,b,acc

def stage(s):
 print('[[BEGIN]]'+s,flush=True);assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
 sys.path.insert(0,str(ROOT/'builder'))
 from leaderboard import load_cuda_entry,load_binary_entry,cuda_kernel_flags
 src=ROOT/'wmma_fp16.cu';sha=hashlib.sha256(src.read_bytes()).hexdigest()
 flags=cuda_kernel_flags(src.read_text());print('[[N]]flags='+str(flags),flush=True)
 assert flags==['-O3','--use_fast_math','-arch=sm_120','-lineinfo']
 if s=='compile':
  fn=load_cuda_entry(src,'probe');binaries=list((Path(os.environ['FK_KERNEL_BUILD_DIR'])/fn.__module__).glob('*.so'));assert len(binaries)==1
  m={'module':fn.__module__,'binary':str(binaries[0]),'source_sha256':sha};(ROOT/'artifact.json').write_text(json.dumps(m,indent=2));print('[[N]]compile=PASS '+str(m),flush=True)
 else:
  m=json.loads((ROOT/'artifact.json').read_text());assert sha==m['source_sha256']
  fn=load_binary_entry(Path(m['binary']),m['module'],'probe');samples=outputs=0
  for name,a,b,c in cases():
   expected=[sum(a[i*16+k]*b[k*16+j] for k in range(16))+c[i*16+j] for i in range(16) for j in range(16)]
   got=fn(a,b,c);assert len(got)==272 and all(math.isfinite(v) for v in got)
   assert all(v==-32768.0 for v in got[:8]+got[264:])
   err=max(abs(x-y) for x,y in zip(expected,got[8:264]));rel=max(abs(x-y)/abs(x) if x else abs(y) for x,y in zip(expected,got[8:264]))
   assert err==rel==0,(name,err,rel)
   samples+=1;outputs+=256;print(f'[[N]]case={name} outputs=256 max_abs=0 max_rel=0 guards=PASS finite=PASS',flush=True)
  print(f'PROBE PASS max_diff=0.0 # wmma-fp16 samples={samples} output_elements={outputs}',flush=True)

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
