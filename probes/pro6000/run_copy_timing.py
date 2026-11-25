#!/usr/bin/env python3
import os,sys,json,hashlib,subprocess,time,signal,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'builder'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stage(which):
 import torch
 from leaderboard import load_cuda_entry,load_binary_entry,cuda_kernel_flags
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
 src=ROOT/'copy_timing.cu'
 if which=='compile':
  fn=load_cuda_entry(src,'copy'); binaries=list((Path(os.environ['FK_KERNEL_BUILD_DIR'])/fn.__module__).glob('*.so'));assert len(binaries)==1
  artifact={'module':fn.__module__,'binary':str(binaries[0]),'binary_sha256':sha(binaries[0]),'source_sha256':sha(src)}
  (ROOT/'artifact.json').write_text(json.dumps(artifact,indent=2));print('COMPILE PASS',artifact,flush=True);return
 import timing
 artifact=json.loads((ROOT/'artifact.json').read_text());assert sha(src)==artifact['source_sha256'];assert sha(artifact['binary'])==artifact['binary_sha256']
 fn=load_binary_entry(Path(artifact['binary']),artifact['module'],'copy')
 assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(12,0)
 torch.manual_seed(20261124)
 correct=[]
 for n in [1,3,4,5,31,32,33,255,256,257,4095,4096,4097]:
  x=torch.randint(-1024,1025,(n,),dtype=torch.int32).float().cuda(); backing=torch.full((n+8,),-8192.,device='cuda');out=backing[4:4+n]
  for vector in [False,True]:
   backing.fill_(-8192.);fn(x,out,vector);torch.cuda.synchronize()
   diff=(out-x).abs().max().item();assert diff==0 and torch.isfinite(out).all().item();assert (backing[:4]==-8192).all().item() and (backing[4+n:]==-8192).all().item()
   correct.append({'n':n,'vector':vector,'max_diff':diff})
 del x,backing,out
 print('PROBE PASS max_diff=0.0 # correctness cases=26',flush=True)
 results=[]
 for n in [4096,262144,4194304]:
  # Three preallocated tensors, same input, disjoint outputs; CPU setup outside timing.
  x=torch.randint(-1024,1025,(n,),dtype=torch.int32).float().cuda();s=torch.empty_like(x);v=torch.empty_like(x)
  scalar=lambda:fn(x,s,False);vector=lambda:fn(x,v,True)
  scalar();vector();torch.cuda.synchronize();assert torch.equal(s,x) and torch.equal(v,x)
  for repeat in range(3):
   paired=timing.measure_paired(vector,scalar) # unchanged defaults including 4s burn-in
   perf=timing.paired_performance(paired,e2e_key='copy_median_ms',ndigits=8)
   valid=all(paired[side].get('host_bound_ratio',float('inf'))<timing.HOST_BOUND_RATIO_WARN for side in ['kernel','ref'])
   row={'n':n,'repeat':repeat,'paired':paired,'performance':perf,'device_window_valid':valid,'calls':{'scalar':820,'vector':820+20*paired['burn_in_rounds']},'explicit_tensor_bytes':3*n*4}
   results.append(row);print('RESULT '+json.dumps(row),flush=True)
   (ROOT/'results.json').write_text(json.dumps({'correctness':correct,'measurements':results,'seed':20261124,'timing_sha256':sha(ROOT/'builder/timing.py'),'builder_sha256':sha(ROOT/'builder/leaderboard.py')},indent=2))
  assert torch.equal(s,x) and torch.equal(v,x)
  del scalar,vector,x,s,v
 print('TIMING COMPLETE',flush=True)
def main():
 if len(sys.argv)>1:
  try:stage(sys.argv[1]);return 0
  except Exception:traceback.print_exc();return 1
 outcomes=[]
 for which,budget in [('compile',180),('run',90)]:
  t=time.monotonic()
  with (ROOT/(which+'.log')).open('x') as f:
   child=subprocess.Popen([sys.executable,'-u',__file__,which],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=child.wait(timeout=budget)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait();rc=124
  print((ROOT/(which+'.log')).read_text(),flush=True);outcomes.append({'stage':which,'exit':rc,'wall_seconds':time.monotonic()-t})
  if rc:break
 print('DIGEST '+json.dumps(outcomes),flush=True)
 return 0 if len(outcomes)==2 and all(x['exit']==0 for x in outcomes) else 1
if __name__=='__main__':sys.exit(main())
