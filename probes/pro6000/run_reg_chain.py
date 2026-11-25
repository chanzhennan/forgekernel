#!/usr/bin/env python3
"""011: single-asm register-chain readings; not an SM-wide peak benchmark."""
import os,sys,json,hashlib,subprocess,signal,time,math,traceback,statistics,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def stage(s):
 print('[[BEGIN]]'+s,flush=True)
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
 sys.path.insert(0,str(ROOT/'builder'))
 from leaderboard import load_cuda_entry,load_binary_entry,cuda_kernel_flags
 src=ROOT/'reg_chain.cu';sha=hashlib.sha256(src.read_bytes()).hexdigest()
 print('[[N]]flags='+str(cuda_kernel_flags(src.read_text())),flush=True)
 if s=='compile':
  fn=load_cuda_entry(src,'probe');bins=list((Path(os.environ['FK_KERNEL_BUILD_DIR'])/fn.__module__).glob('*.so'));assert len(bins)==1
  m={'module':fn.__module__,'binary':str(bins[0]),'source_sha256':sha}
  (ROOT/'artifact.json').write_text(json.dumps(m,indent=2));print('[[N]]compile=PASS '+str(m),flush=True)
 else:
  m=json.loads((ROOT/'artifact.json').read_text());assert sha==m['source_sha256']
  fn=load_binary_entry(Path(m['binary']),m['module'],'probe')
  clocks=[];stop=threading.Event()
  def sample():
   while not stop.is_set():
    t=time.monotonic()
    try:
     p=subprocess.run(['nvidia-smi','-i','0','--query-gpu=uuid,clocks.sm,clocks.mem,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
     clocks.append({'monotonic':t,'exit':p.returncode,'reading':p.stdout.strip()})
    except Exception as e:clocks.append({'monotonic':t,'error':repr(e)})
    stop.wait(.05)
  sampler=threading.Thread(target=sample,daemon=True);sampler.start()
  rows=[];samples=elements=0
  try:
   for threads in (32,128):
    for reps in (256,1024,4096):
     # One untimed warmup per condition; all outputs still checked.
     for repeat in range(8):
      # Alternating order avoids always warming the serial path first.
      for chains in ((0,1,4,16) if repeat%2==0 else (16,4,1,0)):
       out,ticks=fn(chains,threads,reps)
       expected=[float(i%16-8+(reps*16//chains if chains and i%16<chains else 0)) for i in range(threads*16)]
       assert len(out)==len(expected) and all(math.isfinite(v) for v in out)
       err=max(abs(a-b) for a,b in zip(out,expected));assert err==0,(chains,threads,reps,err)
       assert len(ticks)==threads//32 and all(0<t<10**9 for t in ticks)
       samples+=1;elements+=len(out)
       if repeat:rows.append({'threads':threads,'reps':reps,'chains':chains,'repeat':repeat,'warp_ticks':ticks,'cycles_per_round':[t/reps for t in ticks]})
   summary=[]
   for threads in (32,128):
    for reps in (256,1024,4096):
     for chains in (0,1,4,16):
      r=[x for x in rows if (x['threads'],x['reps'],x['chains'])==(threads,reps,chains)]
      medians=[statistics.median(x['cycles_per_round']) for x in r]
      summary.append({'threads':threads,'reps':reps,'chains':chains,'launches':len(r),'median_cycles_per_round':statistics.median(medians),'min':min(medians),'max':max(medians),'per_launch_warp_medians':medians})
   print(f'PROBE PASS max_diff=0.0 # reg-chain samples={samples} elements={elements}',flush=True)
  finally:
   stop.set();sampler.join(timeout=4)
  result={'rows':rows,'summary':summary,'clocks_during_run':clocks,'samples_including_warmup':samples,'output_elements':elements,'numerical_max_diff':0,'clock_note':'Host samples during run, not synchronized to instruction stamps; no cycles-to-ns conversion.'}
  (ROOT/'results.json').write_text(json.dumps(result,indent=2))
  for x in summary:print('[[N]]'+json.dumps(x),flush=True)

def main():
 if len(sys.argv)>1:
  try:stage(sys.argv[1]);return 0
  except Exception:traceback.print_exc();print('PROBE FAIL max_diff=nan # '+sys.argv[1],flush=True);return 1
 results=[]
 for s,budget in [('compile',180),('run',60)]:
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
