#!/usr/bin/env python3
"""007: serial sanitizer checks of existing, hash-bound binaries; never build."""
import hashlib,json,os,re,signal,subprocess,sys,time
from pathlib import Path
out=Path(sys.argv[1]); config=json.loads(Path(sys.argv[2]).read_text())
out.mkdir(exist_ok=False)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def capture(name,cmd):
 p=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (out/name).write_text(p.stdout+f'\nEXIT={p.returncode}\n'); assert p.returncode==0,(name,p.returncode)
 return p.stdout
def environment(name):
 capture(name,['bash','-c','set -e; compute-sanitizer --version; id; nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv; nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv; ps -p 1,9639,9640,9641,9642,9643,9644,9645,9646 -o pid,comm'])
environment('environment-before.log')
bindings=[]; results=[]
for c in config:
 root=Path(c['root']); m=json.loads((root/'artifact.json').read_text())
 assert m==c['manifest'],('manifest mismatch',c['id'])
 paths={'source':root/c['source'],'driver':root/c['driver'],'builder':root/'builder/leaderboard.py','binary':Path(m['binary'])}
 hashes={key:sha(p) for key,p in paths.items()}
 for key in ('source','driver','builder'): assert hashes[key]==c['hashes'][key],(c['id'],key)
 assert hashes['source']==m['source_sha256']
 # The existing manifest uniquely locates the already certified binary; bind its exact hash now.
 binding={'id':c['id'],'paths':{k:str(v) for k,v in paths.items()},'hashes':hashes,'manifest':m}
 bindings.append(binding)
 (out/'bindings.json').write_text(json.dumps(bindings,indent=2)+'\n')
 for tool in c['tools']:
  cmd=['compute-sanitizer','--tool',tool,'--error-exitcode','86','--target-processes','application-only',sys.executable,'-u',str(paths['driver']),'run']
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',MAX_JOBS='1')
  start=time.monotonic(); log=out/f"{c['id']}-{tool}.log"
  with log.open('x') as f:
   p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   try: rc=p.wait(timeout=45)
   except subprocess.TimeoutExpired:
    os.killpg(p.pid,signal.SIGKILL);p.wait();rc=124
  text=log.read_text(); summary=re.findall(r'(?:ERROR|RACECHECK) SUMMARY:.*',text)
  zero=any(re.search(r'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards',s) for s in summary)
  clean=zero and not any(re.search(r'(?:ERROR SUMMARY: [1-9]|RACECHECK SUMMARY: [1-9])',s) for s in summary)
  row={'id':c['id'],'tool':tool,'command':cmd,'exit':rc,'wall_seconds':round(time.monotonic()-start,3),'summary':summary,'probe_pass':'PROBE PASS max_diff=0.0' in text,'status':'PASS' if rc==0 and clean and 'PROBE PASS max_diff=0.0' in text else 'TIMEOUT' if rc==124 else 'REVIEW','hashes':hashes}
  results.append(row);print(json.dumps(row),flush=True)
  (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
 for key,p in paths.items(): assert sha(p)==hashes[key],('file changed',c['id'],key)
environment('environment-after.log')
print('SERIAL_MATRIX_COMPLETE',flush=True)
