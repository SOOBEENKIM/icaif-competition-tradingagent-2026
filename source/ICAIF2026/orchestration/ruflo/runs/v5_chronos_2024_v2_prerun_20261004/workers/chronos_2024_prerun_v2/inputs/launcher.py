"""Director-owned hard wall-time supervisor, exact review required; no automatic retry."""
import argparse,fcntl,hashlib,json,math,os,signal,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STOP_SIGNAL=None
def request_stop(number,frame):
 global STOP_SIGNAL
 STOP_SIGNAL=number
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 t=p.with_suffix('.partial');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
def main():
 signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
 ap=argparse.ArgumentParser();ap.add_argument('--registration',required=True);args=ap.parse_args()
 p=(ROOT/args.registration).resolve()
 if not p.is_relative_to(ROOT/'immutable_preregistrations'):raise ValueError('registration path')
 reg=json.loads(p.read_text());cycle=reg['id'];driver=ROOT/reg['driver_name'];out=ROOT/'cycles'/cycle
 if out.exists():raise RuntimeError('existing cycle, do not replay')
 review=json.loads((ROOT/'reviews'/f'{cycle}.json').read_text())
 for name in ['driver_sha256','guard_sha256','runner_sha256','watchdog_sha256','bootstrap_sha256']:
  if review[name]!=reg[name]:raise ValueError('review hash')
 if not review['approved'] or review['registration_sha256']!=sha(p):raise ValueError('exact review approval required')
 if sha(driver)!=reg['driver_sha256'] or sha(ROOT/'v5_guard_v4.py')!=reg['guard_sha256'] or sha(Path(__file__))!=reg['runner_sha256'] or sha(ROOT/'compute_watchdog_v4.py')!=reg['watchdog_sha256'] or sha(ROOT/'child_bootstrap.py')!=reg['bootstrap_sha256']:raise ValueError('changed reviewed source')
 for name,value in reg['dependencies'].items():
  if sha(ROOT.parents[1]/name)!=value:raise ValueError('changed dependency '+name)
 budget=json.loads((ROOT/'budget_contract.json').read_text());ledger=ROOT/'science_ledger.json'
 started=time.monotonic();pid=None;watchdog=None;go_read=None;go_write=None;status='FAILED';reason=None;returncode=None
 with (ROOT/'supervisor.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  d=json.loads(ledger.read_text())
  if any(c['status']=='RESERVED' for c in d['calls']) or any(r['status']=='RUNNING' for r in d.get('compute_runs',[])):raise RuntimeError('unresolved prior work: reconcile, no replay')
  remaining=budget['global']['science_seconds']-d['actual_counts']['science_seconds']
  wall=(datetime.fromisoformat(budget['deadline_utc'])-datetime.now(timezone.utc)).total_seconds()
  allowed=math.floor(min(reg['limits']['science_seconds'],remaining,wall))
  if allowed<10:raise RuntimeError('insufficient remaining global/cycle/deadline time')
  hard_stop=started+allowed-5
  inventory=subprocess.run(['/bin/ps','-axo','pid=,comm=,args='],capture_output=True,text=True,check=True,timeout=5)
  legacy_jobs=[]
  for line in inventory.stdout.splitlines():
   fields=line.strip().split(None,2)
   if len(fields)==3 and 'python' in fields[1].lower() and ('experiments/continuous_research_' in fields[2] or 'experiments/model_comparison_' in fields[2]):legacy_jobs.append(int(fields[0]))
  if legacy_jobs:raise RuntimeError('legacy scientific process active; wait for completion')
  entry={'cycle':cycle,'status':'RUNNING','allowed_seconds':allowed,
   'started_utc':datetime.now(timezone.utc).isoformat(),'pid':None,
   'registration_sha256':sha(p),'unreconciled_reservation_consumes_full_allowed_seconds':True}
  d.setdefault('compute_runs',[]).append(entry);save(ledger,d)
  logs=ROOT/'supervisor_logs'/cycle;logs.mkdir(parents=True,exist_ok=False)
  env=dict(os.environ);env.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',HF_HOME=str(ROOT/'local_hf_cache'))
  for key in list(env):
   if key.endswith(('API_KEY','ACCESS_TOKEN','SECRET_KEY')):env.pop(key,None)
  try:
   if STOP_SIGNAL is not None:raise InterruptedError('supervisor signal before spawn')
   with (logs/'stdout.log').open('x') as stdout,(logs/'stderr.log').open('x') as stderr:
    go_read,go_write=os.pipe()
    proc=subprocess.Popen([str(ROOT.parents[1]/'.venv-model-comparison/bin/python'),
      str(ROOT/'child_bootstrap.py'),'--driver',str(driver),'--go-fd',str(go_read),
      '--parent',str(os.getpid()),'--stop-at',str(hard_stop)],
      cwd=ROOT.parents[1],env=env,stdout=stdout,stderr=stderr,start_new_session=True,pass_fds=(go_read,))
    os.close(go_read);go_read=None
    pid=proc.pid;d=json.loads(ledger.read_text());row=next(r for r in d['compute_runs'] if r['cycle']==cycle);row['pid']=pid;save(ledger,d)
    watchdog=subprocess.Popen([str(ROOT.parents[1]/'.venv-model-comparison/bin/python'),
     str(ROOT/'compute_watchdog_v4.py'),'--child',str(pid),'--parent',str(os.getpid()),
     '--stop-at',str(hard_stop),'--stop-file',str(logs/'watchdog.stop'),
     '--result',str(logs/'watchdog_result.json'),'--ready-file',str(logs/'watchdog.ready')],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    with (ROOT/'budget.lock').open('a+') as budget_lock:
     fcntl.flock(budget_lock,fcntl.LOCK_EX)
     d=json.loads(ledger.read_text());row=next(r for r in d['compute_runs'] if r['cycle']==cycle)
     row['watchdog_pid']=watchdog.pid;save(ledger,d)
    ready_deadline=min(hard_stop,time.monotonic()+5)
    while not (logs/'watchdog.ready').exists():
     if STOP_SIGNAL is not None or watchdog.poll() is not None or proc.poll() is not None or time.monotonic()>=ready_deadline:raise RuntimeError('startup barrier/watchdog not ready; no science released')
     time.sleep(.05)
    if STOP_SIGNAL is not None or watchdog.poll() is not None or time.monotonic()>=hard_stop:raise RuntimeError('startup cancelled')
    os.write(go_write,b'RUN\n');os.close(go_write);go_write=None
    try:
     while True:
      if STOP_SIGNAL is not None:raise InterruptedError('supervisor termination signal')
      left=hard_stop-time.monotonic()
      if left<=0:raise subprocess.TimeoutExpired(str(driver),allowed)
      try:returncode=proc.wait(timeout=min(1.,left));break
      except subprocess.TimeoutExpired:continue
    except subprocess.TimeoutExpired:
     reason='HARD_COMPUTE_TIME_LIMIT';os.killpg(pid,signal.SIGTERM)
     try:proc.wait(timeout=3)
     except subprocess.TimeoutExpired:os.killpg(pid,signal.SIGKILL);proc.wait(timeout=2)
     returncode=proc.returncode
    status='COMPLETED' if returncode==0 else 'FAILED'
    if returncode and reason is None:reason='DRIVER_EXIT_NONZERO'
  except BaseException as error:
   reason=type(error).__name__
   if pid is not None and proc.poll() is None:
    os.killpg(pid,signal.SIGKILL);proc.wait(timeout=2)
   raise
  finally:
   for descriptor in [go_read,go_write]:
    if descriptor is not None:os.close(descriptor)
   if watchdog is not None:
    (logs/'watchdog.stop').touch()
    try:watchdog.wait(timeout=2)
    except subprocess.TimeoutExpired:watchdog.kill();watchdog.wait(timeout=2)
   # Child is stopped before reconciling. Count every reserved invocation, including interrupted ones.
   seconds=time.monotonic()-started;d=json.loads(ledger.read_text())
   row=next(r for r in d['compute_runs'] if r['cycle']==cycle);row.update(status=status,elapsed_seconds=seconds,
     ended_utc=datetime.now(timezone.utc).isoformat(),returncode=returncode,reason=reason)
   d.setdefault('cycle_seconds',{})[cycle]=max(seconds,d.get('cycle_seconds',{}).get(cycle,0))
   d['actual_counts']['science_seconds']=sum(d['cycle_seconds'].values())
   for c in d['calls']:
    if c['cycle']==cycle and c['status']=='RESERVED':c.update(status='FAILED',reason='supervised child stopped before completing reservation')
   d['status']='RECONCILED_SCIENCE_RUN';save(ledger,d)
   legacy=out/'execution_ledger.json'
   if legacy.exists():
    ld=json.loads(legacy.read_text())
    for c in ld['calls']:
     if c['status']=='RESERVED':c.update(status='FAILED',reason='supervised child stopped')
    save(legacy,ld)
   save(logs/'supervisor_completion.json',row)
   if status!='COMPLETED' and out.exists():save(out/'supervisor_failure.json',row)
 print(json.dumps({'status':status,'cycle':cycle,'returncode':returncode,'science_seconds':seconds,'reason':reason}))
if __name__=='__main__':main()
