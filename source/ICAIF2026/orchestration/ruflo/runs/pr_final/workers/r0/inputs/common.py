from pathlib import Path
import os,sys,json,hashlib,time,datetime,fcntl,platform
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROTOTYPE=Path('/Users/soobeenkim/Documents/Codex/2026-10-02/codex-thread-01a0f7fc-406d-7d13-9040/outputs/ICAIF2026_local_ppo_qwen3_20261004')
sys.path.insert(0,str(PROTOTYPE/'deps'))
os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(HERE/'matplotlib_cache'),HF_HUB_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TOKENIZERS_PARALLELISM='false')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n');t.replace(p)
CAPS={'fits':24,'accounts':128,'forwards':20000,'qwen':480,'workers':16,'seconds':21600}
FINAL={'fits':10,'accounts':24,'forwards':5000,'qwen':330,'workers':2,'seconds':5400}
class Budget:
 def __init__(self,phase='development',cycle='setup'):
  assert phase in ['development','final'];self.phase=phase;self.cycle=cycle
 def _update(self,kind,n,status='RESERVED'):
  if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime(2026,10,7,9,tzinfo=datetime.timezone.utc):raise RuntimeError('DEADLINE_EXHAUSTED')
  assert n>=0 and kind in CAPS
  with (HERE/'budget.lock').open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX)
   p=HERE/'execution_ledger.json';d=json.loads(p.read_text()) if p.exists() else {'caps':CAPS,'final_reserved':FINAL,'used':dict.fromkeys(CAPS,0),'development_used':dict.fromkeys(CAPS,0),'events':[],'cycles':{}}
   assert d['used'][kind]+n<=CAPS[kind],f'BUDGET_EXHAUSTED {kind}'
   if self.phase=='development':assert d['development_used'][kind]+n<=CAPS[kind]-FINAL[kind],f'FINAL_RESERVE_PROTECTED {kind}'
   c=d['cycles'].setdefault(self.cycle,dict.fromkeys(CAPS,0))
   cyc={'fits':6,'accounts':32,'seconds':5400}
   if kind in cyc:assert c[kind]+n<=cyc[kind],f'CYCLE_BUDGET_EXHAUSTED {kind}'
   if kind=='forwards':
    pending=d.setdefault('forward_reservations',{});left=pending.get(self.cycle,0);assert left>=n,'FORWARD_NOT_PREREGISTERED';pending[self.cycle]=left-n
   d['used'][kind]+=n;c[kind]+=n
   if self.phase=='development':d['development_used'][kind]+=n
   # Forward events are bounded aggregated counters, not 20000 verbose rows.
   if kind!='forwards':d['events'].append({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':self.phase,'cycle':self.cycle,'kind':kind,'n':n,'status':status})
   dump(p,d)
 def use(self,kind,n=1):return self._update(kind,n)
 def record_compute(self,elapsed):return self._update('seconds',float(elapsed),'COMPUTE_SETTLED')
 def reserve_compute(self,seconds):
  self._update('seconds',float(seconds),'COMPUTE_RESERVED');return time.monotonic(),seconds
 def settle_compute(self,reservation):
  start,sec=reservation;elapsed=time.monotonic()-start
  with (HERE/'budget.lock').open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);p=HERE/'execution_ledger.json';d=json.loads(p.read_text());adjust=elapsed-sec
   assert elapsed<=sec+10,'COMPUTE_TIMEOUT_OVERRUN';d['used']['seconds']+=adjust;d['cycles'][self.cycle]['seconds']+=adjust
   if self.phase=='development':d['development_used']['seconds']+=adjust
   d['events'].append({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':self.phase,'cycle':self.cycle,'kind':'seconds','n':elapsed,'status':'COMPUTE_SETTLED','reserved':sec});dump(p,d)
  return elapsed

 def reserve_forwards(self,n):
  with (HERE/'budget.lock').open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);p=HERE/'execution_ledger.json';d=json.loads(p.read_text());pending=d.setdefault('forward_reservations',{});assert self.cycle not in pending,'schedule already registered';assert d['used']['forwards']+sum(pending.values())+n<=CAPS['forwards']
   if self.phase=='development':assert d['development_used']['forwards']+sum(pending.values())+n<=CAPS['forwards']-FINAL['forwards']
   pending[self.cycle]=int(n);d['final_reserved']=FINAL;dump(p,d)
  dump(HERE/'cycles'/self.cycle/'forward_schedule.json',{'count':n,'phase':self.phase,'final_forward_floor':5000,'registered_before_policy_forward':True})

 def extend_forwards(self,n):
  with (HERE/'budget.lock').open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);p=HERE/'execution_ledger.json';d=json.loads(p.read_text());pending=d.setdefault('forward_reservations',{});assert self.cycle in pending;assert d['used']['forwards']+sum(pending.values())+n<=CAPS['forwards']
   if self.phase=='development':assert d['development_used']['forwards']+sum(pending.values())+n<=CAPS['forwards']-FINAL['forwards']
   pending[self.cycle]+=int(n);dump(p,d)
