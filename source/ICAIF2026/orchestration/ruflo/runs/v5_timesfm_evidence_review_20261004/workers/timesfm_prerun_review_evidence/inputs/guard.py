"""One persisted V5 budget. Reservations survive crashes/failures and are not replayed."""
import fcntl, hashlib, json, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'experiments/continuous_research_v4_20261003'))
from corrected_comparison import Guard as LegacyGuard
def save(path,value):
 temp=path.with_suffix(path.suffix+'.partial')
 with temp.open('w') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 temp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
class Budget:
 def __init__(self,cycle,limits):
  self.cycle=cycle;self.limits=limits;self.started=time.monotonic()
  self.contract=json.loads((ROOT/'budget_contract.json').read_text())
  self.deadline=datetime.fromisoformat(self.contract['deadline_utc'])
  self.global_file=ROOT/'science_ledger.json';self.elapsed_reported=0.
  runs=self._read().get('compute_runs',[])
  own=[r for r in runs if r['cycle']==cycle and r['status']=='RUNNING' and r.get('pid')==os.getpid()]
  if len(own)!=1:raise RuntimeError('registered supervisor reservation required before science')
  self.supervised_run=own[0]
  if any(c['status']=='RESERVED' for c in self._read()['calls']):
   raise RuntimeError('unresolved scientific reservations: reconcile before next cycle')
  self.legacy=LegacyGuard(ROOT/'cycles'/cycle,{'limits':{
   'candidate':min(limits.get('account',0),25),'fit':limits.get('fit',0),
   'prediction_origin':limits.get('forecast_origin',0),'trading_llm':limits.get('trading_llm',0)}})
 @contextmanager
 def lock(self):
  with (ROOT/'budget.lock').open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX)
   try:yield
   finally:fcntl.flock(f,fcntl.LOCK_UN)
 def _read(self):return json.loads(self.global_file.read_text())
 def _elapsed(self,d):
  elapsed=time.monotonic()-self.started
  previous=d.setdefault('cycle_seconds',{}).get(self.cycle,0.)
  increment=max(0.,elapsed-self.elapsed_reported)
  d['cycle_seconds'][self.cycle]=previous+increment
  self.elapsed_reported=elapsed
  d['actual_counts']['science_seconds']=sum(d['cycle_seconds'].values())
 def _check(self,d):
  wall=(datetime.now(timezone.utc)-datetime.fromisoformat(self.supervised_run['started_utc'])).total_seconds()
  if wall>=self.supervised_run['allowed_seconds']-5:raise RuntimeError('supervisor remaining compute cap')
  if datetime.now(timezone.utc)>=self.deadline:raise RuntimeError('V5 freeze deadline reached')
  if d['actual_counts']['science_seconds']>=self.contract['global']['science_seconds']:raise RuntimeError('V5 compute cap')
  if d.get('cycle_seconds',{}).get(self.cycle,0)>=self.limits['science_seconds']:raise RuntimeError('cycle compute cap')
 def time(self):
  self.legacy.time()
  with self.lock():
   d=self._read();self._elapsed(d);save(self.global_file,d);self._check(d)
 def reserve(self,kind,key):
  if kind not in ['account','fit','forecast_origin','trading_llm']:raise ValueError('unknown budget kind')
  full=self.cycle+'::'+key
  with self.lock():
   d=self._read();self._elapsed(d);save(self.global_file,d);self._check(d)
   if any(c['key']==full for c in d['calls']):raise RuntimeError('reservation exists: reconcile; no automatic replay')
   all_count=sum(c['kind']==kind for c in d['calls'])
   cycle_count=sum(c['kind']==kind and c['cycle']==self.cycle for c in d['calls'])
   if all_count>=self.contract['global'][kind] or cycle_count>=self.limits.get(kind,0):raise RuntimeError('budget cap '+kind)
   d['calls'].append({'key':full,'cycle':self.cycle,'kind':kind,'status':'RESERVED',
     'reserved_utc':datetime.now(timezone.utc).isoformat()})
   d['actual_counts'][kind]=all_count+1;d['status']='SCIENTIFIC_EXECUTION_RESERVED';save(self.global_file,d)
   legacy_kind={'account':'candidate','forecast_origin':'prediction_origin'}.get(kind,kind)
   self.legacy.reserve(legacy_kind,full)
  return full
 def finish(self,key,status='COMPLETED_VALIDATED'):
  if status not in ['COMPLETED_VALIDATED','FAILED']:raise ValueError('invalid final reservation status')
  with self.lock():
   d=self._read();self._elapsed(d)
   row=next(c for c in d['calls'] if c['key']==key)
   if row['status']!='RESERVED':raise RuntimeError('already finalized')
   self.legacy.finish(key,status)
   row.update(status=status,finished_utc=datetime.now(timezone.utc).isoformat());save(self.global_file,d)
 @contextmanager
 def compute(self):
  with (ROOT/'heavy_compute.lock').open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   try:yield
   finally:
    self.time();fcntl.flock(f,fcntl.LOCK_UN)
