from pathlib import Path
import datetime,json,hashlib,time,fcntl,os
H=Path(__file__).resolve().parent;R=H.parents[1]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
 return h.hexdigest()
def write(name,x):
 p=H/name;p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n');tmp.replace(p)
def now():return datetime.datetime.now(datetime.timezone.utc)
class Budget:
 def __init__(self):self.path=H/'budget_ledger.json';self.contract=json.loads((H/'budget_contract.json').read_text());self.limits=self.contract['limits']
 def use(self,kind,n=1,identity=None):
  with (H/'budget.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);x=json.loads(self.path.read_text());k={'forwards':'origins'}.get(kind,kind)
   if now()>=datetime.datetime.fromisoformat(self.contract['deadline_utc']):raise RuntimeError('CALENDAR_DEADLINE')
   wall=(now()-datetime.datetime.fromisoformat(self.contract['started_utc'])).total_seconds();charged=wall+sum(e.get('seconds',0) for e in x['events'])
   if charged>=self.limits['active_seconds']:raise RuntimeError('CONSERVATIVE_ACTIVE_TIME_CAP')
   reserved=x.get('reserved_ids',{});ids=reserved.get(k,[])
   protected=len(ids) if isinstance(ids,list) else int(ids)
   mandatory=identity in ids if isinstance(ids,list) else False
   if x['actual'][k]+n+protected-(n if mandatory else 0)>self.limits[k]:raise RuntimeError('PROTECTED_MANDATORY_RESERVATION_'+k)
   if mandatory:
    if isinstance(ids,list):ids.remove(identity)
    else:reserved[k]=max(0,int(ids)-n)
   if x['actual'][k]+n>self.limits[k]:raise RuntimeError('BUDGET_'+k)
   x['actual'][k]+=n;x['events'].append({'kind':k,'count':n,'identity':identity,'utc':now().isoformat()});x['actual']['active_seconds']=charged;write('budget_ledger.json',x)
 def check_time(self,verification=False,extra_seconds=0):
  x=json.loads(self.path.read_text());wall=(now()-datetime.datetime.fromisoformat(self.contract['started_utc'])).total_seconds();charged=wall+sum(e.get('seconds',0) for e in x['events'])+extra_seconds;reserve=0 if verification else x.get('reserved_ids',{}).get('verification_seconds',7200)
  if charged>=self.limits['active_seconds']-reserve-60:raise TimeoutError('ACTIVE_TIME_OR_VERIFICATION_RESERVE')
  if now()>=datetime.datetime.fromisoformat(self.contract['deadline_utc']):raise TimeoutError('CALENDAR_DEADLINE')
  return self.limits['active_seconds']-charged-reserve
 def duration(self,kind,seconds,identity):
  with (H/'budget.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);x=json.loads(self.path.read_text());x['events'].append({'kind':kind,'seconds':seconds,'identity':identity,'utc':now().isoformat()});write('budget_ledger.json',x)
class Heavy:
 def __enter__(self):
  self.f=(H/'heavy.lock').open('a');fcntl.flock(self.f,fcntl.LOCK_EX|fcntl.LOCK_NB);self.f.write(str(os.getpid())+'\n');self.f.flush();return self
 def __exit__(self,*a):fcntl.flock(self.f,fcntl.LOCK_UN);self.f.close()
