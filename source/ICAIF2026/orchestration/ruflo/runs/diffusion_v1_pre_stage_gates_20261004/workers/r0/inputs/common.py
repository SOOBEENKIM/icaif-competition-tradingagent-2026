from pathlib import Path
import os,sys,json,hashlib,time,datetime,fcntl
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROTOTYPE=Path('/Users/soobeenkim/Documents/Codex/2026-10-02/codex-thread-01a0f7fc-406d-7d13-9040/outputs/ICAIF2026_local_ppo_qwen3_20261004')
LOW=PROTOTYPE.parent/'ICAIF2026_low_turnover_PPO_20261004'
OLD=ROOT/'experiments/ppo_recap_research_v2_20261004'
sys.path.insert(0,str(PROTOTYPE/'deps'))
os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(HERE/'matplotlib_cache'),HF_HUB_OFFLINE='1')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.partial');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n');t.replace(p)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
class Budget:
 def __init__(self,phase='development'):self.phase=phase
 def use(self,kind,n=1):
  if kind=='forwards':kind='origins'
  assert n>=0
  with (HERE/'budget.lock').open('a+') as f:
   fcntl.flock(f,fcntl.LOCK_EX);p=HERE/'execution_ledger.json';d=read(p)
   elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime(2026,10,4,12,12,tzinfo=datetime.timezone.utc)).total_seconds()
   assert elapsed<=d['caps']['science_seconds']-(3600 if self.phase=='development' else 0),'SCIENCE_RESERVE_OR_LIMIT'
   assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(d['deadline_utc']),'DEADLINE'
   reserve={'accounts':20,'origins':2600}.get(kind,0) if self.phase=='development' else 0
   assert d['used'][kind]+n<=d['caps'][kind]-reserve,'LIMIT '+kind
   d['used'][kind]+=n;d['science_upper_bound_seconds']=elapsed
   if kind!='origins' and n:d['events'].append({'utc':utc(),'kind':kind,'n':n,'phase':self.phase,'status':'ATTEMPT_COUNTED_BEFORE_EXECUTION'})
   dump(p,d)
 def sync(self):self.use('origins',0)
