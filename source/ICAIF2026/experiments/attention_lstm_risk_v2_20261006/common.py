from pathlib import Path
import json,hashlib,datetime,fcntl
H=Path(__file__).resolve().parent
R=Path('/Users/soobeenkim/Projects/ICAIF2026')
PARENT=R/'experiments/diffolio_development_v3_20261005'
ADAPT=PARENT/'adaptive_policy_v1'
V4=R/'experiments/diffolio_bias_v4_20261005'
V5=R/'experiments/diffolio_risk_v5_20261005'
def now():return datetime.datetime.now(datetime.timezone.utc)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(n):return json.loads((H/n).read_text())
def write(n,v):
    p=H/n;p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
class Budget:
    def __init__(self):self.reg=read('preregistration.json')
    def check_time(self,**kw):
        left=self.reg['limits']['wall_seconds']-(now()-datetime.datetime.fromisoformat(self.reg['started_utc'])).total_seconds()
        if left<0:raise TimeoutError('Registered cycle wall cap')
        return left
    def use(self,kind,n=1,identity=None):
        self.check_time()
        with (H/'budget.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX);d=read('execution_ledger.json');assert d['actual'][kind]+n<=self.reg['limits'][kind]
            d['actual'][kind]+=n;d['events'].append({'kind':kind,'count':n,'identity':identity,'utc':now().isoformat()});write('execution_ledger.json',d)
    def duration(self,kind,seconds,identity):
        with (H/'budget.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX);d=read('execution_ledger.json');d['events'].append({'kind':kind,'seconds':seconds,'identity':identity});write('execution_ledger.json',d)
