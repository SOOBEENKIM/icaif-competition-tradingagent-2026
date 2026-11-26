from pathlib import Path
import json, hashlib, time, datetime, fcntl
H = Path(__file__).resolve().parent
R = Path('/Users/soobeenkim/Projects/ICAIF2026')
OLD = R / 'experiments/diffolio_development_v2_20261005'
BASELINES = R / 'experiments/research_diffolio_stable_v1_20261005'
def now(): return datetime.datetime.now(datetime.timezone.utc)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def read(name): return json.loads((H/name).read_text())
def write(name, value):
    p = H/name; p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
class Budget:
    def use(self,kind,n=1,identity=None):
        self.check_time()
        with (H/'budget.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            d=read('execution_ledger.json'); cap=read('preregistration.json')['limits'][kind]
            if d['actual'][kind]+n>cap: raise RuntimeError('Execution cap: '+kind)
            d['actual'][kind]+=n
            d['events'].append({'kind':kind,'count':n,'identity':identity,'utc':now().isoformat()})
            write('execution_ledger.json',d)
    def check_time(self,**kwargs):
        r=read('preregistration.json')
        left=r['limits']['wall_seconds']-(now()-datetime.datetime.fromisoformat(r['started_utc'])).total_seconds()
        if left<0: raise TimeoutError('Registered wall limit')
        return left
    def duration(self,kind,seconds,identity):
        with (H/'budget.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            d=read('execution_ledger.json');d['events'].append({'kind':kind,'seconds':seconds,'identity':identity});write('execution_ledger.json',d)
class Heavy:
    def __enter__(self):
        self.f=(H/'heavy.lock').open('a');fcntl.flock(self.f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def __exit__(self,*args): self.f.close()
