from pathlib import Path
import shutil,json,zipfile,hashlib
R=Path.cwd();O=R/'outputs/ICAIF2026_모의대회';A=O/'agent';S=O/'selected_agent';S.mkdir(exist_ok=True)
code=(A/'policy.py').read_text();start=code.index('def optimize(');end=code.index('\ndef lw_samples',start)
validate=(A/'diffolio_policy/validation.py').read_text();validate=validate[validate.index('def constrained'):]
head='''from pathlib import Path
import json,numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
'''
body='''
class Agent:
    def __init__(self,name):
        if name not in ['cash','equal31_buy_hold','training_prior_risk_1_budget95','training_prior_risk_1','training_prior_risk_3']:raise ValueError('Unknown policy')
        self.name=name;self.first=True;self.peak=1e6;self.cache={}
        p=json.loads((ROOT/'prior.json').read_text());self.mu=np.asarray(p['mean']);self.cov=np.asarray(p['covariance']);self.risk=3. if name.endswith('_3') else 1.;self.budget=.95 if name.endswith('budget95') else 1.
    def decide(self,obs):
        prices=np.asarray(obs['known_prices'],float);q=np.asarray(obs['shares'],float);cash=float(obs['cash'])
        if prices.shape!=(30,) or q.shape!=(30,) or not np.isfinite(prices).all() or prices.min()<=0 or q.min()<0 or cash<0:raise ValueError('Invalid observation')
        nav=float(cash+q@prices);current=q*prices/nav;self.peak=max(self.peak,nav);detail={}
        if self.name=='cash':w=None
        elif self.name=='equal31_buy_hold':w=np.full(30,1/31) if self.first else None
        else:w,detail=optimize(self.mu,self.cov,current,self.risk,self.budget)
        self.first=False
        if w is not None:w=constrained(w)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
'''
(S/'policy.py').write_text(head+validate+'\n'+code[start:end]+body)
for n in ['live.py','account_adapter.py','prior.json','profile99-production.json','competition.json','universe.json','schedule.json']:
 t=(A/n).read_text()
 if n=='live.py':t=t.replace('import numpy as np,httpx,torch','import numpy as np,httpx').replace(';torch.set_num_threads(4);agent=Agent(args.policy)',';agent=Agent(args.policy)')
 (S/n).write_text(t)
for n in ['kit','schemas']:shutil.copytree(A/n,S/n,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
(S/'requirements.txt').write_text('numpy\npandas\nscipy\nhttpx\njsonschema\n')
(S/'RUNBOOK_KO.txt').write_text((O/'실행안내.txt').read_text().replace('/agent"','/selected_agent"')+'\n이 selected_agent 패키지는 우세 통계 전략의 런타임만 포함합니다. DeepAries·Diffolio 체크포인트나 소스는 포함하지 않습니다. 실제 업로드는 아직 수행하지 않았습니다.\n')
seal={str(p.relative_to(S)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in str(p) and p.name!='SHA256.json'}
(S/'SHA256.json').write_text(json.dumps(seal,indent=2)+'\n')
with zipfile.ZipFile(O/'우세후보_통계_agent.zip','w',zipfile.ZIP_DEFLATED) as arc:
 for p in sorted(S.rglob('*')):
  if p.is_file() and '__pycache__' not in str(p):arc.write(p,str(p.relative_to(O)))
print('CLEAN_SELECTED_PACKAGE',len(seal),'files')
