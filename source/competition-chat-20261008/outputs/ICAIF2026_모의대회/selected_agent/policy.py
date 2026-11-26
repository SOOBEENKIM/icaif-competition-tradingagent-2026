from pathlib import Path
import json,numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
def constrained(w):
 w=np.asarray(w,float)
 if w.shape!=(30,) or not np.isfinite(w).all() or w.min()<-1e-10 or w.max()>.3+1e-10 or w.sum()>1+1e-10:raise ValueError('Invalidconstrainedweights')
 # SLSQP floating tolerances only; never repair material violations.
 out=np.floor(np.clip(w,0,.3)*1e12)/1e12
 # Remove only the already accepted SLSQP roundoff excess, in decimal ticks.
 # This leaves every previously schema-valid target unchanged; material errors
 # still fail above. It never clips model samples or changes a financial gate.
 total=sum(out.tolist())
 if total>1+1e-14:
  k=int(np.argmax(out));ticks=int(np.ceil((total-1)*1e12))+1
  assert ticks<=102, 'Materialweightrepairforbidden'
  out[k]=max(0.,out[k]-ticks/1e12)
 assert sum(out.tolist())<=1+1e-14
 return out

def optimize(mu,cov,current,risk,budget=1.):
    cov=(cov+cov.T)/2
    if np.linalg.eigvalsh(cov).min() < -1e-10:raise ValueError('Non-PSD covariance')
    initial=np.clip(current,0,.3)
    if initial.sum()>1:initial/=initial.sum()
    I=np.eye(30);A=np.block([[I,I],[-I,I]]);offset=np.r_[-current,current]
    f=lambda x:float(-mu@x[:30]+.5*risk*(x[:30]@cov@x[:30])+.001*x[30:].sum())
    g=lambda x:np.r_[-mu+risk*cov@x[:30],np.full(30,.001)]
    fit=minimize(f,np.r_[initial,abs(initial-current)],jac=g,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,
        constraints=[dict(type='ineq',fun=lambda x:A@x+offset,jac=lambda x:A),dict(type='ineq',fun=lambda x:budget-x[:30].sum(),jac=lambda x:np.r_[-np.ones(30),np.zeros(30)])],options=dict(maxiter=120,ftol=1e-10))
    if not fit.success:raise RuntimeError('Allocation solver: '+str(fit.message))
    w=constrained(fit.x[:30]);proposed=float(mu@w-.5*risk*(w@cov@w)-.001*abs(w-current).sum());hold=float(mu@current-.5*risk*(current@cov@current))
    gain=proposed-hold
    return w if gain>1e-9 else None,dict(net_utility_gain=gain,solver_iterations=int(fit.nit),HOLD_reason='no_estimated_net_gain' if gain<=1e-9 else None)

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
