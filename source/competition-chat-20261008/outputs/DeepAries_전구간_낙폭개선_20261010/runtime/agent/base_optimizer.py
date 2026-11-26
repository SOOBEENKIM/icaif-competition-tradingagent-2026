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

def optimize(mu,cov,current,risk,budget=1.,uncertainty_margin=0.):
    if not np.isfinite(uncertainty_margin) or uncertainty_margin<0:raise ValueError('Invalid uncertainty margin')
    cost=.001+uncertainty_margin
    cov=(cov+cov.T)/2
    if np.linalg.eigvalsh(cov).min() < -1e-10:raise ValueError('Non-PSD covariance')
    initial=np.clip(current,0,.3)
    if initial.sum()>1:initial/=initial.sum()
    I=np.eye(30);A=np.block([[I,I],[-I,I]]);offset=np.r_[-current,current]
    f=lambda x:float(-mu@x[:30]+.5*risk*(x[:30]@cov@x[:30])+cost*x[30:].sum())
    g=lambda x:np.r_[-mu+risk*cov@x[:30],np.full(30,cost)]
    fit=minimize(f,np.r_[initial,abs(initial-current)],jac=g,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,
        constraints=[dict(type='ineq',fun=lambda x:A@x+offset,jac=lambda x:A),dict(type='ineq',fun=lambda x:budget-x[:30].sum(),jac=lambda x:np.r_[-np.ones(30),np.zeros(30)])],options=dict(maxiter=120,ftol=1e-10))
    if not fit.success:raise RuntimeError('Allocation solver: '+str(fit.message))
    w=constrained(fit.x[:30]);proposed=float(mu@w-.5*risk*(w@cov@w)-cost*abs(w-current).sum());hold=float(mu@current-.5*risk*(current@cov@current))
    # Re-evaluate the proposed target using the same post-fee NAV equation as
    # the account simulator. The SLSQP solution is a first-order proposal only.
    lo,hi=0.,1.
    for _ in range(60):
        post=(lo+hi)/2
        if post+.001*abs(w*post-current).sum()>1:hi=post
        else:lo=post
    post=(lo+hi)/2;gross=float(abs(w*post-current).sum());fee=.001*gross
    exact=post*(1+float(mu@w)-.5*risk*float(w@cov@w))-(1+hold)-uncertainty_margin*gross
    gain=exact
    return w if gain>1e-9 else None,dict(net_utility_gain=gain,approximate_net_utility_gain=proposed-hold,solver_iterations=int(fit.nit),estimated_fee_fraction=fee,estimated_traded_fraction=gross,uncertainty_margin=uncertainty_margin,HOLD_reason='no_estimated_net_gain' if gain<=1e-9 else None)
