"""Risk-aware additional funding without reversing already acquired positions."""
import numpy as np
from scipy.optimize import minimize
from base_optimizer import constrained
def monotone_funding(mu,cov,current,risk,mass):
 lower=np.minimum(current,.3)
 if lower.sum()>mass+1e-8:raise ValueError('Funding cannot require deleveraging')
 initial=lower.copy();left=mass-lower.sum()
 for i in np.argsort(-mu):
  add=min(left,.3-initial[i]);initial[i]+=add;left-=add
  if left<1e-12:break
 f=lambda w:float(-mu@w+.5*risk*(w@cov@w))
 g=lambda w:-mu+risk*cov@w
 fit=minimize(f,initial,jac=g,method='SLSQP',bounds=list(zip(lower,np.full(30,.3))),constraints=[dict(type='eq',fun=lambda w:w.sum()-mass,jac=lambda w:np.ones(30))],options=dict(maxiter=200,ftol=1e-12))
 if not fit.success:raise RuntimeError(fit.message)
 w=constrained(fit.x);lo,hi=0.,1.
 for _ in range(60):
  mid=(lo+hi)/2
  if mid+.001*abs(w*mid-current).sum()>1:hi=mid
  else:lo=mid
 post=(lo+hi)/2;gross=float(abs(w*post-current).sum())
 gain=post*(1+mu@w-.25*(w@cov@w))-(1+mu@current-.25*(current@cov@current))
 return (w if gain>1e-9 else None),dict(net_utility_gain=float(gain),estimated_fee_fraction=.001*gross,estimated_traded_fraction=gross,funding_risk=risk,funding_mass=mass,solver_iterations=int(fit.nit))
