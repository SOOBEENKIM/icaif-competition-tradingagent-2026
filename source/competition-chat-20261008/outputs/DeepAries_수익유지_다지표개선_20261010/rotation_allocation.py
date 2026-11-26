"""Charge uncertainty for selling one stock to buy another, not net exposure.

The absolute net-flow term is handled as two separate convex subproblems.
This avoids a nonconvex local optimization of abs(sum(weight-current)).
Actual account fees remain0.001; the premium is a strategy robustness penalty.
"""
import numpy as np
from scipy.optimize import minimize
from base_optimizer import constrained

def optimize_rotation(mu,cov,current,risk,premium,budget=.95):
 cov=(cov+cov.T)/2;I=np.eye(30);A=np.block([[I,I],[-I,I]]);off=np.r_[-current,current];initial=np.clip(current,0,.3)
 if initial.sum()>budget:initial*=budget/initial.sum()
 proposals=[]
 for sign in [-1,1]:
  cost=.001+premium/2
  def fun(v):
   w=v[:30];return float(-mu@w+.5*risk*(w@cov@w)+cost*v[30:].sum()-premium/2*sign*(w-current).sum())
  def grad(v):return np.r_[-mu+risk*cov@v[:30]-premium/2*sign,np.full(30,cost)]
  if current.sum()<1e-12 and sign==-1:
   from types import SimpleNamespace
   fit=SimpleNamespace(x=np.zeros(60),nit=0,success=True)
  elif current.sum()>budget+1e-12 and sign==1:
   continue
  else:
   fit=minimize(lambda v:100*fun(v),np.r_[initial,abs(initial-current)],jac=lambda v:100*grad(v),method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,constraints=[dict(type='ineq',fun=lambda v:A@v+off,jac=lambda v:A),dict(type='ineq',fun=lambda v:budget-v[:30].sum(),jac=lambda v:np.r_[-np.ones(30),np.zeros(30)]),dict(type='ineq',fun=lambda v:sign*(v[:30]-current).sum(),jac=lambda v:np.r_[np.full(30,sign),np.zeros(30)])],options=dict(maxiter=300,ftol=1e-10))
  if not fit.success:raise RuntimeError('Rotation solver: '+fit.message)
  w=constrained(fit.x[:30]);lo,hi=0.,1.
  for _ in range(60):
   post=(lo+hi)/2
   if post+.001*abs(w*post-current).sum()>1:hi=post
   else:lo=post
  post=(lo+hi)/2;delta=w*post-current;gross=float(abs(delta).sum());rotation=max(0.,(gross-abs(float(delta.sum())))/2)
  gain=post*(1+mu@w-.5*risk*(w@cov@w))-(1+mu@current-.5*risk*(current@cov@current))-premium*rotation
  proposals.append((gain,w,dict(net_utility_gain=float(gain),estimated_fee_fraction=.001*gross,estimated_traded_fraction=gross,estimated_rotated_fraction=rotation,rotation_uncertainty_premium=premium,solver_iterations=int(fit.nit))))
 gain,w,detail=max(proposals,key=lambda r:r[0]);detail['HOLD_reason']='no_estimated_net_gain' if gain<=1e-9 else None
 return w if gain>1e-9 else None,detail
