"""Convex perspective utility with exact post-fee NAV and weight caps.

x is the new dollar position divided by pre-trade NAV, t is absolute traded
dollars divided by pre-trade NAV, and z=1-fee*sum(t) is post-trade NAV.
The objective includes the actual fee once. t tightness is checked afterwards.
"""
import numpy as np
from scipy.optimize import minimize
from base_optimizer import constrained

def optimize_exact(mu,cov,current,risk,budget=1.,fee=.001):
 mu=np.asarray(mu,float);current=np.asarray(current,float);cov=np.asarray(cov,float);cov=(cov+cov.T)/2
 if mu.shape!=(30,) or current.shape!=(30,) or cov.shape!=(30,30) or not all(np.isfinite(v).all() for v in (mu,current,cov)):raise ValueError('Invalid optimizer inputs')
 if np.linalg.eigvalsh(cov).min() < -1e-10 or risk<0 or not 0<=budget<=1 or not 0<=fee<.01:raise ValueError('Invalid risk/fee/covariance')
 I=np.eye(30);A=np.block([[I,I],[-I,I]]);off=np.r_[-current,current]
 # Initial position is all cash: feasible even if market drift exceeds a cap.
 initial=np.r_[np.zeros(30),current]
 def fun(v):
  x,t=v[:30],v[30:];z=1-fee*t.sum();q=x@cov@x
  return float(-z-mu@x+.5*risk*q/z)
 def grad(v):
  x,t=v[:30],v[30:];z=1-fee*t.sum();q=x@cov@x
  return np.r_[-mu+risk*cov@x/z,np.full(30,fee*(1+.5*risk*q/z**2))]
 capjac=np.c_[-I,np.full((30,30),-.3*fee)]
 budgetjac=np.r_[-np.ones(30),np.full(30,-budget*fee)]
 fit=minimize(fun,initial,jac=grad,method='SLSQP',bounds=[(0,1)]*30+[(0,1)]*30,constraints=[dict(type='ineq',fun=lambda v:A@v+off,jac=lambda v:A),dict(type='ineq',fun=lambda v:.3*(1-fee*v[30:].sum())-v[:30],jac=lambda v:capjac),dict(type='ineq',fun=lambda v:budget*(1-fee*v[30:].sum())-v[:30].sum(),jac=lambda v:budgetjac)],options=dict(maxiter=200,ftol=1e-11))
 if not fit.success:raise RuntimeError('Exact fee solver: '+fit.message)
 x=fit.x[:30];gross=float(abs(x-current).sum());post=1-fee*gross
 if abs(gross-fit.x[30:].sum())>1e-6:raise RuntimeError('Trade epigraph is not tight')
 w=constrained(x/post)
 # Reconcile rounded target with exact execution convention before the gate.
 lo,hi=0.,1.
 for _ in range(60):
  z=(lo+hi)/2
  if z+fee*abs(w*z-current).sum()>1:hi=z
  else:lo=z
 post=(lo+hi)/2;gross=float(abs(w*post-current).sum())
 gain=post*(1+mu@w-.5*risk*(w@cov@w))-(1+mu@current-.5*risk*(current@cov@current))
 return w if gain>1e-9 else None,dict(net_utility_gain=float(gain),estimated_fee_fraction=fee*gross,estimated_traded_fraction=gross,solver_iterations=int(fit.nit),exact_postfee_perspective_objective=True,HOLD_reason='no_estimated_net_gain' if gain<=1e-9 else None)
