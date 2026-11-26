"""Separate forecast-driven market exposure from stock-composition decisions."""
import numpy as np
from scipy.optimize import minimize
from base_optimizer import constrained
def project(v,mass):
 lo,hi=-2.,2.
 for _ in range(80):
  mid=(lo+hi)/2
  if np.clip(v-mid,0,.3).sum()>mass:lo=mid
  else:hi=mid
 return np.clip(v-(lo+hi)/2,0,.3)
def fixed_exposure(mu,cov,current,risk,mass,rotation_premium=0.):
 if not 0<=mass<=1+1e-12 or not 0<=rotation_premium<.1:raise ValueError('Invalid exposure/composition cost')
 cov=(cov+cov.T)/2
 if np.linalg.eigvalsh(cov).min() < -1e-10:raise ValueError('Non PSD covariance')
 if mass<1e-12:w=np.zeros(30);iterations=0
 else:
  initial=project(current,mass);I=np.eye(30);A=np.block([[I,I],[-I,I]]);off=np.r_[-current,current];cost=.001+rotation_premium/2
  f=lambda x:float(-mu@x[:30]+.5*risk*(x[:30]@cov@x[:30])+cost*x[30:].sum())
  g=lambda x:np.r_[-mu+risk*cov@x[:30],np.full(30,cost)]
  fit=minimize(f,np.r_[initial,abs(initial-current)],jac=g,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,constraints=[dict(type='ineq',fun=lambda x:A@x+off,jac=lambda x:A),dict(type='eq',fun=lambda x:x[:30].sum()-mass,jac=lambda x:np.r_[np.ones(30),np.zeros(30)])],options=dict(maxiter=160,ftol=1e-11))
  if not fit.success:raise RuntimeError('Composition solver: '+fit.message)
  w=constrained(fit.x[:30]);iterations=int(fit.nit)
 if abs(w.sum()-mass)>1e-8:raise ValueError('Exposure matching failed')
 lo,hi=0.,1.
 for _ in range(60):
  post=(lo+hi)/2
  if post+.001*abs(w*post-current).sum()>1:hi=post
  else:lo=post
 post=(lo+hi)/2;delta=w*post-current;gross=float(abs(delta).sum());rotation=max(0.,(gross-abs(float(delta.sum())))/2)
 utility=post*(1+mu@w-.5*risk*(w@cov@w))-(1+mu@current-.5*risk*(current@cov@current))-rotation_premium*rotation
 return w if utility>1e-9 else None,dict(net_utility_gain=float(utility),estimated_fee_fraction=.001*gross,estimated_traded_fraction=gross,estimated_rotated_fraction=rotation,rotation_uncertainty_premium=rotation_premium,exposure_target=float(mass),proposed_exposure=float(w.sum()),solver_iterations=iterations,HOLD_reason='no_estimated_net_gain' if utility<=1e-9 else None)
