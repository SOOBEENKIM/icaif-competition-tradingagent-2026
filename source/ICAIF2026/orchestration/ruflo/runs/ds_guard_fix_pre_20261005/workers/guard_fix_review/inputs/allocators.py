import numpy as np
from scipy.optimize import minimize

def validate(w):
 if w.shape!=(30,) or not np.isfinite(w).all() or w.min() < -1e-10 or w.max()>.3+1e-10 or w.sum()>1+1e-10:raise ValueError('Invalidconstrainedweights')
 return np.maximum(w,0)
def gop(samples,old):
 if not np.isfinite(samples).all() or (samples<=-1).any():return None,{'failure':'invalidreturn sample','invalid_fraction':float((samples<=-1).mean())}
 # smoothL1 approximatesactualfee penalty, realizedfee engine remains exact.
 def loss(w):
  cost=.001*np.sqrt((w-old)**2+1e-12).sum();gross=1+samples@w-cost
  return -np.log(gross).mean() if gross.min()>0 else 1e6
 fit=minimize(loss,np.minimum(old,.3),method='SLSQP',bounds=[(0,.3)]*30,constraints=[{'type':'ineq','fun':lambda w:1-w.sum()}],options={'maxiter':200,'ftol':1e-11})
 if not fit.success:return None,{'failure':'GOPsolver','message':fit.message}
 return validate(fit.x),{'objective':float(fit.fun),'status':'SOLVED'}
def shrink(cov):
 return .9*cov+.1*np.diag(np.diag(cov))+np.eye(30)*max(1e-10,float(np.trace(cov)/30)*1e-6)
def bl(paths,history):
 if not np.isfinite(paths).all() or np.abs(paths.sum(axis=1)).max()>50:return None,{'failure':'invalidpath'}
 view=np.expm1(paths.sum(axis=1));vm=view.mean(axis=0);vc=shrink(np.cov(view.T,ddof=1));hr=np.maximum(history,-.999999);prior=np.asarray([np.prod(1+hr[i:i+20],axis=0)-1 for i in range(len(hr)-19)]);pc=shrink(np.cov(prior.T,ddof=1));pm=pc@np.full(30,1/30);phi=np.linalg.inv(pc);omega=np.linalg.inv(vc);postcov=np.linalg.inv(phi+omega);mu=postcov@(phi@pm+omega@vm)
 if mu.max()<=0:return np.zeros(30),{'status':'CASH_ALL_NEGATIVE','view_mean':vm.tolist(),'posterior_mean':mu.tolist()}
 def loss(w):return -float(w@mu)/np.sqrt(max(1e-18,float(w@postcov@w)))
 fit=minimize(loss,np.full(30,1/30),method='SLSQP',bounds=[(0,.3)]*30,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],options={'maxiter':250,'ftol':1e-10})
 if not fit.success:return None,{'failure':'BLsolver','message':fit.message}
 return validate(fit.x),{'status':'SOLVED','view_mean':vm.tolist(),'view_covariance':vc.tolist(),'posterior_mean':mu.tolist(),'posterior_covariance':postcov.tolist(),'prior_horizon':'past120 daily ->101overlapping20day simple cumulative','gate_no_profitability':True}
