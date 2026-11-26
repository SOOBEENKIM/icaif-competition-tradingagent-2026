"""Same GOP objective and constraints, with its exact derivative."""
import numpy as np
from scipy.optimize import minimize
from .allocators import validate, bl

def objective(w,samples,old):
    d=w-old;root=np.sqrt(d*d+1e-12);cost=.001*root.sum();gross=1+samples@w-cost
    if gross.min()<=0:return 1e6,np.zeros_like(w)
    cost_grad=.001*d/root
    return float(-np.log(gross).mean()),-((samples-cost_grad[None,:])/gross[:,None]).mean(axis=0)

def gop(samples,old):
    if not np.isfinite(samples).all() or (samples<=-1).any():return None,{'failure':'invalidreturn sample','invalid_fraction':float((samples<=-1).mean())}
    fit=minimize(lambda w:objective(w,samples,old),np.minimum(old,.3),jac=True,method='SLSQP',bounds=[(0,.3)]*30,constraints=[{'type':'ineq','fun':lambda w:1-w.sum(),'jac':lambda w:-np.ones(30)}],options={'maxiter':500,'ftol':1e-11})
    if not fit.success:return None,{'failure':'GOPsolver','message':fit.message,'iterations':int(fit.nit)}
    return validate(fit.x),{'objective':float(fit.fun),'status':'SOLVED','iterations':int(fit.nit),'gradient':'analytic','objective_and_fee_unchanged':True}
