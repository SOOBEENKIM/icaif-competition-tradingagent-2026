"""Frozen mean-corrected Diffolio; only allocation/exposure rules change."""
import numpy as np
from scipy.optimize import minimize
from .allocators_gradient import gop, objective, validate

POLICY_MODELS={'STOCK_ONLY','BINARY','SCALED'}

def base_target(samples,old):
    w,detail=gop(samples,old)
    if w is None:return None,dict(detail,solver_failed=True,action='OPTIMIZER_FAILED_HOLD')
    base=np.minimum(.25*w+.75*old,.3);uniform=np.full(30,base.sum()/30)
    hold=np.log1p(samples@old).mean()
    def gain(rho):
        v=(1-rho)*base+rho*uniform
        gross=1+samples@v-.001*np.abs(v-old).sum()
        return (float(np.log(gross).mean()-hold) if gross.min()>0 else -1e30),v
    g0,_=gain(0.)
    detail.update(expected_gain_base_true_L1=g0,partial_target_fraction=.25)
    if g0<=0:return None,dict(detail,action='NONPOSITIVE_BASE_GAIN_HOLD')
    g50,v50=gain(.5)
    if g50>=.5*g0:rho=.5;out=v50
    else:
        lo,hi=0.,.5
        for _ in range(32):
            mid=(lo+hi)/2
            if gain(mid)[0]>=.5*g0:lo=mid
            else:hi=mid
        rho=lo;_,out=gain(rho)
    detail.update(action='TARGET_WEIGHTS',adaptive_diversification_fraction=float(rho))
    return out,detail

def capped_simplex(v,total=1.):
    """Projection only for the explicitly full-stock benchmark, not model repair."""
    lo,hi=float(v.min()-.3),float(v.max())
    for _ in range(70):
        mid=(lo+hi)/2
        if np.clip(v-mid,0,.3).sum()>total:lo=mid
        else:hi=mid
    return np.clip(v-(lo+hi)/2,0,.3)

def stock_only(samples,old):
    initial=capped_simplex(old) if old.sum()>1e-8 else np.full(30,1/30)
    fit=minimize(lambda w:objective(w,samples,old),initial,jac=True,method='SLSQP',
        bounds=[(0,.3)]*30,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(30)}],
        options={'maxiter':500,'ftol':1e-11})
    if not fit.success:return None,{'action':'OPTIMIZER_FAILED_HOLD','solver_failed':True,'message':fit.message}
    proposed=fit.x if old.sum()<1e-8 else capped_simplex(.25*fit.x+.75*old)
    # Same maximum 50% diversification and gain retention as the existing rule.
    hold=np.log1p(samples@old).mean()
    def gain(rho):
        w=(1-rho)*proposed+rho*np.full(30,1/30)
        return float(np.log1p(samples@w-.001*np.abs(w-old).sum()).mean()-hold),w
    g0,_=gain(0.)
    if old.sum()>1-1e-8 and g0<=0:
        return None,{'action':'NONPOSITIVE_FULL_STOCK_GAIN_HOLD','expected_gain':g0}
    # Initial full investment is compulsory in this diagnostic benchmark.
    rho=0.
    if g0>0:
        if gain(.5)[0]>=.5*g0:rho=.5
        else:
            lo,hi=0.,.5
            for _ in range(32):
                mid=(lo+hi)/2
                if gain(mid)[0]>=.5*g0:lo=mid
                else:hi=mid
            rho=lo
    _,out=gain(rho)
    return validate(out),{'action':'FULL_STOCK_TARGET','stock_exposure_constraint':1.,'rho':rho,'initial_compulsory_investment':bool(old.sum()<1e-8)}

def risk_target(kind,samples,old,signal):
    if kind=='STOCK_ONLY':return stock_only(samples,old)
    cap=float(signal['binary_cap'] if kind=='BINARY' else signal['scaled_cap'])
    if cap==0:
        return np.zeros(30),{'action':'RISK_CASH_TARGET','risk_cap':0.,'forced_de_risk':bool(old.sum()>1e-8),'signal':signal,'base_optimizer_skipped_for_cash':True}
    proposed,detail=base_target(samples,old)
    desired=old.copy() if proposed is None else proposed
    detail.update(risk_cap=cap,signal=signal,forced_de_risk=False,base_was_hold=proposed is None)
    if desired.sum()>cap+1e-10:
        desired=desired*(cap/desired.sum());detail['action']='RISK_REDUCTION_TARGET';detail['forced_de_risk']=True
        detail['risk_constraint_overrides_profit_only_hold']=True
        return validate(desired),detail
    return proposed,detail
