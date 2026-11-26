"""Stable fee solver and cash reserve: no forecast/seed/market-rule changes."""
import numpy as np
from scipy.optimize import minimize,LinearConstraint
from study import common
DIV,_=common.policies()
def VALIDATE(w):
    w=np.asarray(w,float)
    if w.shape!=(30,) or not np.isfinite(w).all() or w.min()<-1e-10 or w.max()>.3+1e-10 or w.sum()>1+1e-10:raise ValueError('Material weight error')
    # Only snap multiplication error around an exact serialized decimal tick.
    ticks=np.floor(np.clip(w,0,.3)*1e12+1e-4).astype(np.int64)
    excess=int(ticks.sum()-10**12)
    if excess>0:
        if excess>102:raise ValueError('Material sum error')
        ticks[np.argmax(ticks)]-=excess
    out=ticks.astype(float)/1e12
    assert out.min()>=0 and out.max()<=.3 and out.sum()<=1+1e-14
    return out
def exact_gop(S,old):
    if not np.isfinite(S).all() or (S<=-1).any():return None,{'failure':'invalid sample'}
    start=np.minimum(old,.3);start/=max(1,start.sum());x=np.r_[start,np.abs(start-old)]
    A=np.zeros((61,60));b=np.empty(61)
    for i in range(30):
        A[2*i,i]=1;A[2*i,30+i]=-1;b[2*i]=old[i]
        A[2*i+1,i]=-1;A[2*i+1,30+i]=-1;b[2*i+1]=-old[i]
    A[60,:30]=1;b[60]=1
    def objective(x):
        gross=1+S@x[:30]-.001*x[30:].sum()
        if gross.min()<=0:return 1e10,np.zeros(60)
        value=-100*np.log(gross).mean()
        grad=np.r_[-100*(S/gross[:,None]).mean(0),np.full(30,.1*np.mean(1/gross))]
        return float(value),grad
    f=minimize(objective,x,jac=True,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,
       constraints=[LinearConstraint(A,-np.inf,b)],options={'maxiter':500,'ftol':1e-9})
    d={'exact_L1_epigraph':True,'iterations':int(f.nit),'objective_positive_scale':100,'objective_financial_units':float(f.fun/100)}
    if not f.success or np.max(A@f.x-b)>1e-8:return None,dict(d,failure='GOPsolver',message=str(f.message))
    return VALIDATE(f.x[:30]),dict(d,status='SOLVED')
# Isolated loaded function namespaces; source files remain unchanged.
original=DIV.risk_target.__globals__['original_target'];base=original.__globals__['base_target']
DIV.risk_target.__globals__['validate']=VALIDATE
original.__globals__['validate']=VALIDATE
base.__globals__['gop']=exact_gop
def target(kind,S,old,signal,history=None,attention=None,known_nav=None):
    assert kind in ('FIXED','SLEEVE')
    if S is None or S.shape!=(100,30) or not np.isfinite(S).all() or (S<=-1).any():return None,{'action':'INVALID_FORECAST_HOLD'}
    if kind=='FIXED':
        w,d=DIV.risk_target('DIV',S,old,signal)
        return w,dict(d,numerical_fix=True,future_execution_price_used=False)
    if known_nav is None or known_nav<=0:raise ValueError('Need actual account marked at known past prices')
    reserve=500000.;active=known_nav-reserve
    if active<=0:return np.zeros(30),{'action':'ACTIVE_CAPITAL_EXHAUSTED_CASH','risk_reserve':reserve}
    fraction=active/known_nav;virtual_old=old/fraction
    if virtual_old.sum()>1+1e-10:
        w=VALIDATE(old*min(1.,fraction/max(old.sum(),1e-15)))
        return w,{'action':'RESERVE_BREACH_RISK_REPAIR','reserve':reserve,'future_execution_price_used':False}
    virtual_w,d=DIV.risk_target('DIV',S,virtual_old,signal)
    d=dict(d,numerical_fix=True,reserve=reserve,active_capital_known=active,known_nav=known_nav,
       active_book_exposure=float(virtual_old.sum()),future_execution_price_used=False,
       daily_total_weight_half_rebalance=False,scenario_returns_unchanged=True)
    if virtual_w is None:return None,d
    eta=1.
    for _ in range(40):eta=1-.001*np.abs(eta*virtual_w-virtual_old).sum()
    post_active=active*eta;post_total=known_nav-active*(1-eta)
    total=VALIDATE(virtual_w*(post_active/post_total))
    d.update(active_target=virtual_w.tolist(),decision_price_fee_factor=eta,global_active_fraction=post_active/post_total,
       action='SLEEVE_TARGET' if signal['binary_cap'] else 'EMERGENCY_CASH',reserve_is_known_price_target_not_fill_price_guarantee=True)
    return total,d
