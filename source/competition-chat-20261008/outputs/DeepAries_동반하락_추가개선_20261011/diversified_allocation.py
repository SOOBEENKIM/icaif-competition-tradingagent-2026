"""Diversify a specified stock mass; costs remain actual buy-plus-sell0.1%."""
import numpy as np
from scipy.optimize import minimize,Bounds,LinearConstraint
from turnover_budget import fee_turnover

def allocate_mass(mu,cov,cur,risk,budget,caps,mass_floor,margin=0.):
    n=len(mu);caps=np.broadcast_to(caps,(n,));floor=min(float(mass_floor),budget)
    if caps.sum()<floor-1e-10:return None,dict(solver='fixed_mass_diversification',risk_mass_status='input_caps_make_mass_infeasible')
    I=np.eye(n);A=np.vstack([np.r_[np.ones(n),np.zeros(n)][None],np.hstack([I,-I]),np.hstack([-I,-I])]);lo=np.r_[floor,np.full(2*n,-np.inf)];hi=np.r_[budget,cur,-cur]
    objective=lambda z:100*(-mu@z[:n]+.5*risk*z[:n]@cov@z[:n]+(.001+margin)*z[n:].sum())
    jac=lambda z:100*np.r_[-mu+risk*cov@z[:n],np.full(n,.001+margin)]
    from risk_allocator import project_capped_mass
    w0=project_capped_mass(cur,floor,caps);z=np.r_[w0,abs(w0-cur)]
    fit=minimize(objective,z,jac=jac,method='SLSQP',bounds=Bounds(np.zeros(2*n),np.r_[caps,np.full(n,np.inf)]),constraints=[LinearConstraint(A,lo,hi)],options=dict(ftol=1e-12,maxiter=1000))
    if not fit.success:raise RuntimeError('Mass diversification failed: '+fit.message)
    w=np.clip(fit.x[:n],0,caps)
    if w.sum()<floor-1e-7 or w.sum()>budget+1e-7:raise RuntimeError('Stock mass constraint violated')
    gross,fee=fee_turnover(w,cur);post=1-fee
    gain=post*(1+mu@w-.5*risk*w@cov@w)-(1+mu@cur-.5*risk*cur@cov@cur)-margin*gross
    return w if gain>1e-9 else None,dict(solver='fixed_mass_diversification',risk_mass_floor=floor,risk_mass_status='positive_utility' if gain>1e-9 else 'hold_cost_adjusted_utility',net_utility_gain=float(gain),estimated_fee_fraction=fee,estimated_traded_fraction=gross,actual_fee=.001)
