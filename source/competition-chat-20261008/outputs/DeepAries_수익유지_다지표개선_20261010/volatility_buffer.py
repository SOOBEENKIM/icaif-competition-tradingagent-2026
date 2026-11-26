"""Heterogeneous robust trading buffers, with actual account fee unchanged."""
import numpy as np
from scipy.optimize import minimize
from base_optimizer import constrained
def optimize_vector(mu,cov,current,risk,budget=1.,uncertainty_margin=0.):
    uncertainty_margin=np.asarray(uncertainty_margin,float)
    if uncertainty_margin.shape!=(30,) or not np.isfinite(uncertainty_margin).all() or (uncertainty_margin<0).any():raise ValueError('Invalid uncertainty margin')
    cost=.001+uncertainty_margin
    cov=(cov+cov.T)/2
    if np.linalg.eigvalsh(cov).min() < -1e-10:raise ValueError('Non-PSD covariance')
    initial=np.clip(current,0,.3)
    if initial.sum()>1:initial/=initial.sum()
    I=np.eye(30);A=np.block([[I,I],[-I,I]]);offset=np.r_[-current,current]
    f=lambda x:float(-mu@x[:30]+.5*risk*(x[:30]@cov@x[:30])+cost@x[30:])
    g=lambda x:np.r_[-mu+risk*cov@x[:30],cost]
    fit=minimize(f,np.r_[initial,abs(initial-current)],jac=g,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,
        constraints=[dict(type='ineq',fun=lambda x:A@x+offset,jac=lambda x:A),dict(type='ineq',fun=lambda x:budget-x[:30].sum(),jac=lambda x:np.r_[-np.ones(30),np.zeros(30)])],options=dict(maxiter=120,ftol=1e-10))
    if not fit.success:raise RuntimeError('Allocation solver: '+str(fit.message))
    w=constrained(fit.x[:30]);proposed=float(mu@w-.5*risk*(w@cov@w)-cost@abs(w-current));hold=float(mu@current-.5*risk*(current@cov@current))
    # Re-evaluate the proposed target using the same post-fee NAV equation as
    # the account simulator. The SLSQP solution is a first-order proposal only.
    lo,hi=0.,1.
    for _ in range(60):
        post=(lo+hi)/2
        if post+.001*abs(w*post-current).sum()>1:hi=post
        else:lo=post
    post=(lo+hi)/2;gross=float(abs(w*post-current).sum());fee=.001*gross
    exact=post*(1+float(mu@w)-.5*risk*float(w@cov@w))-(1+hold)-float(uncertainty_margin@abs(w*post-current))
    gain=exact
    return w if gain>1e-9 else None,dict(net_utility_gain=gain,approximate_net_utility_gain=proposed-hold,solver_iterations=int(fit.nit),estimated_fee_fraction=fee,estimated_traded_fraction=gross,uncertainty_margin=uncertainty_margin.tolist(),HOLD_reason='no_estimated_net_gain' if gain<=1e-9 else None)
