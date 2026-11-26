"""Long-only capped risk allocation with explicit sector limits and exact fees."""
import numpy as np
from scipy.optimize import minimize,LinearConstraint,Bounds

def allocate(mu,cov,cur,risk,budget,cap,groups=None,sector_cap=None,margin=0.):
    if sector_cap is None:
        from startup_allocation import optimize_proximal
        return optimize_proximal(mu,cov,cur,risk,budget,margin,cap)
    n=len(mu);I=np.eye(n);cov=(cov+cov.T)/2;cost=.001+margin
    A=[np.r_[np.ones(n),np.zeros(n)][None],np.hstack([I,-I]),np.hstack([-I,-I])]
    upper=[np.array([budget]),cur,-cur]
    for group in groups:
        row=np.zeros(2*n);row[group]=1;A.append(row[None]);upper.append(np.array([sector_cap]))
    A=np.vstack(A);upper=np.concatenate(upper)
    def fun(z):
        w=z[:n];return 100.*(-mu@w+.5*risk*w@cov@w+cost*z[n:].sum())
    def jac(z):return 100.*np.r_[-mu+risk*cov@z[:n],np.full(n,cost)]
    z=np.r_[np.zeros(n),cur]
    result=minimize(fun,z,jac=jac,method='SLSQP',bounds=Bounds(np.zeros(2*n),np.r_[np.full(n,cap),np.full(n,np.inf)]),constraints=[LinearConstraint(A,np.full(len(A),-np.inf),upper)],options=dict(ftol=1e-12,maxiter=500))
    if not result.success or np.max(A@result.x-upper)>1e-7:raise RuntimeError('Sector optimizer failed: '+result.message)
    w=np.clip(result.x[:n],0,cap)
    if w.sum()>budget:w*=budget/w.sum()
    if any(w[g].sum()>sector_cap+1e-7 for g in groups):raise RuntimeError('Sector cap violated')
    lo,hi=0.,1.
    for _ in range(60):
        post=(lo+hi)/2
        if post+.001*abs(w*post-cur).sum()>1:hi=post
        else:lo=post
    post=(lo+hi)/2;gross=float(abs(w*post-cur).sum())
    gain=post*(1+mu@w-.5*risk*w@cov@w)-(1+mu@cur-.5*risk*cur@cov@cur)-margin*gross
    return w if gain>1e-9 else None,dict(net_utility_gain=float(gain),estimated_fee_fraction=.001*gross,estimated_traded_fraction=gross,solver='convex_quadratic_L1_sector_epigraph_SLSQP',solver_iterations=int(result.nit),sector_cap=sector_cap,actual_fee=.001)
