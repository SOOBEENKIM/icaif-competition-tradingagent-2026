"""Long-only capped risk allocation with explicit sector limits and exact fees."""
import numpy as np
from scipy.optimize import minimize,LinearConstraint,Bounds,NonlinearConstraint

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

def project_capped_mass(x,mass,caps):
    caps=np.broadcast_to(caps,np.shape(x))
    if mass<0 or mass>caps.sum()+1e-10:raise ValueError('Infeasible capped stock mass')
    if mass==0:return np.zeros_like(x)
    levels=np.sort(np.r_[x-caps,x])
    amounts=np.clip(x[None,:]-levels[:,None],0,caps).sum(1)
    i=int(np.flatnonzero(amounts>=mass-1e-14)[-1])
    if i==len(levels)-1 or abs(amounts[i]-mass)<1e-14:level=levels[i]
    else:level=levels[i]+(levels[i+1]-levels[i])*(amounts[i]-mass)/(amounts[i]-amounts[i+1])
    return np.clip(x-level,0,caps)

def minimum_loss_allocation(moment,mass,caps):
    # A homogeneous PSD quadratic reaches its minimum at the mass floor.
    # Projected FISTA avoids a nearly singular mixed bound SLSQP subproblem.
    n=len(moment);L=max(2*float(np.linalg.eigvalsh(moment).max()),1e-12)
    w=project_capped_mass(np.zeros(n),mass,caps);y=w.copy();t=1.
    for iteration in range(500):
        nxt=project_capped_mass(y-2*moment@y/L,mass,caps)
        if np.max(abs(nxt-w))<1e-11:
            w=nxt;break
        nt=(1+np.sqrt(1+4*t*t))/2;y=nxt+(t-1)/nt*(nxt-w);w=nxt;t=nt
    residual=float(np.max(abs(w-project_capped_mass(w-2*moment@w/L,mass,caps))))
    if residual>1e-9:
        scaled=moment/(L/2)
        fit=minimize(lambda z:z@scaled@z,w,jac=lambda z:2*scaled@z,method='SLSQP',bounds=Bounds(np.zeros(n),np.broadcast_to(caps,(n,))),constraints=[LinearConstraint(np.ones((1,n)),mass,mass)],options=dict(ftol=1e-12,maxiter=1000))
        if not fit.success:raise RuntimeError('Minimum loss equality solve failed: '+fit.message)
        w=fit.x;residual=float(np.max(abs(w-project_capped_mass(w-2*moment@w/L,mass,caps))))
    if residual>1e-6:raise RuntimeError('Minimum loss projected stationarity failed: '+str(residual))
    return w,residual

def allocate_loss_limit(mu,cov,cur,risk,budget,cap,moment,loss_limit,equity_floor,margin=0.,force_risk_trade=False):
    """Bound a predicted co-loss norm, not a guarantee of actual drawdown."""
    n=len(mu);moment=(moment+moment.T)/2
    if np.linalg.eigvalsh(moment).min()<-1e-9:raise ValueError('Non-PSD downside moment')
    floor=min(equity_floor,budget);I=np.eye(n);cost=.001+margin
    caps=np.broadcast_to(cap,(n,));w0,residual=minimum_loss_allocation(moment,floor,caps)
    minimum=float(np.sqrt(max(0,w0@moment@w0)))
    if minimum>loss_limit*(1-1e-8):return None,dict(solver='predicted_loss_bounded_quadratic',risk_loss_status='equity_floor_infeasible',risk_loss_minimum_predicted=minimum,risk_loss_limit=loss_limit,risk_loss_equity_floor=floor)
    A=np.vstack([np.r_[np.ones(n),np.zeros(n)][None],np.hstack([I,-I]),np.hstack([-I,-I])]);upper=np.r_[budget,cur,-cur];lower=np.r_[floor,np.full(2*n,-np.inf)]
    linear=LinearConstraint(A,lower,upper)
    norm=NonlinearConstraint(lambda z:z[:n]@moment@z[:n]/loss_limit**2,-np.inf,1.,jac=lambda z:np.r_[2*moment@z[:n]/loss_limit**2,np.zeros(n)])
    z=np.r_[w0,abs(w0-cur)]
    objective=lambda z:100*(-mu@z[:n]+.5*risk*z[:n]@cov@z[:n]+cost*z[n:].sum())
    jac=lambda z:100*np.r_[-mu+risk*cov@z[:n],np.full(n,cost)]
    fit=minimize(objective,z,jac=jac,method='SLSQP',bounds=Bounds(np.zeros(2*n),np.r_[caps,np.full(n,np.inf)]),constraints=[linear,norm],options=dict(ftol=1e-10,maxiter=1000))
    if not fit.success:
        from scipy.linalg import block_diag
        hess=block_diag(100*risk*cov,np.zeros((n,n)))
        norm2=NonlinearConstraint(lambda z:z[:n]@moment@z[:n]/loss_limit**2,-np.inf,1.,jac=lambda z:np.r_[2*moment@z[:n]/loss_limit**2,np.zeros(n)],hess=lambda z,v:block_diag(2*float(v[0])*moment/loss_limit**2,np.zeros((n,n))))
        fit=minimize(objective,z,jac=jac,hess=lambda z:hess,method='trust-constr',bounds=Bounds(np.zeros(2*n),np.r_[caps,np.full(n,np.inf)]),constraints=[linear,norm2],options=dict(gtol=1e-9,xtol=1e-10,barrier_tol=1e-10,maxiter=1000))
    if not fit.success:raise RuntimeError('Co-loss constrained solve failed: '+fit.message)
    w=np.clip(fit.x[:n],0,cap);predicted=float(np.sqrt(max(0,w@moment@w)))
    if predicted>loss_limit+1e-7 or w.sum()<floor-1e-7 or w.sum()>budget+1e-7:raise RuntimeError('Co-loss allocation constraint violated')
    from turnover_budget import fee_turnover
    gross,fee=fee_turnover(w,cur);post=1-fee;gain=post*(1+mu@w-.5*risk*w@cov@w)-(1+mu@cur-.5*risk*cur@cov@cur)-margin*gross
    current_loss=float(np.sqrt(max(0,cur@moment@cur)))
    forced=bool(force_risk_trade and current_loss>loss_limit+1e-7 and predicted<=loss_limit+1e-7)
    return w if gain>1e-9 or forced else None,dict(solver='predicted_loss_bounded_quadratic',risk_loss_status='risk_override' if forced else 'positive_utility' if gain>1e-9 else 'cost_adjusted_utility_not_positive',risk_loss_minimum_predicted=minimum,risk_loss_prediction=predicted,risk_loss_current_prediction=current_loss,risk_loss_limit=loss_limit,risk_loss_equity_floor=floor,net_utility_gain=float(gain),estimated_traded_fraction=gross,estimated_fee_fraction=fee)
