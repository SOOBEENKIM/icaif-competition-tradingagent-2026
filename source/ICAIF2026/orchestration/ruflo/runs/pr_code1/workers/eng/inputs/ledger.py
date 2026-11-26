"""Preserved fee-aware ledger functions from hourly_proxy_v1, in isolated path."""
import math
import numpy as np
def nav(cash,q,p):return float(cash+np.dot(q,p))
def rebalance(cash,q,p,w,fee):
    assert np.isfinite(p).all() and (p>0).all()
    assert np.isfinite(w).all() and (w>=0).all() and (w<=.30+1e-14).all() and w.sum()<=1+1e-14
    before=nav(cash,q,p);values=q*p;lo,hi=0.,before
    # Solve post-fee NAV N + fee*sum(abs(w*N - old_asset_value)) = pre-fee NAV.
    for _ in range(65):
        mid=(lo+hi)/2
        if mid+fee*np.abs(w*mid-values).sum()>before:hi=mid
        else:lo=mid
    post=(lo+hi)/2;newq=w*post/p;delta=newq-q
    gross=float(np.abs(delta*p).sum());cost=fee*gross
    newcash=float(cash-np.dot(delta,p)-cost)
    assert newcash>=-1e-6
    if abs(newcash)<1e-8:newcash=0.
    assert math.isclose(nav(newcash,newq,p),before-cost,abs_tol=1e-6,rel_tol=1e-12)
    assert np.allclose(newq*p/nav(newcash,newq,p),w,atol=1e-12,rtol=1e-12)
    return newcash,newq,delta,gross,cost

