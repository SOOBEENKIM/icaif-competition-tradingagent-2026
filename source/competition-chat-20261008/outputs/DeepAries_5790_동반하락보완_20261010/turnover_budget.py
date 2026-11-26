"""Post-fee trade-volume cap; ledger contains past acknowledged fills only."""
import numpy as np

def fee_turnover(w,current):
    lo,hi=0.,1.
    for _ in range(60):
        post=(lo+hi)/2
        if post+.001*np.abs(w*post-current).sum()>1:hi=post
        else:lo=post
    post=(lo+hi)/2
    return float(np.abs(w*post-current).sum()),float(1-post)

def limit_trade(target,current,remaining,cap,budget,quote_reserve=.02):
    allowed=max(0.,remaining)*(1-quote_reserve)
    if allowed<=1e-12:return None,dict(status='budget_exhausted',allowed=allowed)
    def proposal(t):
        p=np.minimum(current+t*(target-current),cap)
        if p.sum()>budget:p*=budget/p.sum()
        return np.maximum(p,0)
    gross,_=fee_turnover(target,current)
    if gross<=allowed:return target,dict(status='within_budget',allowed=allowed,estimated_gross=gross)
    floor,_=fee_turnover(proposal(0),current)
    if floor>allowed:return None,dict(status='minimum_feasible_rebalance_exceeds_budget',allowed=allowed,minimum_gross=floor)
    lo,hi=0.,1.
    for _ in range(45):
        mid=(lo+hi)/2;p=proposal(mid);g,_=fee_turnover(p,current)
        if g>allowed:hi=mid
        else:lo=mid
    p=proposal(lo);gross,fee=fee_turnover(p,current)
    return p,dict(status='scaled_by_remaining_budget',allowed=allowed,estimated_gross=gross,estimated_fee_fraction=fee,trade_scale=lo,quote_price_reserve=quote_reserve)
