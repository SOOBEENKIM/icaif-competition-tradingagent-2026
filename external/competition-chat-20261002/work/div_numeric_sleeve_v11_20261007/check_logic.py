"""Meaningful decimal, optimization, risk and known-price reserve checks."""
import inspect
import numpy as np
from study import HERE,common
P=common.load('v11_logic_policy',HERE/'policy.py')
L=common.load('v11_logic_ledger',common.PROJECT/'experiments/model_comparison_v1_20261003/ledger.py')

def main():
    rng=np.random.default_rng(62)
    for _ in range(10000):
        w=rng.dirichlet(np.ones(31))[:30]*rng.random()
        q=P.VALIDATE(w)
        assert np.array_equal(q,P.VALIDATE(q))
    invalid=0
    for w in (np.full(30,.3),np.full(30,np.nan),np.r_[.31,np.zeros(29)],np.r_[-.01,np.zeros(29)]):
        try:P.VALIDATE(w)
        except ValueError:invalid+=1
    assert invalid==4
    S=rng.normal(.002,.01,(100,30));old=np.full(30,.5/30)
    w,d=P.exact_gop(S,old);assert w is not None and d['status']=='SOLVED'
    # Exact epigraph solver gives a feasible, non-worse objective than retaining old weights.
    objective=lambda v:np.log(1+S@v-.001*np.abs(v-old).sum()).mean()
    assert objective(w)>=objective(old)-1e-8
    # Forced market exit bypasses all profit preferences, including reserve mapping.
    for kind in ('FIXED','SLEEVE'):
        v,z=P.target(kind,S,old,{'binary_cap':0,'valid':True},known_nav=1e6)
        assert np.array_equal(v,np.zeros(30))
    prices=np.arange(30.)+50
    cash=1e6*(1-old.sum());shares=old*1e6/prices
    v,z=P.target('SLEEVE',S,old,{'binary_cap':1,'valid':True},known_nav=1e6)
    assert v is not None
    nc,nq,delta,gross,fee=L.rebalance(cash,shares,prices,v,.001)
    # Compare target mapping to an independent exact ledger in the active book.
    virtual=np.asarray(z['active_target']);active_old=old/.5
    ac,aq,ad,ag,af=L.rebalance(500000*(1-active_old.sum()),shares,prices,virtual,.001)
    # Thirty downward 1e-12 weight ticks can leave at most USD0.000030 extra cash.
    assert abs(fee-af)<1e-5 and np.max(abs(nq-aq))<1e-5 and abs(nc-(500000+ac))<3.1e-5
    v,z=P.target('SLEEVE',S,np.full(30,.9/30),{'binary_cap':1,'valid':True},known_nav=1e6)
    assert z['action']=='RESERVE_BREACH_RISK_REPAIR' and v.sum()<=.5+1e-12
    assert 'known_nav' in inspect.signature(P.target).parameters
    assert not set(('target','execution_prices','future_return','label')).intersection(inspect.signature(P.target).parameters)
    common.dump(HERE/'logic_checks.json',{'status':'PASS','quantization_idempotence_trials':10000,
        'rejects_material_weight_errors':True,'exact_L1_objective_nonworse_than_hold':True,
        'emergency_cash_exit':True,'active_total_account_fee_reconciliation':True,
        'explicit_reserve_breach_repair':True,'new_financial_accounts':0,'new_fit':0})
    print('LOGIC PASS',flush=True)
if __name__=='__main__':main()
