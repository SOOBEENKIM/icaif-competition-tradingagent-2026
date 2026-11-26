"""One capital-risk sizing change; all best-candidate predictive logic retained."""
import numpy as np
from study import HERE,common
LW=common.load('v26_preserved_lw',HERE.parent/'div_covariance_shrinkage_v20_20261007/policy.py')
VALIDATE=LW.VALIDATE
RESERVE=750000.
def target(kind,S,old,signal,history,index,last_trade,known_nav):
    assert kind=='LW_RISK25'
    if not signal['binary_cap']:return np.zeros(30),{'action':'ORIGINAL_RISK_CASH','optional_trade':False,'reserve':RESERVE}
    if S is None or S.shape!=(100,30) or not np.isfinite(S).all() or (S<=-1).any():
        return None,{'action':'INVALID_FORECAST_HOLD','optional_trade':False}
    S,cd=LW.calibrate(S,history,0.)
    if not np.isfinite(S).all() or (S<=-1).any():return None,dict(cd,action='INVALID_TRANSFORM_HOLD')
    active=known_nav-RESERVE
    if active<=0:return np.zeros(30),{'action':'ACTIVE_CAPITAL_EXHAUSTED_CASH','optional_trade':False,'reserve':RESERVE}
    fraction=active/known_nav;virtual_old=old/fraction
    if virtual_old.sum()>1+1e-10:
        w=VALIDATE(old*min(1.,fraction/max(old.sum(),1e-15)))
        return w,{'action':'RESERVE_BREACH_RISK_REPAIR','reserve':RESERVE,'optional_trade':False}
    virtual_w,d=LW.OLD.DIV.risk_target('DIV',S,virtual_old,signal)
    d={**d,**cd,'reserve':RESERVE,'active_capital_known':active,'known_nav':known_nav,
       'active_book_exposure':float(virtual_old.sum()),'future_execution_price_used':False,
       'daily_total_weight_half_rebalance':False,'risk_sizing_only':True,'model_mean_unchanged':True,
       'llm_weights_override':False,'llm_role':'PRESERVED_SHADOW_RISK_AUDIT','optional_trade':virtual_w is not None}
    if virtual_w is None:return None,d
    # Identical measured reserve mapping, including known-price fees.
    eta=1.
    for _ in range(40):eta=1-.001*abs(eta*virtual_w-virtual_old).sum()
    post_active=active*eta;post_total=known_nav-active*(1-eta)
    w=VALIDATE(virtual_w*(post_active/post_total))
    d.update(active_target=virtual_w.tolist(),decision_price_fee_factor=eta,
        global_active_fraction=post_active/post_total,action='SLEEVE_TARGET',
        reserve_is_known_price_target_not_fill_price_guarantee=True)
    return w,d
