"""Policy only: same binary risk cap, 25% target reflection while risk-on."""
import numpy as np
from allocators_gradient import validate
POLICY_MODELS={'ALSTM_SLOW','EW_SLOW'}

def risk_target(kind,samples,old,signal):
    assert kind in POLICY_MODELS
    if not signal['valid']:
        return None,{'action':'INVALID_RISK_SIGNAL_HOLD'}
    if signal['binary_cap']==0:
        return np.zeros(30),{'action':'RISK_CASH_TARGET','risk_cap':0.,'signal':signal,
                             'forced_de_risk':bool(old.sum()>1e-8)}
    target=np.asarray(samples,float)
    assert target.shape==(30,) and abs(target.sum()-1)<1e-9
    desired=.25*target+.75*old
    exposure=float(desired.sum());maximum=float(desired.max());rho=0.
    if maximum>.30:
        # Exact minimum uniform mixing to enforce mandatory cap; exposure intact.
        rho=(maximum-.30)/(maximum-exposure/30)
        desired=(1-rho)*desired+rho*np.full(30,exposure/30)
    desired=validate(desired)
    return desired,{'action':'SLOW_RISK_ON_TARGET','signal':signal,'risk_cap':1.,
                    'target_reflection_fraction':.25,'past_stock_exposure':float(old.sum()),
                    'desired_stock_exposure':float(desired.sum()),'mandatory_cap_uniform_mix':float(rho),
                    'forced_de_risk':False,'future_execution_price_not_used_for_policy':True}
