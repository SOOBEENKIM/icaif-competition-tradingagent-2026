"""One registered allocation change: conditional top-three concentration cap."""
import numpy as np
from original_risk_policy import risk_target as original_target, POLICY_MODELS as ORIGINAL_MODELS
from allocators_gradient import validate
POLICY_MODELS=ORIGINAL_MODELS|{'DIV'}
TOP3_LIMIT=.50

def risk_target(kind,samples,old,signal):
    if kind!='DIV':return original_target(kind,samples,old,signal)
    proposed,detail=original_target('BINARY',samples,old,signal)
    w=old.copy() if proposed is None else proposed.copy();ex=float(w.sum())
    detail.update(concentration_rule='top3 conditional stock fraction <= .50',total_exposure_before_projection=ex,
                  concentration_projection_applied=False)
    if ex<=1e-10:return proposed,detail
    top3=float(np.sort(w)[-3:].sum()/ex)
    detail['top3_fraction_before_projection']=top3
    if top3<=TOP3_LIMIT+1e-10:return proposed,detail
    # Uniform mixing preserves rank order and cash/exposure at this decision.
    # top3(new)=(1-rho)*top3(old)+rho*3/30, so the minimum rho is analytical.
    rho=(top3-TOP3_LIMIT)/(top3-.10)
    out=(1-rho)*w+rho*np.full(30,ex/30)
    out=validate(out)
    detail.update(action='CONCENTRATION_REDUCTION_TARGET',concentration_projection_applied=True,
                  uniform_mix_fraction=float(rho),top3_fraction_after_projection=float(np.sort(out)[-3:].sum()/out.sum()),
                  total_exposure_after_projection=float(out.sum()),risk_and_profit_thresholds_unchanged=True,
                  original_base_was_hold=proposed is None)
    return out,detail
