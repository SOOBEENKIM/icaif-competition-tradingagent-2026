"""One registered allocation change: conditional top-three concentration cap."""
import numpy as np
from .original_risk_policy import risk_target as original_target, POLICY_MODELS as ORIGINAL_MODELS
from .allocators_gradient import validate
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
    maximum=float(w.max())
    if top3<=TOP3_LIMIT+1e-10 and maximum<=.30+1e-10:return proposed,detail
    # Uniform mixing preserves rank order and cash/exposure at this decision.
    # top3(new)=(1-rho)*top3(old)+rho*3/30, so the minimum rho is analytical.
    rho_top3=max(0.,(top3-TOP3_LIMIT)/(top3-.10)) if top3>TOP3_LIMIT else 0.
    # A HOLD can contain a price-drifted asset above the existing 30% cap.
    # Enforce that pre-existing target constraint as well; never relax it.
    rho_single=max(0.,(maximum-.30)/(maximum-ex/30)) if maximum>.30 else 0.
    rho=max(rho_top3,rho_single)
    out=(1-rho)*w+rho*np.full(30,ex/30)
    out=validate(out)
    detail.update(action='CONCENTRATION_REDUCTION_TARGET',concentration_projection_applied=True,
                  uniform_mix_fraction=float(rho),top3_fraction_after_projection=float(np.sort(out)[-3:].sum()/out.sum()),
                  uniform_mix_for_top3=float(rho_top3),uniform_mix_for_existing_single_stock_cap=float(rho_single),
                  total_exposure_after_projection=float(out.sum()),risk_and_profit_thresholds_unchanged=True,
                  original_base_was_hold=proposed is None)
    return out,detail
