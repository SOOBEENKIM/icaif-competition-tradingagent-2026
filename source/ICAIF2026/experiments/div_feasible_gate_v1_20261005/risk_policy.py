"""One correction: compare final target with the minimally feasible HOLD.

Frozen forecast, risk gate, optimizer, partial update, and concentration caps.
Mandatory corrections retain priority over a simple HOLD.
"""
import numpy as np
from frozen_div_policy import risk_target as frozen_target, POLICY_MODELS
from allocators_gradient import validate

def gain(samples,w,old):
    gross=1+samples@w-.001*np.abs(w-old).sum();held=1+samples@old
    if gross.min()<=0 or held.min()<=0:raise ValueError('Invalid log-utility support')
    return float(np.log(gross).mean()-np.log(held).mean())

def feasible_hold(old):
    ex=float(old.sum())
    if ex<=1e-10:return None,0.
    top3=float(np.sort(old)[-3:].sum()/ex);maximum=float(old.max())
    if top3<=.50+1e-10 and maximum<=.30+1e-10:return None,0.
    rt=max(0.,(top3-.50)/(top3-.10)) if top3>.50 else 0.
    rs=max(0.,(maximum-.30)/(maximum-ex/30)) if maximum>.30 else 0.
    rho=max(rt,rs);w=validate((1-rho)*old+rho*np.full(30,ex/30))
    return w,float(rho)

def risk_target(kind,samples,old,signal):
    proposed,detail=frozen_target(kind,samples,old,signal)
    if kind!='DIV' or proposed is None or signal['binary_cap']==0:return proposed,detail
    alternative,rho=feasible_hold(old)
    alt=old if alternative is None else alternative
    gp,ga=gain(samples,proposed,old),gain(samples,alt,old)
    detail.update(final_feasible_gate_applied=True,final_proposal_expected_log_gain=gp,
      feasible_hold_expected_log_gain=ga,feasible_hold_requires_risk_correction=alternative is not None,
      feasible_hold_uniform_fraction=rho,final_target_rejected=False)
    # Compare the actual constrained target, not its unconstrained predecessor.
    # No threshold/mean/seed was tuned on realized P&L.
    if gp<=ga:
        detail.update(final_target_rejected=True,replaced_original_action=detail['action'],
          action='FINAL_FEASIBLE_HOLD' if alternative is None else 'MINIMUM_CONCENTRATION_CORRECTION',
          selected_expected_log_gain=ga)
        return alternative,detail
    detail['selected_expected_log_gain']=gp
    return proposed,detail
