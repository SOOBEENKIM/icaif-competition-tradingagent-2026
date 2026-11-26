"""New-position confirmation using past complete price windows only."""
import numpy as np
import pandas as pd

def confirm_entry(target,current,aligned,moment,mode,same_session=False,session_date=None):
    new=(current<1e-10)&(target>1e-10)
    if not new.any() or current.sum()<=1e-10:return False,dict(risk_entry_blocked=False,risk_entry_confirmation_reason='no_overlapping_new_entry')
    if aligned.get('aligned_status')!='ok':return True,dict(risk_entry_blocked=True,risk_entry_confirmation_reason='missing_exact_current_window')
    if same_session and any(pd.Timestamp(t).tz_convert('America/New_York').strftime('%Y-%m-%d')!=session_date for t in aligned['aligned_source_ends_utc']):
        return True,dict(risk_entry_blocked=True,risk_entry_confirmation_reason='completed_window_from_previous_session')
    ret=np.asarray(aligned['aligned_intraday'])[:30,1];held_return=float(current@ret/current.sum());correlated=np.ones(30,dtype=bool);detail={}
    if mode=='pair':
        if moment is None:return True,dict(risk_entry_blocked=True,risk_entry_confirmation_reason='missing_joint_risk_input')
        scale=np.sqrt(np.maximum(np.diag(moment),1e-10));similarity=moment/(scale[:,None]*scale[None,:]);overlap=similarity@(current/current.sum());correlated=overlap>=.25
        detail['risk_entry_conditional_downside_similarity']=overlap.tolist()
    weak=ret<=0
    if mode!='new_only' and held_return<=0:weak|=np.ones(30,dtype=bool)
    block=bool(np.any(new&correlated&weak))
    detail.update(risk_entry_completed_window_returns=ret.tolist(),risk_entry_held_portfolio_window_return=held_return,risk_joint_entry_confirmation=mode,risk_entry_blocked=block,risk_entry_confirmation_reason='unconfirmed_observed_price_flow' if block else 'confirmed_or_not_overlapping')
    return block,detail
