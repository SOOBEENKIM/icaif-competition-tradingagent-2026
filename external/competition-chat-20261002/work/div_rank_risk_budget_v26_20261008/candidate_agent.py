"""Measured covariance-calibrated Diffolio adapter: sealed inputs, actual holdings, shadow LLM and native payload.

No uploader, new fit or unbounded inference is present. When configured,
the verified Camel transport performs one fresh API audit per new decision.
For an eligible live round, use for_observed_round after the original client
obtains fresh account/round information. Saved observations are rehearsals.
"""
import argparse
import datetime as dt
import hashlib
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'div_operational_v1_20261007'))
import common
C=common.read(HERE/'operating_config.json')
STUDY=common.load('study',Path(C['policy_module']).with_name('study.py'))
POL=common.load('continued_measured_operating_policy',Path(C['policy_module']))
from input_contract import validate
from account_adapter import decode

def checked_config():
    c=common.read(HERE/'operating_config.json')
    if (c['policy'] != 'LW_RISK25' or c['seed']!=20261005 or c['automatic_upload']
        or c['initial_reserve_usd'] != POL.RESERVE):
        raise ValueError('Unknown measured candidate configuration')
    for path,h in c['sources'].items():
        if common.sha(path)!=h:raise ValueError('Operating source/checkpoint changed')
    return c

def cached_prediction(inp,day,seed):
    with np.load(Path(inp)/'neural_inputs.npz',allow_pickle=False) as f:A=f['asset'].copy();M=f['market'].copy()
    identity={'input_sha256':hashlib.sha256(A.tobytes()+M.tobytes()).hexdigest(),
        'checkpoint_sha256':common.sha(common.MODEL/'fits'/f'final_{seed}/checkpoint.pt'),
        'head_sha256':common.sha(common.MODEL/'mean_heads'/f'final_{seed}/head.npz')}
    p=common.LATEST/'forecasts'/f'DIV_{seed}'/(day+'.npz')
    if not p.exists() or not p.with_suffix('.json').exists():return None,{'status':'MISSING_FORECAST','identity':identity}
    m=common.read(p.with_suffix('.json'))
    if m.get('status')!='OK' or m.get('identity')!=identity or m.get('data_sha256')!=common.sha(p):
        return None,{'status':'REJECTED_FORECAST_IDENTITY_OR_HASH','identity':identity}
    with np.load(p,allow_pickle=False) as f:S=f['samples'].copy()
    if S.shape!=(100,30) or not np.isfinite(S).all() or (S<=-1).any():return None,{'status':'INVALID_FORECAST_VALUES','identity':identity}
    return S,{'status':'VERIFIED_EXACT_INPUT_CACHED_FORECAST','identity':identity,'source':str(p),'new_inference':0}

def shadow_audit(signal):
    # Cache lookup explicitly cannot initiate a network request or reserve an API call.
    llm=HERE.parent/'div_camel_llm_v1_20261007'
    c=common.read(llm/'provider.json')
    if common.sha(llm/'camel_provider.py')!=c['source_sha256']:raise ValueError('LLM provider seal mismatch')
    cp=common.load('sleeve_cached_shadow_llm',llm/'camel_provider.py')
    payload=cp.payload_for(signal);opts=cp.settings(c['model'])
    identity=cp.digest({'provider':cp.BASE,'model':c['model'],'prompt_sha256':cp.PROMPT_SHA,'payload':payload,'settings':opts})
    p=llm/'state/cache'/(identity+'.json')
    fallback={'status':'LLM_UNAVAILABLE_QUANTITATIVE_FALLBACK','payload':payload,'weight_override':False,
        'hosted_api_calls':0,'new_local_model_calls':0,'role':'SHADOW_RISK_AUDIT_NO_WEIGHT_OVERRIDE'}
    if not p.exists():return fallback
    try:
        r=common.read(p)
        if (r['request_identity']!=identity or r['status']!='VALID_HOSTED_SHADOW_AUDIT' or
            r['payload']!=payload or r['prompt_sha256']!=cp.PROMPT_SHA or r['settings']!=opts or
            r['model_requested']!=c['model'] or cp.family(r['model_returned'])!=cp.family(c['model']) or
            r['risk_code']!=cp.reference(payload)):return fallback
        value,text=cp.parse_response({'model':r['model_returned'],'choices':[{'finish_reason':'stop',
            'message':{'content':r['raw_response']}}]},c['model'])
        if value!=r['risk_code']:return fallback
        return dict(r,hosted_api_calls=0,runtime_cache_hit=True,cached_evidence_sha256=common.sha(p),
            source_hosted_api_calls=r.get('hosted_api_calls',1),weight_override=False)
    except (ValueError,KeyError,TypeError):return fallback

def decide(S,old,signal,known_nav,round_number=1,llm_record=None,history=None):
    old=np.asarray(old,float)
    if old.shape!=(30,) or not np.isfinite(old).all() or old.min()<0 or old.sum()>1+1e-10:
        raise ValueError('Invalid observed account weights')
    if not np.isfinite(known_nav) or known_nav<=0:raise ValueError('Invalid known-price account NAV')
    if round_number!=1:return None,{'action':'INTRADAY_QUANTITY_HOLD','upload':0}
    if not signal.get('valid'):return None,{'action':'INVALID_COMPLETED_INPUT_HOLD','upload':0}
    # Independently known safety action must not depend on an available forecast or LLM.
    if not signal['binary_cap'] or known_nav<=C['initial_reserve_usd']:
        w=np.zeros(30);d={'action':'EMERGENCY_CASH' if not signal['binary_cap'] else 'ACTIVE_CAPITAL_EXHAUSTED_CASH'}
    else:w,d=POL.target(C['policy'],S,old,signal,history,0,None,known_nav)
    if w is not None:w=POL.VALIDATE(w) # Matches the measured replay's final validation.
    return w,dict(d,policy_name=C['policy'],action_semantics='TARGET_WEIGHTS' if w is not None else 'HOLD_SHARES',
        llm_weight_override=False,future_execution_price_used=False,upload=0)

def account_at_prior_close(portfolio,symbols,prices):
    _,account=decode(portfolio,symbols,prices)
    q=np.asarray(account['shares']);held=q!=0
    # Same summation and marking convention as the financially tested replay.
    known_nav=float(account['cash']+np.dot(q[held],prices[held]))
    old=q*prices/known_nav
    account['past_price_nav']=known_nav
    return old,account

def from_snapshot(inp,portfolio,now,forecast_provider=None,llm_provider=None):
    c=checked_config();day,symbols,signal,manifest,contract=validate(inp,now)
    with np.load(Path(inp)/'neural_inputs.npz',allow_pickle=False) as f:
        prices=f['lastclose'][0].copy();history=f['asset'][0,:,:,0].copy()
    old,account=account_at_prior_close(portfolio,symbols,prices)
    S,forecast=cached_prediction(inp,day,c['seed'])
    if S is None and forecast_provider is not None:
        S,forecast=forecast_provider(Path(inp),c['seed'],day)
        if S is None or S.shape!=(100,30) or not np.isfinite(S).all() or (S<=-1).any():
            S=None;forecast=dict(forecast,status='INVALID_FRESH_FORECAST_VALUES')
    try:
        if llm_provider is not None:
            record=llm_provider(signal,decision_day=day)
        elif c.get('llm_inference_mode')=='fresh_per_decision':
            fresh=common.load('operating_fresh_camel',Path(c['fresh_llm_provider_module']))
            record=fresh.audit(signal,decision_day=day)
        else:
            record=shadow_audit(signal)
    except Exception:
        record={'status':'LLM_ERROR_QUANTITATIVE_FALLBACK','weight_override':False,'hosted_api_calls':None,
            'call_count_accounting':'Consult the provider durable execution ledger; do not infer zero from an exception'}
    w,d=decide(S,old,signal,account['past_price_nav'],llm_record=record,history=history)
    d['llm_audit_observed']=(record.get('status')=='VALID_HOSTED_SHADOW_AUDIT')
    d['llm_audit_risk_code']=record.get('risk_code')
    return w,{'candidate':C['policy'],'seed':c['seed'],'decision_day':day,'last_completed_session':signal['signal_end'],
        'operating_config_sha256':common.sha(HERE/'operating_config.json'),
        'input_contract':contract,'input_contract_sha256':common.sha(Path(inp)/'operating_contract.json'),
        'forecast':forecast,'account':account,'llm':record,'policy':d,'uploads':0,'new_fit':0,
        'live_round_eligible':False,'actual_server_fill_confirmed':False}

def for_observed_round(inp,obs,forecast_provider=None,llm_provider=None):
    import live
    status=live.validate_observation(obs)
    if status!='R1_READY_FOR_INPUT_CHECK':return None,{'status':status,'upload':0}
    live.gate_inputs(Path(inp),obs) # Exact slot, deadline, receipt and prior completed session.
    w,e=from_snapshot(inp,obs['portfolio'],live.utc(obs['as_of']),forecast_provider,llm_provider)
    e.update(round_id=obs['round']['id'],phase=obs['phase'],live_round_eligible=True,uploads=0)
    return w,e

def native_payload(w,symbols,team_id,team_token,phase,round_id):
    if w is None:raise ValueError('HOLD means preserve shares and skip the decision file')
    sys.path.insert(0,str(common.KIT))
    from kit.contracts import validate_payload
    payload={'submission_type':'decision','team_id':team_id,'team_token':team_token,'phase':phase,
        'round_id':round_id,'weights':dict(zip(symbols,np.asarray(w).tolist()))}
    validate_payload(payload,'decision.json');return payload

def prepare(client,inp,phase,hosted_call=False):
    """Prepare an eligible real-round file only; no method can upload it here."""
    import live
    obs=live.observation(client,phase)
    status=live.validate_observation(obs)
    if status!='R1_READY_FOR_INPUT_CHECK':return {'status':status,'uploads':0}
    day,symbols,signal,m=live.gate_inputs(Path(inp),obs)
    config=checked_config();config_sha=common.sha(HERE/'operating_config.json')
    account_sha=live.account_identity(obs['portfolio']);round_id=obs['round']['id']
    out=HERE/'private/decisions'/round_id
    if (out/'agent_output.json').exists():
        e=common.read(out/'agent_output.json')
        if (e.get('mode')!='REAL_ROUND_PREPARED_NOT_UPLOADED' or e.get('input_sha256')!=m['input_sha256'] or
            e.get('config_sha256')!=config_sha or e.get('account_identity')!=account_sha):
            raise ValueError('Existing immutable prepared round differs; retain evidence')
        if e['policy']['action_semantics']=='HOLD_SHARES':return {'status':'HOLD_SHARES_SKIP_UPLOAD','uploads':0,'reused':True}
        if common.sha(out/'decision.json')!=e['decision_sha256']:raise ValueError('Prepared decision changed')
        return {'status':'PREPARED_NOT_UPLOADED','path':str(out/'decision.json'),'uploads':0,'reused':True}
    llm=None
    if hosted_call or config.get('llm_inference_mode')=='fresh_per_decision':
        # Only the already-authorized four anonymous completed-price observations are sent.
        margin=(live.utc(obs['round']['deadline'])-live.utc(obs['as_of'])).total_seconds()-90
        if config.get('llm_inference_mode')=='fresh_per_decision':
            fresh=common.load('round_fresh_camel',Path(config['fresh_llm_provider_module']))
            llm=lambda s,decision_day:fresh.audit(s,decision_day=decision_day,
                decision_key='round:'+round_id,timeout_seconds=max(0,min(60,int(margin))))
        else:
            from llm_provider import audit
            llm=lambda s,decision_day:audit(s,decision_day=decision_day,
                timeout_seconds=max(0,min(25,int(margin))),backend='camel_hub')
    w,e=for_observed_round(inp,obs,forecast_provider=live.forecast,llm_provider=llm)
    # Recheck the server clock and actual account after computation, before making a file.
    current=live.observation(client,phase)
    if (live.validate_observation(current)!='R1_READY_FOR_INPUT_CHECK' or current['round']['id']!=round_id or
        live.account_identity(current['portfolio'])!=account_sha):raise ValueError('Round or account changed while preparing')
    e.update(mode='REAL_ROUND_PREPARED_NOT_UPLOADED',config_sha256=config_sha,account_identity=account_sha,
        input_sha256=m['input_sha256'],input_directory=str(Path(inp).resolve()))
    if w is None:
        common.dump(out/'agent_output.json',e);return {'status':'HOLD_SHARES_SKIP_UPLOAD','uploads':0}
    p=native_payload(w,symbols,client.creds['team_id'],client.creds['team_token'],phase,round_id)
    common.dump(out/'decision.json',p);e['decision_sha256']=common.sha(out/'decision.json')
    common.dump(out/'agent_output.json',e)
    return {'status':'PREPARED_NOT_UPLOADED','path':str(out/'decision.json'),'cash_weight':float(1-w.sum()),'uploads':0}

def preview():
    inp=HERE.parent/'div_validation_ready_v1_20261007/inputs/rebuilt_latest'
    source=HERE.parent/'div_operational_v1_20261007/private/preflight_private.json'
    observation=common.read(source)
    w,e=from_snapshot(inp,observation['portfolio'],dt.datetime.now(dt.timezone.utc))
    with np.load(inp/'neural_inputs.npz') as f:symbols=f['symbols'].tolist()
    e.update(account_source='ACTUAL_SAVED_AUTHENTICATED_SERVER_OBSERVATION_NOT_A_NEW_FILL',
        account_as_of=observation['as_of'],account_observation_sha256=common.sha(source),
        mode='REHEARSAL_NEVER_UPLOAD',production_config_changed=False)
    output={'weights':None if w is None else dict(zip(symbols,w.tolist())),
        'cash_weight':None if w is None else float(1-w.sum()),'evidence':e}
    common.dump(HERE/'operating_preview.json',output)
    # Schema fixture deliberately carries no real team credential or usable slot authorization.
    if w is not None:
        p=native_payload(w,symbols,'FIXTURE_NOT_TEAM','FIXTURE_NOT_TOKEN','validation','validation-2026-10-08-r1')
        common.dump(HERE/'fixtures/rehearsal_decision.json',p)
    print('CONTINUED CANDIDATE REHEARSAL',e['decision_day'],e['policy']['action'],
        'cash',output['cash_weight'],'cached hosted',e['llm']['status'],'uploads 0',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('rehearsal','prepare'),default='rehearsal')
    p.add_argument('--inputs',type=Path);p.add_argument('--phase',choices=('validation','official'),default='validation')
    p.add_argument('--hosted-audit',action='store_true');a=p.parse_args()
    if a.mode=='rehearsal':preview()
    else:
        if a.inputs is None:p.error('--inputs is required for prepare')
        import live
        try:
            with live.session() as c:print(prepare(c,a.inputs,a.phase,a.hosted_audit),flush=True)
        except Exception as error:
            # Avoid leaking private URL, response body or credentials through exceptions.
            result={'status':'PREPARATION_BLOCKED','error_type':type(error).__name__,'uploads':0,
                'requires_checked_round_input_account':True}
            common.dump(HERE/'private/preparation_error.json',result);print(result,flush=True)
            raise SystemExit(2)
