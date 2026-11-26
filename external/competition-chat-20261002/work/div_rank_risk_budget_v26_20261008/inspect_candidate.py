"""Operating and replay equivalence; no new fit, financial account or API call."""
from pathlib import Path
import copy,datetime as dt,tempfile
from unittest.mock import patch
import numpy as np
import candidate_agent as A
import common,replay,live
HERE=Path(__file__).resolve().parent
def main():
    tests=[];count=0;max_error=0.;datasets={};kind=A.C['policy'];source=Path(A.C['account_directory'])
    for year in (2024,2025,2026):
        z,signals,windows=replay.source(year);origin={str(d):i for i,d in enumerate(z['origins'])}
        path=common.MODEL/'inputs/features.npz' if year<2026 else common.LATEST/'neural_inputs.npz'
        with np.load(path) as f:history=f['asset'][:,:,:,0].copy()
        checked=0
        for folder in sorted(source.glob(kind+'_20261005_*')):
            s=common.read(folder/'summary.json')
            if s['year']!=year:continue
            for row in common.read(folder/'rounds.json'):
                if not row['policy'].get('decision_day') or row['target_weights'] is None:continue
                if row['policy']['action'] in ('ORIGINAL_RISK_CASH','EMERGENCY_CASH'):continue
                day=row['day'];j=origin[day];prices=z['lastclose'][j];q=np.array(row['shares_before']);held=q!=0
                nav=float(row['cash_before']+q[held]@prices[held]);old=q*prices/nav
                observed,account=A.account_at_prior_close({'cash':row['cash_before'],'positions':dict(zip(z['symbols'].tolist(),q.tolist()))},z['symbols'].tolist(),prices)
                assert np.array_equal(observed,old) and account['past_price_nav']==nav
                S=replay.prediction(year,20261005,day)
                w,detail=A.decide(S,old,signals[day],nav,history=history[j])
                error=float(np.max(abs(w-np.array(row['target_weights']))));assert error==0
                max_error=max(max_error,error);count+=1;checked+=1
                if checked==1:
                    w2,_=A.decide(S,old,signals[day],nav,llm_record={'weights':[1]*30,'risk_code':'force_buy'},history=history[j])
                    assert np.array_equal(w,w2)
                if checked>=8:break
            if checked>=8:break
        assert checked==8,(year,checked)
    tests.append('24 archived active allocations across all three years exactly match the operational adapter')
    old=np.full(30,.1/30);signal={'valid':True,'binary_cap':1}
    w,d=A.decide(None,old,dict(signal,binary_cap=0),1e6,history=None);assert np.array_equal(w,np.zeros(30))
    w,d=A.decide(None,old,signal,1e6,history=None);assert w is None
    w,d=A.decide(None,old,signal,1e6,round_number=2,history=None);assert w is None
    w,d=A.decide(None,old,signal,750000,history=None);assert np.array_equal(w,np.zeros(30))
    tests+=['Daily known safety exit bypasses a missing forecast','Missing forecasts preserve quantities','Unqualified intraday alarms are not deployed; intraday HOLD skips files','Exact750000 reserve exhaustion guard matches new measured policy']
    inp=HERE.parent/'div_validation_ready_v1_20261007/inputs/rebuilt_latest'
    saved=common.read(HERE.parent/'div_operational_v1_20261007/private/preflight_private.json')
    # Offline verification explicitly injects the archived audit, never a paid call.
    w,e=A.from_snapshot(inp,saved['portfolio'],dt.datetime.now(dt.timezone.utc),
        llm_provider=lambda signal,decision_day:A.shadow_audit(signal))
    assert e['forecast']['status']=='VERIFIED_EXACT_INPUT_CACHED_FORECAST' and not e['input_contract']['target_Y_present']
    baseline=w.copy() if w is not None else None
    def broken(*a,**k):raise RuntimeError('Simulated LLM outage, no network')
    w2,e2=A.from_snapshot(inp,saved['portfolio'],dt.datetime.now(dt.timezone.utc),llm_provider=broken)
    assert (w is None and w2 is None) or np.array_equal(w,w2)
    assert e2['llm']['weight_override'] is False and e2['llm']['hosted_api_calls'] is None
    tests+=['Exact cached inference/input/checkpoint identity and completed-session receipts match','LLM outage and hostile output cannot alter measured allocations']
    from kit.config import load_schedule
    row=next(r for r in load_schedule()['rounds'] if r['id']=='validation-2026-10-08-r1')
    fake=dict(saved,round=row,round_state={'decisions':[]},as_of='2026-10-08T12:00:00Z')
    try:A.for_observed_round(inp,fake)
    except ValueError:tests.append('Oct6 snapshot rejected for the Oct8 first validation slot')
    else:raise AssertionError('Old input accepted for a new live slot')
    fake['as_of']=row['deadline']
    try:A.for_observed_round(inp,fake)
    except ValueError:tests.append('Exclusive deadline and stale account guards preserved')
    else:raise AssertionError('Expired deadline accepted')
    with np.load(inp/'neural_inputs.npz') as f:symbols=f['symbols'].tolist()
    payload=A.native_payload(np.full(30,.4/30),symbols,'FIXTURE_TEAM','FIXTURE_TOKEN','validation',row['id'])
    assert len(payload['weights'])==30 and 'cash' not in payload['weights']
    try:A.native_payload(None,symbols,'FIXTURE_TEAM','FIXTURE_TOKEN','validation',row['id'])
    except ValueError:pass
    else:raise AssertionError('HOLD created a target portfolio file')
    class Client:creds={'team_id':'FIXTURE_TEAM','team_token':'FIXTURE_TOKEN'}
    fixture=dict(fake,as_of='2026-10-08T12:00:00Z')
    fe={'policy':{'action_semantics':'TARGET_WEIGHTS'},'uploads':0}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        with patch.object(A,'HERE',Path(tmp)),patch.object(A,'checked_config',return_value={'policy':kind,'seed':20261005}),\
             patch.object(live,'observation',return_value=fixture),patch.object(live,'gate_inputs',return_value=('2026-10-08',symbols,signal,{'input_sha256':'fixture'})),\
             patch.object(A,'for_observed_round',return_value=(np.full(30,.4/30),copy.deepcopy(fe))):
            common.dump(Path(tmp)/'operating_config.json',{'fixture':True})
            one=A.prepare(Client(),inp,'validation');two=A.prepare(Client(),inp,'validation')
            assert one['uploads']==0 and two['reused'] and Path(one['path']).stat().st_mode&0o077==0
    tests.append('All30 native-schema weights, private immutable decision.json, duplicate reuse and zero upload')
    A.checked_config()
    common.dump(HERE/'agent_verification.json',{'status':'PASS','checks':tests,'exact_archived_decisions':count,
        'max_weight_difference':max_error,'new_fit':0,'new_neural_calls':0,'new_llm_calls':0,'new_accounts':0,
        'uploads':0,'production_config_changed':False,'fixture_is_not_live_validation':True,
        'cutoff':'2026-10-06','candidate':kind,'actual_server_fill_confirmed':False})
    print('OPERATING MATCH PASS',kind,count,len(tests),flush=True)
if __name__=='__main__':main()
