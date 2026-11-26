"""Operating/replay equivalence and native preparation checks; no network or new accounts."""
import copy,datetime as dt
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import agent as A
from study import HERE,common,replay
import live

def main():
    tests=[];checked=0;largest=0.
    cache={}
    for p in sorted((HERE/'accounts').glob('SLEEVE_20261005_*/rounds.json')):
        summary=common.read(p.parent/'summary.json');year=summary['year']
        if year not in cache:
            z,signals,win=replay.source(year);cache[year]=(z,signals,{str(d):i for i,d in enumerate(z['origins'])})
        z,signals,origin=cache[year]
        for r in common.read(p):
            if not r['policy'].get('decision_day') or r['target_weights'] is None:continue
            if r['policy']['action'] not in ('SLEEVE_TARGET','RESERVE_BREACH_RISK_REPAIR'):continue
            day=r['day'];px=z['lastclose'][origin[day]];q=np.array(r['shares_before']);held=q!=0
            nav=r['cash_before']+np.dot(q[held],px[held]);old=q*px/nav
            portfolio={'cash':r['cash_before'],'positions':dict(zip(z['symbols'].tolist(),q.tolist()))}
            observed,account=A.account_at_prior_close(portfolio,z['symbols'].tolist(),px)
            assert np.array_equal(old,observed) and account['past_price_nav']==nav
            S=replay.prediction(year,20261005,day)
            w,d=A.decide(S,old,signals[day],nav)
            assert w is not None
            error=float(np.max(abs(w-np.array(r['target_weights']))));largest=max(largest,error)
            assert error==0,'Operating allocation differs from measured account'
            checked+=1
            if checked>=20:break
        if checked>=20:break
    assert checked==20
    tests.append('Twenty archived active decisions exactly match operating weights')
    old=np.full(30,.25/30);S=np.random.default_rng(75).normal(.001,.01,(100,30));signal={'valid':True,'binary_cap':1}
    w,d=A.decide(S,old,signal,1e6,llm_record={'risk_code':'0'})
    outage,od=A.decide(S,old,signal,1e6,llm_record=None)
    hostile,hd=A.decide(S,old,signal,1e6,llm_record={'weights':[1]*30,'risk_code':'2'})
    assert np.array_equal(w,outage) and np.array_equal(w,hostile)
    tests.append('LLM success, outage and arbitrary weight suggestion cannot alter orders')
    w,d=A.decide(None,old,dict(signal,binary_cap=0),1e6)
    assert np.array_equal(w,np.zeros(30));tests.append('Known emergency exit works even without forecast')
    w,d=A.decide(None,old,signal,1e6);assert w is None
    tests.append('Unknown forecast cannot create a profit-seeking order')
    w,d=A.decide(S,old,signal,1e6,round_number=2);assert w is None
    tests.append('Intraday quantity HOLD bypasses inference/allocation')
    inp=HERE.parent/'div_validation_ready_v1_20261007/inputs/rebuilt_latest'
    obs=common.read(HERE.parent/'div_operational_v1_20261007/private/preflight_private.json')
    w,e=A.from_snapshot(inp,obs['portfolio'],dt.datetime.now(dt.timezone.utc))
    assert e['forecast']['status']=='VERIFIED_EXACT_INPUT_CACHED_FORECAST'
    assert e['input_contract']['target_Y_present'] is False and e['llm']['hosted_api_calls']==0
    tests.append('Actual saved Oct6 input and server holdings reconcile with exact cached prediction and hosted evidence')
    from kit.config import load_schedule
    row=next(r for r in load_schedule()['rounds'] if r['id']=='validation-2026-10-08-r1')
    fake=dict(obs,round=row,round_state={'decisions':[]},as_of='2026-10-08T12:00:00Z')
    try:A.for_observed_round(inp,fake)
    except ValueError:tests.append('Actual Oct6 snapshot rejected for Oct8 validation')
    else:raise AssertionError('Stale session accepted')
    fake['as_of']=row['deadline']
    try:A.for_observed_round(inp,fake)
    except ValueError:tests.append('Exclusive deadline rejected')
    else:raise AssertionError('Deadline accepted')
    with np.load(inp/'neural_inputs.npz') as f:symbols=f['symbols'].tolist()
    p=A.native_payload(np.full(30,.5/30),symbols,'FIXTURE_TEAM','FIXTURE_TOKEN','validation',row['id'])
    assert len(p['weights'])==30 and set(p['weights'])==set(symbols)
    try:A.native_payload(None,symbols,'FIXTURE_TEAM','FIXTURE_TOKEN','validation',row['id'])
    except ValueError:tests.append('HOLD never becomes a decision-weight file')
    else:raise AssertionError('HOLD payload accepted')
    # Test native preparation and immutable reuse with explicitly controlled slot/inference fixtures.
    class FakeClient:
        creds={'team_id':'FIXTURE_TEAM','team_token':'FIXTURE_TOKEN'}
    fixture=dict(fake,as_of='2026-10-08T12:00:00Z')
    fe={'policy':{'action_semantics':'TARGET_WEIGHTS'},'uploads':0}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        with patch.object(A,'HERE',Path(tmp)),patch.object(A,'checked_config',return_value={'policy':'SLEEVE','seed':20261005}),\
             patch.object(live,'observation',return_value=fixture),patch.object(live,'gate_inputs',return_value=('2026-10-08',symbols,signal,{'input_sha256':'fixture-input'})),\
             patch.object(A,'for_observed_round',return_value=(np.full(30,.5/30),copy.deepcopy(fe))):
            common.dump(Path(tmp)/'operating_config.json',{'fixture':True})
            one=A.prepare(FakeClient(),inp,'validation');two=A.prepare(FakeClient(),inp,'validation')
            assert one['uploads']==0 and two['reused'] and Path(one['path']).name=='decision.json'
            assert Path(one['path']).stat().st_mode&0o077==0
    tests.append('Controlled native preparation, private decision.json and no duplicate computation')
    config=A.checked_config();plan=common.read(HERE/'plan.json')
    for p,h in plan['protected'].items():assert common.sha(p)==h
    common.dump(HERE/'agent_verification.json',{'status':'PASS','checks':tests,'count':len(tests),
        'exact_archived_decisions':checked,'maximum_weight_difference':largest,'new_accounts':0,
        'new_fit':0,'new_neural_calls':0,'new_llm_calls':0,'uploads':0,'production_configuration_changed':False,
        'fixture_preparation_is_not_real_live_validation':True,'current_latest_cutoff':'2026-10-06'})
    print('AGENT CHECK PASS',len(tests),'exact measured/operational weights',checked,flush=True)
if __name__=='__main__':main()
