"""Independent checks of real saved pilot ledgers and causal model inputs."""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import local_agent as agent

HERE=Path(__file__).resolve().parent

def main():
    s=json.loads((HERE/'pilot_summary.json').read_text())
    prep=json.loads((HERE/'prepared.json').read_text())
    train=json.loads((HERE/'training.json').read_text())
    assert agent.fingerprints()==prep['protected_sha256']
    assert prep['training_endpoint_max_day']<='2023-12-31'
    assert prep['scaler_fit_max_day']<='2023-12-31'
    assert train['actual_steps']<=32768 and train['fit_count']==1
    assert train['initial_policy_sha256']!=train['trained_policy_sha256']
    assert agent.sha(HERE/'ppo.zip')==train['checkpoint_sha256']
    r=agent.load_replay();arrays=np.load(HERE/'prepared.npz')
    maxerr=0.;metrics={};rows_checked=0;valid_llm=0;real_llm=0
    marks=pd.read_csv(HERE/'valuation_points.csv')
    for candidate in ['cash','equal_weight_buy_hold','ppo','ppo_qwen3']:
        log=pd.read_csv(HERE/'results'/candidate/'ledger.csv',keep_default_na=False)
        summary=json.loads((HERE/'results'/candidate/'summary.json').read_text())
        last_cash=1e6;last_q=np.zeros(30);returns=[];turnovers=[];fees=0.
        for row in log.to_dict('records'):
            q0=np.array(json.loads(row['shares_before']));q1=np.array(json.loads(row['shares_after']))
            p=np.array(json.loads(row['execution_prices']));endp=np.array(json.loads(row['endpoint_prices']))
            assert np.allclose(q0,last_q,rtol=0,atol=1e-10) and abs(row['cash_before']-last_cash)<1e-7
            before=row['cash_before']+math.fsum(float(x*y) for x,y in zip(q0,p))
            gross=math.fsum(abs(float((b-a)*v)) for a,b,v in zip(q0,q1,p))
            fee=.001*gross
            expected_cash=row['cash_before']-math.fsum(float((b-a)*v) for a,b,v in zip(q0,q1,p))-fee
            after=row['cash_after']+math.fsum(float(x*y) for x,y in zip(q1,p))
            end=row['cash_after']+math.fsum(float(x*y) for x,y in zip(q1,endp))
            err=max(abs(before-row['nav_before']),abs(fee-row['fee']),abs(gross-row['gross_notional']),
                abs(expected_cash-row['cash_after']),abs(after-row['nav_after_fee']),abs(end-row['endpoint_nav']),abs(after-before+fee))
            maxerr=max(maxerr,err);assert err<1e-6
            assert row['cash_after']>=-1e-6 and (q1>=0).all()
            if row['target_weights']:
                w=np.array(json.loads(row['target_weights']));agent.validate_weights(w)
                assert np.allclose(q1*p/after,w,atol=1e-11,rtol=0)
            else: assert np.array_equal(q0,q1) and fee==0
            if row['round']!=1:assert np.array_equal(q0,q1)
            # Logged quotes must be the real original Parquet replay prices.
            idx=r.labels.get_loc(pd.Timestamp(row['time']))
            assert np.array_equal(p,r.values[idx,:,0])
            final=row['time']==log.iloc[-1]['time']
            assert np.array_equal(endp,r.values[idx,:,3] if final else r.values[idx+1,:,0])
            returns.append(end/before-1);turnovers.append(gross/before);fees+=fee
            last_cash=row['cash_after'];last_q=q1;rows_checked+=1
        rr=np.array(returns);mean=float(rr.mean())
        sd=math.sqrt(math.fsum((float(x)-mean)**2 for x in rr)/(len(rr)-1))
        v=np.r_[1e6,marks[marks.candidate==candidate].sort_values('time',kind='stable').nav.to_numpy()]
        peak=v[0];mdd=0.
        for value in v:peak=max(peak,value);mdd=max(mdd,(peak-value)/peak)
        independently={'net_cumulative_return':end/1e6-1,'sharpe_proxy':42*mean/sd if sd else 0.,
            'maximum_drawdown_proxy':mdd,'average_turnover_proxy':math.fsum(turnovers)/len(turnovers),'fees_usd':fees}
        for k,value in independently.items():assert abs(value-summary[k])<1e-7,(candidate,k,value,summary[k])
        metrics[candidate]=independently
    # Causal perturbation: future prices cannot change that day's input or action.
    model=agent.PPO.load(HERE/'ppo.zip',device='cpu')
    i=next(int(i) for i in arrays['daily'] if r.days[i]==prep['pilot_days'][0]);j=list(arrays['daily']).index(i)
    cash=700000.;q=np.arange(30,dtype=float)
    raw0=r.feature(i)[agent.REPLAY.NUMERIC[:-1]].to_numpy().reshape(-1)
    obs0=agent.obs_for(r,i,arrays['features'][j],cash,q)
    risk0=agent.risk_payload(r,i,np.full(30,.02),cash,q)
    action0=model.predict(obs0,deterministic=True)[0]
    cutoff=pd.Timestamp(r.days[i]+' 09:09').tz_localize('America/New_York')
    future=r.completions>=cutoff
    r.values[future,:,:4]*=3.14159;r.values[future,:,4]*=7.
    raw1=r.feature(i)[agent.REPLAY.NUMERIC[:-1]].to_numpy().reshape(-1)
    obs1=agent.obs_for(r,i,arrays['features'][j],cash,q)
    risk1=agent.risk_payload(r,i,np.full(30,.02),cash,q)
    action1=model.predict(obs1,deterministic=True)[0]
    assert np.array_equal(raw0,raw1) and np.array_equal(obs0,obs1) and risk0==risk1 and np.array_equal(action0,action1)
    bad=['{"risk_mode":"normal","risk_mode":"defensive","reason_codes":["BASELINE"]}',
        '{"risk_mode":"normal","reason_codes":["BASELINE"],"weights":[1]}',
        '{"risk_mode":"normal","reason_codes":["BUY_AAPL"]}', 'not JSON']
    for raw in bad:
        try:agent.parse_risk(raw)
        except (ValueError,TypeError):pass
        else:raise AssertionError('Malformed risk reply accepted')
    numeric=np.full(30,1/30)
    defensive={'status':'VALID','parsed':{'risk_mode':'defensive','reason_codes':['HIGH_VOLATILITY']}}
    capped,_=agent.apply_risk(numeric,defensive);assert capped.sum()<=.25+1e-12
    fallback,_=agent.apply_risk(numeric,{'status':'NUMERIC_FALLBACK'});assert np.array_equal(fallback,numeric)
    for p in sorted((HERE/'results/ppo_qwen3').glob('llm_*.json')):
        call=json.loads(p.read_text());assert call['actual_local_inference'] and call['actual_hosted_api_calls']==0
        assert '2024' not in call['request'][1]['content'] and 'AAPL' not in call['request'][1]['content']
        real_llm+=1
        if call['status']=='VALID':assert agent.parse_risk(call['raw_response'])==call['parsed'];valid_llm+=1
    assert real_llm==s['real_local_llm_calls']<=15 and valid_llm>0
    assert s['uploads']==0 and s['hosted_api_calls']==0
    result={'status':'PASS','independent_ledger_rows':rows_checked,'max_independent_ledger_error_usd':maxerr,
        'real_local_qwen_calls':real_llm,'valid_local_qwen_responses':valid_llm,
        'train_only_scaler_and_reward_cutoff':True,'future_price_perturbation_preserves_model_inputs_action_and_risk_input':True,
        'R2_R7_hold_actual_shares':True,'cost_aware_weight_targets':True,'initial_purchase_fee_included':True,
        'malformed_llm_fallback_and_cap_checks':True,'protected_files_unchanged':True,
        'hosted_api_calls':0,'competition_uploads':0,'performance_qualification':False,'metrics':metrics}
    agent.dump(HERE/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='metrics'},indent=2))

if __name__=='__main__':main()
