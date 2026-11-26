"""Independent accounting/clock/formula checks; no fit or extra financial account."""
import numpy as np,pandas as pd
from study import HERE,common,replay
def metrics(rows,marks):
    ret=np.array([r['end_nav']/r['pre_nav']-1 for r in rows]);sd=ret.std(ddof=1)
    vals={m['time']:m['nav'] for m in marks};v=np.array([1e6]+[vals[t] for t in sorted(vals)])
    return {'CR':rows[-1]['end_nav']/1e6-1,'Sharpe':42*ret.mean()/sd if sd else 0.,
       'MDD':float(np.max((np.maximum.accumulate(v)-v)/np.maximum.accumulate(v))),
       'turnover':float(sum(r['gross']/r['pre_nav'] for r in rows)/len(rows))}
def main():
    money=error=0.;rounds=0;cnt=0;failure=0;references={};causal=0
    for folder in sorted((HERE/'accounts').iterdir()):
        for n,h in common.read(folder/'sealed.json').items():assert common.sha(folder/n)==h
        a=common.read(folder/'rounds.json');m=common.read(folder/'marks.json');s=common.read(folder/'summary.json')
        cash=1e6;q=np.zeros(30)
        year=s['year']
        if year not in references:references[year]=replay.source(year)
        signals=references[year][1]
        for i,r in enumerate(a):
            qb=np.array(r['shares_before']);qa=np.array(r['shares']);p=np.array(r['execution_prices']);d=qa-qb
            assert np.array_equal(q,qb) and cash==r['cash_before']
            gross=np.sum(np.abs(d*p));fee=.001*gross
            e=max(abs(gross-r['gross']),abs(fee-r['fee']),abs(cash+qb@p-r['pre_nav']),
              abs(cash-d@p-fee-r['cash']),abs(r['cash']+qa@np.array(r['endpoint_prices'])-r['end_nav']))
            money=max(money,e);assert e<1e-6 and qa.min()>=0 and r['cash']>=-1e-6
            if r['target_weights'] is None:assert gross==0 and np.array_equal(qa,qb)
            else:
                w=np.array(r['target_weights']);assert w.min()>=0 and w.max()<=.3 and w.sum()<=1+1e-14
                assert np.max(np.abs(qa*p/(r['pre_nav']-fee)-w))<1e-10
            if r['policy'].get('decision_day'):
                assert r['policy']['signal_end']<r['day'] and r['policy']['future_label_read'] is False
                assert r['policy'].get('future_execution_price_used',False) is False
                causal+=1
                if signals[r['day']]['binary_cap']==0:assert qa.sum()==0
            if i>0:assert abs(a[i-1]['end_nav']-r['pre_nav'])<1e-6
            if r['action']=='INTRADAY_QUANTITY_HOLD':assert np.array_equal(qb,qa)
            cash=r['cash'];q=qa;failure+=int(r['policy'].get('solver_failed',False))
        own=metrics(a,m);e=max(abs(own[k]-s[k]) for k in own);error=max(error,e);assert e<1e-10
        rounds+=len(a);cnt+=1
    plan=common.read(HERE/'plan.json')
    for p,h in plan['protected'].items():assert common.sha(p)==h,p
    freeze=common.read(HERE/'selection_freeze.json')
    for n,h in freeze['sources'].items():assert common.sha(HERE/n)==h,n
    state=common.read(HERE/'execution.json');assert state['accounts']==cnt
    for stage in ('development','final'):
        for seed in common.SEEDS:
            v=common.read(common.MODEL/'mean_heads'/f'{stage}_{seed}'/'completed.json')
            assert v['future_label_perturbation_invariant']
            assert v['max_label_end']<=('2023-12-31' if stage=='development' else '2024-12-31')
    result={'status':'PASS','accounts':cnt,'rounds':rounds,'max_money_error_usd':money,'max_metric_error':error,
      'causal_decisions_checked':causal,'optimizer_failure_days':failure,'protected_files':len(plan['protected']),
      'fits':0,'new_neural_forecasts':0,'new_llm_calls':0,'uploads':0,'production_changed':False,
      'verification_by_separate_calculation_same_agent':True,'external_reviewer':False}
    common.dump(HERE/'verification.json',result);print('AUDIT',result,flush=True)
if __name__=='__main__':main()
