from pathlib import Path
import argparse,json,sys
import numpy as np,pandas as pd
OUTPUT=Path(__file__).resolve().parent;ROOT=OUTPUT.parent/'DeepAries_본대회준비_20261010'
WORKSPACE=ROOT.parents[1];WS=WORKSPACE
VARIANTS=['cash', 'equal31_buy_hold', 'diffolio_LW_RISK25', 'training_prior_risk_1_budget95', 'runtime_baseline', 'runtime_tree', 'runtime_ensemble05', 'runtime_ensemble10', 'runtime_ensemble25', 'runtime_ensemble05_agent', 'runtime_ensemble10_agent', 'runtime_ensemble25_agent', 'runtime_additive25', 'runtime_additive50', 'runtime_additive100', 'runtime_additive25_agent', 'runtime_additive50_agent', 'runtime_additive100_agent', 'runtime_ensemble05_anchor', 'runtime_ensemble10_anchor', 'runtime_rank_ensemble05', 'runtime_rank_ensemble10', 'runtime_rank_ensemble05_agent', 'runtime_rank_ensemble10_agent', 'runtime_rank_additive50_agent', 'runtime_rank_ensemble05_anchor']
def run(variant):
    controls=VARIANTS[:4]
    agent_dir=WORKSPACE/'outputs/ICAIF2026_모의대회/agent' if variant in controls else WORKSPACE/'outputs/DeepAries_지속개선/agent' if variant=='original_submission' else ROOT/'agent'
    if variant.startswith('runtime_'):agent_dir=OUTPUT/'runtime/agent'
    sys.path.insert(0,str(agent_dir))
    import torch
    torch.set_num_threads(4)
    from policy import Agent,SYMBOLS
    from kit.evaluation import evaluate
    if variant in controls:agent_factory=lambda:Agent(variant)
    elif variant=='original_submission':agent_factory=lambda:Agent()
    else:
        from candidate_policy import CandidateAgent
        agent_factory=(lambda:Agent()) if variant=='fresh_input' else (lambda:CandidateAgent(variant))
    if variant=='llm_regime_bounded25':
        import llm_signal
        original_blend=llm_signal.blending_weights
        llm_signal.blending_weights=lambda signal,default=.25:np.minimum(original_blend(signal,default),.25)
    snapshots=json.loads((WORKSPACE/'work/deeparies_joint_v2/mock/snapshots.json').read_text())
    data=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007')
    bulk=data/'twelvedata_user_runs/20261008T081847404121Z_collect'
    rows=lambda p:[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    schedule=rows(data/'round_schedule.jsonl');prices={};closes={}
    for r in rows(bulk/'evaluation_future_pricestore/exactexecutionpanel.jsonl'):
        if r['status']=='success' and r['price_open_1m'] is not None:prices.setdefault(r['round_id'],{})[r['symbol']]=r['price_open_1m']
    for r in rows(bulk/'evaluation_future_pricestore/sessionclosepanel.jsonl'):closes.setdefault(r['session_date'],{})[r['symbol']]=r['vendor_daily_close']
    clock={r['round_id']:i for i,r in enumerate(schedule)};results=[]
    if variant not in controls+['original_submission']:
        from benchmark_inputs import enrich
    def fill(cash,q,px,w):
        before=cash+q@px;lo,hi=0.,before
        for _ in range(60):
            mid=(lo+hi)/2
            if mid+.001*abs(w*mid-q*px).sum()>before:hi=mid
            else:lo=mid
        post=(lo+hi)/2;nq=w*post/px;gross=float(abs((nq-q)*px).sum());fee=.001*gross
        nc=float(cash-(nq-q)@px-fee);assert nc>-1e-7
        return max(0,nc),nq,gross,fee
    for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled']:
        selected=[r for r in schedule if len(prices.get(r['round_id'],{}))==30 and (scenario!='complete_11_sessions' or r['session_date']>='2026-09-23')]
        agent=agent_factory();cash=1e6;q=np.zeros(30);periods=[];ledger=[];points={selected[0]['execution_utc']:1e6};exposure=[]
        for j,r in enumerate(selected):
            o=dict(snapshots[r['round_id']],cash=cash,shares=q.tolist(),decision_clock=clock[r['round_id']])
            if variant not in controls+['original_submission']:o=enrich(o,ROOT/'agent/context')
            if variant in ['llm_regime_h7','llm_regime_bounded25']:
                o['llm_signal']=json.loads((ROOT/'llm_experiment'/f"{o['session_date']}.json").read_text())
                if o['llm_signal'].get('status')!='ok':raise ValueError('Actual successful LLM output required for LLM performance comparison')
            answer=agent.decide(o);px=np.array([prices[r['round_id']][s] for s in SYMBOLS]);before=float(cash+q@px);gross=fee=0.
            if answer['action']=='TRADE':
                w=np.array([answer['weights'][s] for s in SYMBOLS]);assert w.min()>=0 and w.max()<=.3 and w.sum()<=1+1e-12
                cash,q,gross,fee=fill(cash,q,px,w)
            last=j==len(selected)-1
            if last:et=pd.Timestamp(r['session_close_et']).tz_convert('UTC').isoformat();ep=np.array([closes[r['session_date']][s] for s in SYMBOLS])
            else:et=selected[j+1]['execution_utc'];ep=np.array([prices[selected[j+1]['round_id']][s] for s in SYMBOLS])
            end=float(cash+q@ep);points[et]=end
            if last or selected[j+1]['session_date']!=r['session_date']:
                points[pd.Timestamp(r['session_close_et']).tz_convert('UTC').isoformat()]=float(cash+q@np.array([closes[r['session_date']][s] for s in SYMBOLS]))
            periods.append(dict(start_time=r['execution_utc'],end_time=et,nav_before=before,nav_after_period=end,traded_notional=gross))
            exposure.append(float(q@px/(cash+q@px)));ledger.append(dict(round_id=r['round_id'],action=answer['action'],weights=answer['weights'],cash=cash,shares=q.tolist(),fee=fee,decision_detail={k:v for k,v in answer.get('detail',{}).items() if k.startswith('ensemble') or k in ('predicted_returns','actual_stock_budget_limit','actual_asset_cap')},**periods[-1]))
        inp=dict(periods=periods,valuation_points=[dict(as_of=t,nav=v) for t,v in sorted(points.items(),key=lambda p:pd.Timestamp(p[0]))],initial_nav=1e6,completed_periods=len(periods),scheduled_periods=len(periods),provisional=False)
        metrics=evaluate(inp);summary=dict(policy=variant,scenario=scenario,**{k:float(v) for k,v in metrics['metrics'].items()},total_fees=sum(l['fee'] for l in ledger),trade_rounds=sum(l['action']=='TRADE' for l in ledger),average_stock_exposure=float(np.mean(exposure)),completed_periods=len(periods),uploads=0)
        folder=OUTPUT/'experiments'/scenario/variant;folder.mkdir(parents=True,exist_ok=True)
        for name,v in [('ledger',ledger),('metrics_input',inp),('metrics',metrics),('summary',summary)]: (folder/f'{name}.json').write_text(json.dumps(v,indent=2)+'\n')
        results.append(summary);print(json.dumps(summary),flush=True)
    return results

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--variant',choices=VARIANTS,required=True);a=p.parse_args();run(a.variant)
