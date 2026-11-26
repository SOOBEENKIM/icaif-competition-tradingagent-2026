"""Same price/fee engine for all candidates. Every result is retrospective."""
from pathlib import Path
import argparse,json,sys,subprocess,hashlib
import numpy as np
import pandas as pd
OUTPUT=Path(__file__).resolve().parent;ROOT=OUTPUT.parent/'DeepAries_본대회준비_20261010'
WORKSPACE=ROOT.parents[1]
VARIANTS=['cash', 'equal31_buy_hold', 'diffolio_LW_RISK25', 'training_prior_risk_1_budget95', 'original_submission', 'current_verified_candidate', 'unitprior_b20_rolling_cov25_w60_budget95', 'unitprior_b20_rolling_cov25_w126_budget95', 'unitprior_b20_rolling_cov50_w60_budget95', 'unitprior_b20_rolling_cov50_w126_budget95', 'unitprior_b20_rolling_cov100_w60_budget95', 'unitprior_b20_rolling_cov100_w126_budget95', 'unitprior_b25_rolling_cov25_w60_budget95', 'unitprior_b25_rolling_cov25_w126_budget95', 'unitprior_b25_rolling_cov50_w60_budget95', 'unitprior_b25_rolling_cov50_w126_budget95', 'unitprior_b25_rolling_cov100_w60_budget95', 'unitprior_b25_rolling_cov100_w126_budget95', 'unitprior_b30_rolling_cov25_w60_budget95', 'unitprior_b30_rolling_cov25_w126_budget95', 'unitprior_b30_rolling_cov50_w60_budget95', 'unitprior_b30_rolling_cov50_w126_budget95', 'unitprior_b30_rolling_cov100_w60_budget95', 'unitprior_b30_rolling_cov100_w126_budget95']

VARIANTS += ['feeexact_b20_c25_w126', 'feeexact_b25_c25_w126', 'feeexact_b30_c25_w126', 'feeexact_b25_c100_w60', 'rotation_b20_c25_w126_p5', 'rotation_b20_c25_w126_p20', 'rotation_b25_c25_w126_p5', 'rotation_b25_c25_w126_p20', 'rotation_b30_c25_w126_p5', 'rotation_b30_c25_w126_p20', 'margin_b20_c25_w126_p5', 'margin_b20_c25_w126_p20', 'margin_b25_c25_w126_p5', 'margin_b25_c25_w126_p20', 'margin_b30_c25_w126_p5', 'margin_b30_c25_w126_p20']

VARIANTS += ['aligned_h1_b5_free', 'aligned_h1_b10_free', 'aligned_h1_b15_free', 'aligned_h35_b5_free', 'aligned_h35_b10_free', 'aligned_h35_b15_free']

VARIANTS += ['neural_r75_o100', 'neural_r125_o100', 'neural_r100_o50', 'neural_r100_o150', 'neural_r75_o50', 'neural_r125_o50', 'neural_r75_o150', 'neural_r125_o150']

VARIANTS += ['neural_r100_o100', 'neural_r50_o100', 'neural_r75_o100_exact', 'neural_r75_o100_p5_rot', 'neural_r75_o100_p20_rot']

VARIANTS += ['neural_r65_o100', 'neural_r80_o100', 'neural_r90_o100']

VARIANTS += ['neural_r75_o100_p1', 'neural_r75_o100_p2', 'neural_r75_o100_p5']

VARIANTS += ['neural_r75_o100_q1_match', 'neural_r75_o100_q2_match', 'neural_r75_o100_q4_match', 'neural_r100_o100_q1_match', 'neural_r100_o100_q2_match', 'neural_r100_o100_q4_match']

VARIANTS += ['neural_r75_o100_q1_exposure', 'neural_r75_o100_q2_exposure', 'neural_r75_o100_q4_exposure', 'neural_r100_o100_q1_exposure', 'neural_r100_o100_q2_exposure', 'neural_r100_o100_q4_exposure']

VARIANTS += ['neural_r75_o100_c25_w60', 'neural_r75_o100_c25_w126', 'neural_r75_o100_c50_w60', 'neural_r75_o100_c50_w126', 'neural_r75_o100_c100_w60', 'neural_r75_o100_c100_w126', 'neural_r75_o100_b20_c25_w126', 'neural_r75_o100_b30_c25_w126']

VARIANTS += ['neural_r75_o100_p1_vmargin', 'neural_r75_o100_p2_vmargin', 'neural_r100_o100_p1_vmargin', 'neural_r100_o100_p2_vmargin']

VARIANTS += ['neural_r75_o100_p0.1', 'neural_r75_o100_p0.25', 'neural_r75_o100_p0.5']

VARIANTS += ['neural_r75_o100_units', 'neural_r100_o100_units']

VARIANTS += ['neural_r75_o100_c0_w126', 'neural_r100_o100_c0_w126', 'neural_r75_o100_precision', 'neural_r100_o100_precision']

VARIANTS += ['neural_r75_o100_c12.5_w126', 'neural_r75_o100_c37.5_w126']

VARIANTS += ['neural_r75_o100_u94', 'neural_r75_o100_u96', 'neural_r100_o100_u94', 'neural_r100_o100_u96']

VARIANTS += ['neural_r75_o100_u94_prox', 'neural_r75_o100_prox', 'neural_r100_o100_prox']

VARIANTS += ['neural_r75_o100_u94.5_prox', 'neural_r75_o100_u94.9_prox', 'neural_r100_o100_u94.9_prox']

VARIANTS += ['runtime_selected_deterministic', 'runtime_selected_llm']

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
            exposure.append(float(q@px/(cash+q@px)));ledger.append(dict(round_id=r['round_id'],action=answer['action'],weights=answer['weights'],fee=fee,**periods[-1]))
        inp=dict(periods=periods,valuation_points=[dict(as_of=t,nav=v) for t,v in sorted(points.items(),key=lambda p:pd.Timestamp(p[0]))],initial_nav=1e6,completed_periods=len(periods),scheduled_periods=len(periods),provisional=False)
        metrics=evaluate(inp);summary=dict(policy=variant,scenario=scenario,**{k:float(v) for k,v in metrics['metrics'].items()},total_fees=sum(l['fee'] for l in ledger),trade_rounds=sum(l['action']=='TRADE' for l in ledger),average_stock_exposure=float(np.mean(exposure)),completed_periods=len(periods),uploads=0)
        folder=OUTPUT/'experiments'/scenario/variant;folder.mkdir(parents=True,exist_ok=True)
        for name,v in [('ledger',ledger),('metrics_input',inp),('metrics',metrics),('summary',summary)]: (folder/f'{name}.json').write_text(json.dumps(v,indent=2)+'\n')
        results.append(summary);print(json.dumps(summary),flush=True)
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=VARIANTS);args=p.parse_args()
    if args.variant:return run(args.variant)
    results=[]
    for name in VARIANTS:
        proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--variant',name],capture_output=True,text=True)
        if proc.returncode:
            # Local scientific code only; this script never receives credentials.
            print(proc.stderr[-1800:],flush=True);raise SystemExit('Candidate failed: '+name)
        print(proc.stdout,flush=True)
        for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled']:
            results.append(json.loads((OUTPUT/'experiments'/scenario/name/'summary.json').read_text()))
        (OUTPUT/'candidate_results.json').write_text(json.dumps(results,indent=2)+'\n')
    directions=dict(cumulative_return=False,sharpe_ratio=False,maximum_drawdown=True,turnover=True)
    ranks=[]
    for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled']:
        f=pd.DataFrame([x for x in results if x['scenario']==scenario])
        for k,asc in directions.items():f[k+'_rank']=f[k].rank(method='average',ascending=asc)
        f['mean_metric_rank']=f[[k+'_rank' for k in directions]].mean(axis=1)
        ranks.extend(f.sort_values('mean_metric_rank').to_dict('records'))
    (OUTPUT/'candidate_ranks.json').write_text(json.dumps(ranks,indent=2)+'\n')
    pd.DataFrame(ranks).to_csv(ROOT/'candidate_ranks.csv',index=False)
if __name__=='__main__':main()
