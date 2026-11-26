"""Same price/fee engine for all candidates. Every result is retrospective."""
from pathlib import Path
import argparse,json,sys,subprocess,hashlib
import numpy as np
import pandas as pd
OUTPUT=Path(__file__).resolve().parent;ROOT=OUTPUT.parent/'DeepAries_본대회준비_20261010'
WORKSPACE=ROOT.parents[1]
VARIANTS=['cash', 'equal31_buy_hold', 'diffolio_LW_RISK25', 'training_prior_risk_1_budget95', 'original_submission', 'fresh_input', 'fresh_covariance', 'nonlinear_h7_b10_absolute', 'nonlinear_h7_b10_rank', 'nonlinear_h7_b25_absolute', 'nonlinear_h7_b25_rank', 'nonlinear_h7_b50_absolute', 'nonlinear_h7_b50_rank', 'nonlinear_h35_b10_absolute', 'nonlinear_h35_b10_rank', 'nonlinear_h35_b25_absolute', 'nonlinear_h35_b25_rank', 'nonlinear_h35_b50_absolute', 'nonlinear_h35_b50_rank', 'nonlinear_h7_b25_residual_daily', 'nonlinear_h7_b50_residual_daily', 'nonlinear_h35_b25_residual_daily', 'nonlinear_h35_b50_residual_daily', 'nonlinear_h35_b10_absolute_daily', 'nonlinear_h35_b10_rank_daily', 'nonlinear_h35_b25_absolute_daily', 'nonlinear_h35_b25_rank_daily', 'nonlinear_h35_b50_absolute_daily', 'nonlinear_h35_b50_rank_daily', 'llm2_h7_b25_residual_daily', 'llm2_h35_b25_residual_daily', 'deterministic_h7_b25_residual_daily', 'deterministic_h35_b25_residual_daily', 'rankencoder_b10_absolute', 'rankencoder_b10_residual', 'rankencoder_b25_absolute', 'rankencoder_b25_residual', 'rankencoder_b50_absolute', 'rankencoder_b50_residual', 'horizon_5', 'horizon_20', 'horizon_dynamic', 'ppo_s21_e16', 'ppo_s21_e32', 'ppo_s21_e48', 'ppo_s21_e64', 'ppo_s22_e16', 'ppo_s22_e32', 'ppo_s22_e48', 'ppo_s22_e64', 'rankencoder_b10_h20_absolute', 'rankencoder_b10_h20_residual', 'rankencoder_b25_h20_absolute', 'rankencoder_b25_h20_residual', 'rankencoder_b50_h20_absolute', 'rankencoder_b50_h20_residual', 'ranktree_h7_g50', 'ranktree_h7_g100', 'ranktree_h7_g200', 'ranktree_h35_g50', 'ranktree_h35_g100', 'ranktree_h35_g200', 'llm3_h7_b25_residual_daily', 'llm3_h35_b25_residual_daily', 'anchor_b25_h1_absolute', 'anchor_b25_h1_residual', 'anchor_b25_h5_absolute', 'anchor_b25_h5_residual', 'anchor_b25_h20_absolute', 'anchor_b25_h20_residual', 'anchor_b50_h1_absolute', 'anchor_b50_h1_residual', 'anchor_b50_h5_absolute', 'anchor_b50_h5_residual', 'anchor_b50_h20_absolute', 'anchor_b50_h20_residual', 'anchor_b25_h1_assimilated_absolute', 'anchor_b25_h1_assimilated_residual', 'anchor_b25_h5_assimilated_absolute', 'anchor_b25_h5_assimilated_residual', 'anchor_b25_h20_assimilated_absolute', 'anchor_b25_h20_assimilated_residual', 'anchor_b50_h1_assimilated_absolute', 'anchor_b50_h1_assimilated_residual', 'anchor_b50_h5_assimilated_absolute', 'anchor_b50_h5_assimilated_residual', 'anchor_b50_h20_assimilated_absolute', 'anchor_b50_h20_assimilated_residual', 'allocationrisk_1', 'allocationrisk_2', 'allocationrisk_4', 'allocationrisk_8', 'allocationridge_0.001', 'allocationridge_0.002', 'allocationridge_0.004', 'recentprior_b10_frozen', 'recentprior_b10_rolling', 'recentprior_b25_frozen', 'recentprior_b25_rolling', 'recentprior_b50_frozen', 'recentprior_b50_rolling', 'recentprior_b75_frozen', 'recentprior_b75_rolling', 'consistentprior_b25_frozen', 'consistentprior_b25_rolling', 'consistentprior_b50_frozen', 'consistentprior_b50_rolling', 'consistentprior_b75_frozen', 'consistentprior_b75_rolling', 'consistentllm_b50_frozen', 'consistentllm_b50_rolling', 'unitprior_b20_frozen', 'unitprior_b20_rolling', 'unitprior_b25_frozen', 'unitprior_b25_rolling', 'unitprior_b30_frozen', 'unitprior_b30_rolling', 'unitprior_b40_frozen', 'unitprior_b40_rolling', 'unitprior_b50_frozen', 'unitprior_b50_rolling', 'precisionprior_frozen', 'precisionprior_rolling', 'meanunits_simple', 'meanunits_lognormal', 'meanunits_lognormal_risk1', 'contract_legacy', 'contract_nomask', 'unitprior_b25_rolling_nomask', 'unitprior_b30_rolling_nomask', 'precisionprior_rolling_nomask', 'unitprior_b20_rolling_m5', 'unitprior_b20_rolling_m10', 'unitprior_b20_rolling_m20', 'unitprior_b20_rolling_m30', 'unitprior_b25_rolling_m5', 'unitprior_b25_rolling_m10', 'unitprior_b25_rolling_m20', 'unitprior_b25_rolling_m30', 'unitprior_b20_rolling_matched_r0', 'unitprior_b20_rolling_matched_r10', 'unitprior_b20_rolling_matched_r20', 'unitprior_b20_rolling_matched_r40', 'unitprior_b20_rolling_matched_r80', 'unitprior_b25_rolling_matched_r0', 'unitprior_b25_rolling_matched_r10', 'unitprior_b25_rolling_matched_r20', 'unitprior_b25_rolling_matched_r40', 'unitprior_b25_rolling_matched_r80', 'unitprior_b20_rolling_cov25_w60', 'unitprior_b20_rolling_cov25_w126', 'unitprior_b20_rolling_cov50_w60', 'unitprior_b20_rolling_cov50_w126', 'unitprior_b20_rolling_cov100_w60', 'unitprior_b20_rolling_cov100_w126', 'unitprior_b25_rolling_cov25_w60', 'unitprior_b25_rolling_cov25_w126', 'unitprior_b25_rolling_cov50_w60', 'unitprior_b25_rolling_cov50_w126', 'unitprior_b25_rolling_cov100_w60', 'unitprior_b25_rolling_cov100_w126', 'original_exact', 'unitprior_b20_rolling_exact', 'unitprior_b25_rolling_exact', 'unitprior_b25_rolling_gateh5', 'unitprior_b25_rolling_gateh20', 'unitprior_b25_rolling_rot10', 'unitprior_b25_rolling_rot30', 'unitprior_b25_rolling_rot100', 'unitprior_b25_rolling_cov25_w126_rot10', 'unitprior_b25_rolling_cov25_w126_rot30', 'unitprior_b25_rolling_cov25_w126_rot100', 'unitprior_b25_rolling_risk1', 'unitprior_b25_rolling_risk2', 'unitprior_b25_rolling_risk4', 'unitprior_b25_rolling_cov25_w126_risk1', 'unitprior_b25_rolling_cov25_w126_risk2', 'unitprior_b25_rolling_cov25_w126_risk4', 'unitprior_b25_rolling_budget90', 'unitprior_b25_rolling_budget95', 'unitprior_b25_rolling_cov25_w126_budget90', 'unitprior_b25_rolling_cov25_w126_budget95', 'unitprior_b20_rolling_cov25_w126_exposureb50', 'unitprior_b20_rolling_cov25_w126_exposureb75', 'unitprior_b25_rolling_cov25_w126_exposureb50', 'unitprior_b25_rolling_cov25_w126_exposureb75']

VARIANTS += ['unitprior_b15_rolling_matched_r0', 'unitprior_b30_rolling_matched_r0', 'unitprior_b20_rolling_cov25_w126_matched_r0', 'unitprior_b25_rolling_cov25_w126_matched_r0']

def run(variant):
    controls=VARIANTS[:4]
    agent_dir=WORKSPACE/'outputs/ICAIF2026_모의대회/agent' if variant in controls else WORKSPACE/'outputs/DeepAries_지속개선/agent' if variant=='original_submission' else ROOT/'agent'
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
