from pathlib import Path
import argparse,json,sys
import numpy as np,pandas as pd
OUTPUT=Path(__file__).resolve().parent;ROOT=OUTPUT.parent/'DeepAries_본대회준비_20261010'
WORKSPACE=ROOT.parents[1];WS=WORKSPACE
VARIANTS=['cash', 'equal31_buy_hold', 'diffolio_LW_RISK25', 'training_prior_risk_1_budget95', 'runtime_baseline', 'runtime_tree', 'runtime_ensemble05', 'runtime_ensemble10', 'runtime_ensemble25', 'runtime_ensemble05_agent', 'runtime_ensemble10_agent', 'runtime_ensemble25_agent', 'runtime_additive25', 'runtime_additive50', 'runtime_additive100', 'runtime_additive25_agent', 'runtime_additive50_agent', 'runtime_additive100_agent', 'runtime_ensemble05_anchor', 'runtime_ensemble10_anchor', 'runtime_rank_ensemble05', 'runtime_rank_ensemble10', 'runtime_rank_ensemble05_agent', 'runtime_rank_ensemble10_agent', 'runtime_rank_additive50_agent', 'runtime_rank_ensemble05_anchor']
def run(variant):
 controls=VARIANTS[:4];folder=WS/'outputs/ICAIF2026_모의대회/agent' if variant in controls else WS/'outputs/DeepAries_지속개선/agent' if variant=='original_submission' else ROOT/'agent';folder=OUTPUT/'runtime/agent' if variant.startswith('runtime_') else folder;sys.path.insert(0,str(folder))
 import torch;torch.set_num_threads(4)
 from policy import Agent,SYMBOLS
 from kit.evaluation import evaluate
 if variant in controls:agent=Agent(variant)
 elif variant=='original_submission':agent=Agent()
 else:
  from candidate_policy import CandidateAgent
  agent=Agent() if variant=='fresh_input' else CandidateAgent(variant)
  from benchmark_inputs import enrich
 def fill(cash,q,px,w):
  before=cash+q@px;lo,hi=0.,before
  for _ in range(60):
   mid=(lo+hi)/2
   if mid+.001*abs(w*mid-q*px).sum()>before:hi=mid
   else:lo=mid
  post=(lo+hi)/2;nq=w*post/px;gross=float(abs((nq-q)*px).sum());fee=.001*gross;nc=float(cash-(nq-q)@px-fee)
  assert nc>-1e-7
  return max(0,nc),nq,gross,fee
 if variant=='llm_regime_bounded25':
  import llm_signal
  original_blend=llm_signal.blending_weights
  llm_signal.blending_weights=lambda signal,default=.25:np.minimum(original_blend(signal,default),.25)
 details=json.loads((ROOT/'private/validation_round_details.json').read_text());ledger=json.loads((ROOT/'private/validation_ledger.json').read_text());metric=json.loads((ROOT/'private/validation_metrics.json').read_text());details.sort(key=lambda d:d['round']['execution_time'])
 price=[np.array([float(d['snapshot']['positions'][s]['reference_price']) for s in SYMBOLS]) for d in details]
 final=np.array([float(next(h['reference_price'] for h in ledger['holdings'] if h['symbol']==s)) for s in SYMBOLS])
 daily=pd.read_csv(ROOT/'agent/context/daily_history.csv');close8=daily[daily.session_date=='2026-10-08'].set_index('symbol').loc[SYMBOLS,'close'].to_numpy(float)
 traces={p.parent.name:json.loads(p.read_text())['observation'] for p in (WS/'outputs/DeepAries_지속개선/agent/manual_private/validation/rounds').glob('*/trace.json')}
 z=np.load(WS/'work/twelve_mock/validation_comparison_20261010/neural_inputs.npz');origins=z['origins'].tolist();signals=json.loads((WS/'work/twelve_mock/validation_comparison_20261010/signals.json').read_text())
 cash=1e6;q=np.zeros(30);periods=[];marks={details[0]['round']['execution_time']:1e6};out=[];exposure=[]
 for j,d in enumerate(details):
  r=d['round'];rid=r['id'];before=float(cash+q@price[j]);gross=fee=0.;action='HOLD';answer=None
  if rid in traces:
   o=dict(traces[rid],cash=cash,shares=q.tolist(),decision_clock=j);day=o['session_date'];k=origins.index(day)
   if variant=='diffolio_LW_RISK25':o.update(diffolio_asset=z['asset'][k].tolist(),diffolio_macro=z['market'][k].tolist(),diffolio_lastclose=z['lastclose'][k].tolist(),diffolio_signal=signals[day])
   if variant not in controls+['original_submission']:o=enrich(o,ROOT/'agent/context')
   if variant in ['llm_regime_h7','llm_regime_bounded25']:o['llm_signal']=json.loads((ROOT/'validation_llm'/f'{day}.json').read_text())
   answer=agent.decide(o);action=answer['action']
   if action=='TRADE':cash,q,gross,fee=fill(cash,q,price[j],np.array([answer['weights'][s] for s in SYMBOLS]))
  endpoint=price[j+1] if j<13 else final;nav=float(cash+q@endpoint);period=metric['periods'][j]
  periods.append(dict(start_time=period['start_time'],end_time=period['end_time'],nav_before=before,nav_after_period=nav,traded_notional=gross));marks[period['end_time']]=nav
  if j==6:marks['2026-10-08T20:00:00+00:00']=float(cash+q@close8)
  exposure.append(float(q@price[j]/(cash+q@price[j])));out.append(dict(round_id=rid,action=action,observation_available=rid in traces,cash=cash,shares=q.tolist(),fee=fee,traded_notional=gross,decision_detail={} if answer is None else {k:v for k,v in answer.get('detail',{}).items() if k.startswith('ensemble') or k in ('predicted_returns','actual_stock_budget_limit','actual_asset_cap')}))
 inp=dict(initial_nav=1e6,completed_periods=14,scheduled_periods=14,provisional=False,periods=periods,valuation_points=[dict(as_of=t,nav=v) for t,v in sorted(marks.items(),key=lambda a:pd.Timestamp(a[0]))]);m=evaluate(inp)
 result=dict(policy=variant,scenario='actual_validation_dates_replay',**{k:float(v) for k,v in m['metrics'].items()},total_fees=sum(x['fee'] for x in out),trade_rounds=sum(x['traded_notional']>1e-6 for x in out),average_stock_exposure=float(np.mean(exposure)),missing_observation_rounds=['validation-2026-10-08-r2'],execution_and_return_endpoint_prices='official',oct8_drawdown_close='Twelve Data; organizer equality not verified for all30',diffolio_macro_2026_refreshed=False,uploads=0)
 path=OUTPUT/'experiments/actual_validation_dates_replay'/variant;path.mkdir(parents=True,exist_ok=True)
 for name,value in [('summary',result),('ledger',out),('metrics_input',inp),('metrics',m)]: (path/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
 print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--variant',choices=VARIANTS,required=True);a=p.parse_args();run(a.variant)
