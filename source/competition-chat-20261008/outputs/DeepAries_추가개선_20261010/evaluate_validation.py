"""Two live-validation dates; all 14 actual execution marks, same fee engine.

Missing R2 observation forces all replay agents HOLD. Oct8 close is Twelve Data
(not independently verified for all30); only maximum drawdown uses that mark.
All return endpoints and final close are official. No news or uploads.
"""
from pathlib import Path
import argparse,json,sys
from decimal import Decimal,getcontext
getcontext().prec=50
import numpy as np,pandas as pd
OUTPUT=Path(__file__).resolve().parent;ROOT=OUTPUT.parent/'DeepAries_본대회준비_20261010';WS=ROOT.parents[1]
VARIANTS=['cash', 'equal31_buy_hold', 'diffolio_LW_RISK25', 'training_prior_risk_1_budget95', 'original_submission', 'fresh_input', 'fresh_covariance', 'nonlinear_h7_b10_absolute', 'nonlinear_h7_b10_rank', 'nonlinear_h7_b25_absolute', 'nonlinear_h7_b25_rank', 'nonlinear_h7_b50_absolute', 'nonlinear_h7_b50_rank', 'nonlinear_h35_b10_absolute', 'nonlinear_h35_b10_rank', 'nonlinear_h35_b25_absolute', 'nonlinear_h35_b25_rank', 'nonlinear_h35_b50_absolute', 'nonlinear_h35_b50_rank', 'nonlinear_h7_b25_residual_daily', 'nonlinear_h7_b50_residual_daily', 'nonlinear_h35_b25_residual_daily', 'nonlinear_h35_b50_residual_daily', 'nonlinear_h35_b10_absolute_daily', 'nonlinear_h35_b10_rank_daily', 'nonlinear_h35_b25_absolute_daily', 'nonlinear_h35_b25_rank_daily', 'nonlinear_h35_b50_absolute_daily', 'nonlinear_h35_b50_rank_daily', 'llm2_h7_b25_residual_daily', 'llm2_h35_b25_residual_daily', 'deterministic_h7_b25_residual_daily', 'deterministic_h35_b25_residual_daily', 'rankencoder_b10_absolute', 'rankencoder_b10_residual', 'rankencoder_b25_absolute', 'rankencoder_b25_residual', 'rankencoder_b50_absolute', 'rankencoder_b50_residual', 'horizon_5', 'horizon_20', 'horizon_dynamic', 'ppo_s21_e16', 'ppo_s21_e32', 'ppo_s21_e48', 'ppo_s21_e64', 'ppo_s22_e16', 'ppo_s22_e32', 'ppo_s22_e48', 'ppo_s22_e64', 'rankencoder_b10_h20_absolute', 'rankencoder_b10_h20_residual', 'rankencoder_b25_h20_absolute', 'rankencoder_b25_h20_residual', 'rankencoder_b50_h20_absolute', 'rankencoder_b50_h20_residual', 'ranktree_h7_g50', 'ranktree_h7_g100', 'ranktree_h7_g200', 'ranktree_h35_g50', 'ranktree_h35_g100', 'ranktree_h35_g200', 'llm3_h7_b25_residual_daily', 'llm3_h35_b25_residual_daily', 'anchor_b25_h1_absolute', 'anchor_b25_h1_residual', 'anchor_b25_h5_absolute', 'anchor_b25_h5_residual', 'anchor_b25_h20_absolute', 'anchor_b25_h20_residual', 'anchor_b50_h1_absolute', 'anchor_b50_h1_residual', 'anchor_b50_h5_absolute', 'anchor_b50_h5_residual', 'anchor_b50_h20_absolute', 'anchor_b50_h20_residual', 'anchor_b25_h1_assimilated_absolute', 'anchor_b25_h1_assimilated_residual', 'anchor_b25_h5_assimilated_absolute', 'anchor_b25_h5_assimilated_residual', 'anchor_b25_h20_assimilated_absolute', 'anchor_b25_h20_assimilated_residual', 'anchor_b50_h1_assimilated_absolute', 'anchor_b50_h1_assimilated_residual', 'anchor_b50_h5_assimilated_absolute', 'anchor_b50_h5_assimilated_residual', 'anchor_b50_h20_assimilated_absolute', 'anchor_b50_h20_assimilated_residual', 'allocationrisk_1', 'allocationrisk_2', 'allocationrisk_4', 'allocationrisk_8', 'allocationridge_0.001', 'allocationridge_0.002', 'allocationridge_0.004', 'recentprior_b10_frozen', 'recentprior_b10_rolling', 'recentprior_b25_frozen', 'recentprior_b25_rolling', 'recentprior_b50_frozen', 'recentprior_b50_rolling', 'recentprior_b75_frozen', 'recentprior_b75_rolling', 'consistentprior_b25_frozen', 'consistentprior_b25_rolling', 'consistentprior_b50_frozen', 'consistentprior_b50_rolling', 'consistentprior_b75_frozen', 'consistentprior_b75_rolling', 'consistentllm_b50_frozen', 'consistentllm_b50_rolling', 'unitprior_b20_frozen', 'unitprior_b20_rolling', 'unitprior_b25_frozen', 'unitprior_b25_rolling', 'unitprior_b30_frozen', 'unitprior_b30_rolling', 'unitprior_b40_frozen', 'unitprior_b40_rolling', 'unitprior_b50_frozen', 'unitprior_b50_rolling', 'precisionprior_frozen', 'precisionprior_rolling', 'meanunits_simple', 'meanunits_lognormal', 'meanunits_lognormal_risk1', 'contract_legacy', 'contract_nomask', 'unitprior_b25_rolling_nomask', 'unitprior_b30_rolling_nomask', 'precisionprior_rolling_nomask', 'unitprior_b20_rolling_m5', 'unitprior_b20_rolling_m10', 'unitprior_b20_rolling_m20', 'unitprior_b20_rolling_m30', 'unitprior_b25_rolling_m5', 'unitprior_b25_rolling_m10', 'unitprior_b25_rolling_m20', 'unitprior_b25_rolling_m30', 'unitprior_b20_rolling_matched_r0', 'unitprior_b20_rolling_matched_r10', 'unitprior_b20_rolling_matched_r20', 'unitprior_b20_rolling_matched_r40', 'unitprior_b20_rolling_matched_r80', 'unitprior_b25_rolling_matched_r0', 'unitprior_b25_rolling_matched_r10', 'unitprior_b25_rolling_matched_r20', 'unitprior_b25_rolling_matched_r40', 'unitprior_b25_rolling_matched_r80', 'unitprior_b20_rolling_cov25_w60', 'unitprior_b20_rolling_cov25_w126', 'unitprior_b20_rolling_cov50_w60', 'unitprior_b20_rolling_cov50_w126', 'unitprior_b20_rolling_cov100_w60', 'unitprior_b20_rolling_cov100_w126', 'unitprior_b25_rolling_cov25_w60', 'unitprior_b25_rolling_cov25_w126', 'unitprior_b25_rolling_cov50_w60', 'unitprior_b25_rolling_cov50_w126', 'unitprior_b25_rolling_cov100_w60', 'unitprior_b25_rolling_cov100_w126', 'original_exact', 'unitprior_b20_rolling_exact', 'unitprior_b25_rolling_exact', 'unitprior_b25_rolling_gateh5', 'unitprior_b25_rolling_gateh20', 'unitprior_b25_rolling_rot10', 'unitprior_b25_rolling_rot30', 'unitprior_b25_rolling_rot100', 'unitprior_b25_rolling_cov25_w126_rot10', 'unitprior_b25_rolling_cov25_w126_rot30', 'unitprior_b25_rolling_cov25_w126_rot100', 'unitprior_b25_rolling_risk1', 'unitprior_b25_rolling_risk2', 'unitprior_b25_rolling_risk4', 'unitprior_b25_rolling_cov25_w126_risk1', 'unitprior_b25_rolling_cov25_w126_risk2', 'unitprior_b25_rolling_cov25_w126_risk4', 'unitprior_b25_rolling_budget90', 'unitprior_b25_rolling_budget95', 'unitprior_b25_rolling_cov25_w126_budget90', 'unitprior_b25_rolling_cov25_w126_budget95', 'unitprior_b20_rolling_cov25_w126_exposureb50', 'unitprior_b20_rolling_cov25_w126_exposureb75', 'unitprior_b25_rolling_cov25_w126_exposureb50', 'unitprior_b25_rolling_cov25_w126_exposureb75']
VARIANTS += ['unitprior_b15_rolling_matched_r0', 'unitprior_b30_rolling_matched_r0', 'unitprior_b20_rolling_cov25_w126_matched_r0', 'unitprior_b25_rolling_cov25_w126_matched_r0']

def run(variant):
 controls=VARIANTS[:4];folder=WS/'outputs/ICAIF2026_모의대회/agent' if variant in controls else WS/'outputs/DeepAries_지속개선/agent' if variant=='original_submission' else ROOT/'agent';sys.path.insert(0,str(folder))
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
  exposure.append(float(q@price[j]/(cash+q@price[j])));out.append(dict(round_id=rid,action=action,observation_available=rid in traces,cash=cash,shares=q.tolist(),fee=fee,traded_notional=gross))
 inp=dict(initial_nav=1e6,completed_periods=14,scheduled_periods=14,provisional=False,periods=periods,valuation_points=[dict(as_of=t,nav=v) for t,v in sorted(marks.items(),key=lambda a:pd.Timestamp(a[0]))]);m=evaluate(inp)
 result=dict(policy=variant,scenario='actual_validation_dates_replay',**{k:float(v) for k,v in m['metrics'].items()},total_fees=sum(x['fee'] for x in out),trade_rounds=sum(x['traded_notional']>1e-6 for x in out),average_stock_exposure=float(np.mean(exposure)),missing_observation_rounds=['validation-2026-10-08-r2'],execution_and_return_endpoint_prices='official',oct8_drawdown_close='Twelve Data; organizer equality not verified for all30',diffolio_macro_2026_refreshed=False,uploads=0)
 path=OUTPUT/'experiments/actual_validation_dates_replay'/variant;path.mkdir(parents=True,exist_ok=True)
 for name,value in [('summary',result),('ledger',out),('metrics_input',inp),('metrics',m)]: (path/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
 print(json.dumps(result),flush=True)
def audit():
 sys.path.insert(0,str(ROOT/'agent'));from kit.evaluation import evaluate
 private=ROOT/'private';metric=json.loads((private/'validation_metrics.json').read_text());computed=evaluate(metric)
 assert all(Decimal(str(computed['metrics'][k]))==Decimal(str(v)) for k,v in metric['metrics'].items())
 details=json.loads((private/'validation_round_details.json').read_text());count=0
 for d in details:
  positions=d['snapshot']['positions'];assert len(positions)==30
  nav=Decimal(d['snapshot']['cash'])+sum(Decimal(p['shares'])*Decimal(p['reference_price']) for p in positions.values());assert abs(nav-Decimal(d['snapshot']['nav']))<Decimal('1e-25')
  for t in d['trades']:assert Decimal(t['price'])==Decimal(positions[t['symbol']]['reference_price']);count+=1
 value=dict(status='OFFICIAL_METRICS_EXACT_RECONCILIATION_OK',metric_formulas_exact=True,snapshot_prices_reconcile_nav=True,verified_trade_prices=count,executions=14,official_metrics=metric['metrics'],uploads=0)
 (ROOT/'stage5_official_audit.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--variant',choices=VARIANTS);args=p.parse_args()
 if args.variant:run(args.variant)
 else:
  audit();import subprocess
  rows=[]
  for v in VARIANTS:
   q=subprocess.run([sys.executable,__file__,'--variant',v],capture_output=True,text=True)
   if q.returncode:print(q.stderr[-1500:]);raise SystemExit('Replay failed: '+v)
   print(q.stdout,flush=True);rows.append(json.loads((OUTPUT/'experiments/actual_validation_dates_replay'/v/'summary.json').read_text()))
  actual=json.loads((ROOT/'official_validation_summary.json').read_text());print('Actual summary keys:',list(actual))
  (OUTPUT/'validation_comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
