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
VARIANTS=['cash', 'equal31_buy_hold', 'diffolio_LW_RISK25', 'training_prior_risk_1_budget95', 'original_submission', 'current_verified_candidate', 'linear_h1_b10_free', 'linear_h1_b10_matched', 'linear_h1_b25_free', 'linear_h1_b25_matched', 'linear_h7_b10_free', 'linear_h7_b10_matched', 'linear_h7_b25_free', 'linear_h7_b25_matched', 'linear_h35_b10_free', 'linear_h35_b10_matched', 'linear_h35_b25_free', 'linear_h35_b25_matched']

VARIANTS += ['aligned_h1_b25_free', 'aligned_h1_b25_matched', 'aligned_h1_b50_free', 'aligned_h1_b50_matched', 'aligned_h7_b25_free', 'aligned_h7_b25_matched', 'aligned_h7_b50_free', 'aligned_h7_b50_matched', 'aligned_h35_b25_free', 'aligned_h35_b25_matched', 'aligned_h35_b50_free', 'aligned_h35_b50_matched']

VARIANTS += ['alignednet_h7_b25_free', 'alignednet_h7_b25_matched', 'alignednet_h7_b25_robust', 'alignednet_h7_b50_free', 'alignednet_h7_b50_matched', 'alignednet_h7_b50_robust', 'alignednet_h35_b25_free', 'alignednet_h35_b25_matched', 'alignednet_h35_b25_robust', 'alignednet_h35_b50_free', 'alignednet_h35_b50_matched', 'alignednet_h35_b50_robust']
VARIANTS += ['market_h1_b25_free','market_h1_b50_free','market_h7_b25_free','market_h7_b50_free','market_h35_b25_free','market_h35_b50_free']
VARIANTS += ['horizoncore_h35_b0_free','horizontree_h35_b25_free','horizontree_h35_b50_free','horizonnet_h35_b25_free','horizonnet_h35_b50_free']
VARIANTS += ['diversify_r4_b0_matched','diversify_r8_b0_matched','diversify_r4_b0_full','diversify_r8_b0_full']
VARIANTS += ['diversifyhorizon_r4_b0_full','diversifyhorizon_r8_b0_full']
VARIANTS += ['riskcore_h35_b0_free','riskaligned_h35_b25_free','riskaligned_h35_b50_free','riskalignednet_h35_b25_free','riskalignednet_h35_b50_free']
VARIANTS += ['gatedtree_h35_b25_free','gatedtree_h35_b50_free','riskgatedtree_h35_b25_free','riskgatedtree_h35_b50_free']
VARIANTS += ['riskmatchedtree_h35_b10_matched','riskmatchedtree_h35_b25_matched','riskmatchedtree_h35_b50_matched']
VARIANTS += ['riskfulltree_h35_b10_full','riskfulltree_h35_b25_full','riskfulltree_h35_b50_full']

VARIANTS += ['riskentrycore_h35_b0_full', 'riskentrytree_h35_b10_full', 'riskentrytree_h35_b25_full']

VARIANTS += ['riskmatchedtree_h1_b5_matched', 'riskmatchedtree_h1_b10_matched', 'riskmatchedtree_h1_b25_matched']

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
