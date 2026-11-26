from pathlib import Path
import json,sys,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'agent'))
from base_optimizer import SYMBOLS
from kit.evaluation import evaluate
p=ROOT/'private';details=json.loads((p/'validation_round_details.json').read_text());details.sort(key=lambda x:x['round']['execution_time']);m=json.loads((p/'validation_metrics.json').read_text());l=json.loads((p/'validation_ledger.json').read_text())
prices=[np.array([float(d['snapshot']['positions'][s]['reference_price']) for s in SYMBOLS]) for d in details];final=np.array([float(next(h['reference_price'] for h in l['holdings'] if h['symbol']==s)) for s in SYMBOLS]);f=pd.read_csv(ROOT/'agent/context/daily_history.csv');close=f[f.session_date=='2026-10-08'].set_index('symbol').loc[SYMBOLS,'close'].to_numpy(float)
cash=1e6;q=np.zeros(30);periods=[];points={details[0]['round']['execution_time']:1e6};fees=0.;records=[];maxerror=0.
for j,d in enumerate(details):
 px=prices[j];nav=float(cash+q@px);maxerror=max(maxerror,abs(nav-float(d['execution']['nav_before'])));gross=fee=0.
 if d['execution']['decision_status']=='VALID':
  w=np.array([float(d['execution']['weights'].get(s,0)) for s in SYMBOLS]);lo,hi=0.,nav
  for _ in range(60):
   mid=(lo+hi)/2
   if mid+.001*np.abs(w*mid-q*px).sum()>nav:hi=mid
   else:lo=mid
  post=(lo+hi)/2;nq=w*post/px;gross=float(np.abs((nq-q)*px).sum());fee=.001*gross;cash=float(cash-(nq-q)@px-fee);q=nq
 maxerror=max(maxerror,abs(cash-float(d['execution']['cash_after'])),abs(fee-float(d['execution']['fee'])));fees+=fee
 endpoint=prices[j+1] if j<13 else final;period=dict(start_time=m['periods'][j]['start_time'],end_time=m['periods'][j]['end_time'],nav_before=nav,nav_after_period=float(cash+q@endpoint),traded_notional=gross);periods.append(period);points[period['end_time']]=period['nav_after_period'];records.append(dict(round_id=d['round']['id'],fee=fee,cash=cash,shares=q.tolist()))
 if j==6:points['2026-10-08T20:00:00+00:00']=float(cash+q@close)
final_nav=float(cash+q@final);maxerror=max(maxerror,abs(final_nav-float(l['portfolio']['nav'])));assert maxerror<1e-6
computed=evaluate(dict(initial_nav=1e6,completed_periods=14,scheduled_periods=14,periods=periods,valuation_points=[dict(as_of=t,nav=v) for t,v in sorted(points.items(),key=lambda a:pd.Timestamp(a[0]))]))
v=dict(status='ACTUAL_TARGET_REPLAY_RECONCILED',max_account_or_fee_difference_usd=maxerror,final_nav=final_nav,total_fees=fees,official_metrics=m['metrics'],replay_metrics={k:float(v) for k,v in computed['metrics'].items()},oct8_close_nav_difference_usd=points['2026-10-08T20:00:00+00:00']-float(next(x['nav'] for x in l['nav_history'] if x['kind']=='CLOSE' and x['as_of'].startswith('2026-10-08'))),close_source_caveat='Matching actual NVDA/LLY close NAV does not establish all30 supplier price equality',real_uploads=0)
(ROOT/'stage5_actual_target_reconciliation.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
