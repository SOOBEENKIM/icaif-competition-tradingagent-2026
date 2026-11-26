"""Separate raw-quote and ledger calculator; does not import policy/engine/driver."""
from common import *
import math,csv,subprocess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
def nav(c,q,p):return float(c)+math.fsum(float(x)*float(y) for x,y in zip(q,p) if x!=0)
def main():
 budget=Budget('final');budget.sync();began=time.monotonic();maxima={};proofs=[];total=0;final_time_checks=[];mark_quote_cells=0
 def eq(key,a,b,tol=1e-6):
  error=abs(float(a)-float(b));maxima[key]=max(maxima.get(key,0),error)
  assert error<=tol,(key,error,folder.name)
 raw=pq.read_table(ROOT/'data/raw/hourly_market_data_2021_2026.parquet',columns=['timestamp_et','ticker','open','close']).to_pandas();symbols=sorted(raw.ticker.unique());quotes={k:raw.pivot(index='timestamp_et',columns='ticker',values=k).reindex(columns=symbols) for k in ['open','close']}
 for folder in sorted((HERE/'accounts').iterdir()):
  if not (folder/'summary.json').exists():continue
  rows=read(folder/'rounds.json');summary=read(folder/'summary.json');marks=read(folder/'valuation_points.json');total+=len(rows);rr=[];tt=[];fees=[]
  traces=read(folder/'policy_trace.json') if (folder/'policy_trace.json').exists() else [];traces={x['date']:x for x in traces}
  for n,r in enumerate(rows):
   qb=np.asarray(r['shares_before']);q=np.asarray(r['shares']);delta=np.asarray(r['delta']);price=np.asarray(r['prices_raw']);eq('share_delta',np.max(abs(q-qb-delta)),0,1e-9)
   gross=math.fsum(abs(float(x))*float(y) for x,y in zip(delta,price));fee=gross*.001;cash=r['cash_before']-math.fsum(float(x)*float(y) for x,y in zip(delta,price))-fee
   eq('gross',gross,r['gross']);eq('fee',fee,r['fee']);eq('cash',cash,r['cash']);pre=nav(r['cash_before'],qb,r['prices_used']);post=nav(r['cash'],q,r['prices_used']);end=nav(r['cash'],q,r['endpoint_prices_used'])
   eq('pre_nav',pre,r['pre_nav']);eq('post_nav',post,r['post_nav']);eq('end_nav',end,r['end_nav']);eq('round_return',end/pre-1,r['period_return'],1e-12);rr.append(end/pre-1);tt.append(gross/pre);fees.append(fee)
   qp=quotes['open'].loc[pd.Timestamp(r['time']).tz_localize(None)].to_numpy(float);eq('raw_open',np.max(abs(qp-price)),0,0)
   field='close' if n==len(rows)-1 else 'open';ts=r['time'] if field=='close' else r['endpoint_time'];qp=quotes[field].loc[pd.Timestamp(ts).tz_localize(None)].to_numpy(float);eq('raw_endpoint',np.max(abs(qp-np.asarray(r['endpoint_prices_raw']))),0,0)
   if n:eq('cash_continuity',r['cash_before'],rows[n-1]['cash']);eq('share_continuity',np.max(abs(qb-np.asarray(rows[n-1]['shares']))),0,1e-9)
   if r['target_weights'] is not None:
    target=np.asarray(r['target_weights']);assert target.min()>=0 and target.max()<=.3+1e-12 and target.sum()<=1+1e-12
    eq('executed_target',np.max(abs(q*price/post-target)),0,1e-10)
    tr=traces.get(r['time'][:10])
    if tr and 'raw_target' in tr:
     current=np.maximum(np.asarray(tr['past_account_weights']),0)
     if current.sum()>1:current/=current.sum()
     expected=np.minimum(.75*current+.25*np.asarray(tr['raw_target']),.3);eq('partial_formula',np.max(abs(expected-target)),0,1e-10)
   else:assert r['shares']==r['shares_before'] and r['fee']==0,'HOLD changed shares'
  bytime={r['time']:r for r in rows};byend={r['endpoint_time']:r for r in rows};daylast={r['time'][:10]:r for r in rows}
  for point in marks['all_marks']:
   if point['kind']=='pre_open':r=bytime[point['time']];c,q=r['cash_before'],r['shares_before']
   elif point['kind']=='reward_endpoint':r=byend[point['time']];c,q=r['cash'],r['shares']
   else:r=daylast[point['time'][:10]];c,q=r['cash'],r['shares']
   eq('mark_nav',nav(c,q,point['prices_used']),point['nav'])
   is_close=point['kind']=='daily_close' or (point['kind']=='reward_endpoint' and point['time']==rows[-1]['endpoint_time'])
   field='close' if is_close else 'open';ts=pd.Timestamp(point['time'])-(pd.Timedelta(minutes=60) if is_close else pd.Timedelta(0))
   expected=quotes[field].loc[ts.tz_localize(None)].to_numpy(float)
   eq('raw_every_valuation_mark',np.max(np.abs(expected-np.asarray(point['prices_raw']))),0,0);mark_quote_cells+=30
  assert pd.Timestamp(rows[-1]['endpoint_time'])==pd.Timestamp(rows[-1]['time'])+pd.Timedelta(minutes=60)
  final_time_checks.append({'account':folder.name,'source_start_label':rows[-1]['time'],'engine_completion_label':rows[-1]['endpoint_time'],'close_source_lookup':'timestamp_et start-label row; completion=start+60min research assumption','raw_close_exact':True,'official_close_time_confirmed':False})
  canonical={x['time']:x for x in marks['all_marks']};canonical=[canonical[k] for k in sorted(canonical,key=lambda x:datetime.datetime.fromisoformat(x))];assert canonical==marks['chronological']
  vals=np.asarray([1e6]+[x['nav'] for x in canonical]);rr=np.asarray(rr);sd=rr.std(ddof=1)
  metrics={'net_cumulative_return':rows[-1]['end_nav']/1e6-1,'sharpe_proxy':42*rr.mean()/sd if sd>0 else 0,'maximum_drawdown_proxy':float(np.max(1-vals/np.maximum.accumulate(vals))),'average_turnover_proxy':float(np.mean(tt)),'fees_usd':math.fsum(fees)}
  for k,v in metrics.items():eq(k,v,summary[k],1e-6 if k=='fees_usd' else 1e-10)
  proofs.append({'account':folder.name,'rounds':len(rows),'rounds_sha256':sha(folder/'rounds.json'),**metrics})
 # Independent ties and fixed-panel rank reconstruction from saved metrics.
 for filename in ['rank_comparison.csv','rank_comparison_2025.csv','ensemble_ranks.csv','ensemble_ranks_2025.csv']:
  path=HERE/filename
  if not path.exists():continue
  frame=pd.read_csv(path)
  for _,panel in frame.groupby(['panel','panel_seed','period']):
   assert set(panel.model)==({'B0','B1','I0','I1','D0','ENSEMBLE'} if 'ENSEMBLE' in set(panel.model) else {'B0','B1','I0','I1','D0'})
   allr=[]
   for key,high in [('net_cumulative_return',True),('sharpe_proxy',True),('maximum_drawdown_proxy',False),('average_turnover_proxy',False)]:
    values=panel[key].to_numpy();ranks=[]
    for v in values:ranks.append(1+sum(x>v if high else x<v for x in values)+(sum(x==v for x in values)-1)/2)
    assert np.allclose(ranks,panel[key+'_rank'],rtol=0,atol=1e-12);allr.append(ranks)
   assert np.allclose(np.mean(allr,axis=0),panel.OverallRankScore,rtol=0,atol=1e-12)
 protected=read(HERE/'protected_sources.json');changed=[p for p,h in protected.items() if not Path(p).exists() or sha(p)!=h];assert not changed,changed[:3]
 assert read(HERE/'future_policy_tests.json')['status']=='PASS';label=read(HERE/'label_audit.json');assert label['train_last_label_date']<='2022-12-31' and label['validation_last_label_date']<='2023-12-31'
 freeze=read(HERE/'freeze_2025.json')
 for name,h in freeze['code'].items():assert sha(HERE/name)==h
 for seed,h in freeze['models'].items():assert sha(HERE/f'models/D0_{seed}/diffusion.pt')==h
 assert sha(HERE/'prepared_diffusion.npz')==freeze['normalizer']
 result={'status':'PASS','new_account_count':len(proofs),'round_count':total,'quote_cells':total*60,'all_valuation_mark_quote_cells':mark_quote_cells,'final_time_checks':final_time_checks,'maximum_errors':maxima,'account_proofs':proofs,'protected_files':len(protected),'protected_changed':changed,'independent_rank_reconstruction':'PASS','frozen_code_check':'PASS','new_fits':0,'new_financial_accounts':0,'new_LLM_calls':0,'elapsed_seconds':time.monotonic()-began}
 dump(HERE/'verification.json',result);budget.sync();print(json.dumps({k:v for k,v in result.items() if k!='account_proofs'}),flush=True)
if __name__=='__main__':main()
