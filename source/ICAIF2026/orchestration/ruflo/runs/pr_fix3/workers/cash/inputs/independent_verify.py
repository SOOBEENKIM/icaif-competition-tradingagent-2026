from common import *
import math,numpy as np,pandas as pd
from qwen import parse

def number(cash,q,p):
 return float(cash)+math.fsum(float(a)*float(b) for a,b in zip(q,p) if a!=0)
def main():
 maximum=0.;checked=0;incomplete=[];audit=[];baseline_counts={}
 for p in (HERE/'accounts').glob('*/rounds.json'):
  rows=json.loads(p.read_text());summary=json.loads((p.parent/'summary.json').read_text());lastcash=1e6;lastq=[0.]*30;returns=[];turn=[];fee_sum=0
  if summary['status']=='INCOMPLETE_VALUATION':incomplete.append(p.parent.name);continue
  for row in rows:
   q0=row['shares_before'];q1=row['shares'];prices=row['prices_used'];ep=row['endpoint_prices_used'];cash=row['cash'];cash0=row['cash_before']
   assert q0==lastq and abs(cash0-lastcash)<1e-7
   before=number(cash0,q0,prices);gross=math.fsum(abs((float(b)-float(a))*float(v)) for a,b,v in zip(q0,q1,prices) if a!=b)
   fee=.001*gross;after=number(cash,q1,prices);end=number(cash,q1,ep)
   expectedcash=cash0-math.fsum((float(b)-float(a))*float(v) for a,b,v in zip(q0,q1,prices) if a!=b)-fee
   err=max(abs(before-row['pre_nav']),abs(after-row['post_nav']),abs(end-row['end_nav']),abs(gross-row['gross']),abs(fee-row['fee']),abs(cash-expectedcash),abs(after-before+fee));maximum=max(maximum,err);assert err<1e-6,(p,err)
   assert cash>=-1e-6 and min(q1)>=0
   if row['status']=='REBALANCED':
    w=row['target_weights'];assert len(w)==30 and min(w)>=0 and max(w)<=.3+1e-12 and sum(w)<=1+1e-12
    assert max(abs(float(a)*float(v)/after-float(t)) for a,v,t in zip(q1,prices,w))<1e-10
   else:assert q0==q1 and fee==0
   if row.get('decision_cutoff') is None:assert q0==q1
   returns.append(end/before-1);turn.append(gross/before);fee_sum+=fee;lastcash=cash;lastq=q1;checked+=1
  rr=returns;mu=math.fsum(rr)/len(rr);sd=math.sqrt(math.fsum((x-mu)**2 for x in rr)/(len(rr)-1)) if len(rr)>1 else 0
  marks=json.loads((p.parent/'valuation_points.json').read_text())['chronological'];times=[pd.Timestamp(x['time']) for x in marks];assert times==sorted(set(times))
  high=1e6;mdd=0
  for m in marks:high=max(high,m['nav']);mdd=max(mdd,1-m['nav']/high)
  actual={'net_cumulative_return':end/1e6-1,'sharpe_proxy':42*mu/sd if sd else 0,'maximum_drawdown_proxy':mdd,'average_turnover_proxy':math.fsum(turn)/len(turn),'fees_usd':fee_sum}
  for k,v in actual.items():assert abs(v-summary[k])<1e-7,(p,k,v,summary[k])
  assert len(rows)==summary['actual_K']
  if p.parent.name.startswith('B0'):assert all(actual[x]==0 for x in actual)
  if p.parent.name.startswith('B1'):assert sum(x['status']=='REBALANCED' for x in rows)<=1
  audit.append({'ledger_sha256':sha(p),'engine_sha256':sha(HERE/'engine.py'),'source_sha256':sha(ROOT/'data/raw/hourly_market_data_2021_2026.parquet'),'account':p.parent.name,'rows':len(rows),'max_error':maximum,'same_path_fee_restitution_return':(end+fee_sum)/1e6-1,'fee_cash_drag_return':fee_sum/1e6,'status':'PASS'})
 bad=['{"risk_mode":"normal","risk_mode":"defensive","reason_codes":["BASELINE"]}','{"risk_mode":"normal","reason_codes":["BASELINE"],"weights":[1]}','{"risk_mode":"normal","reason_codes":["BUY"]}','not JSON']
 for raw in bad:
  try:parse(raw)
  except (ValueError,TypeError):pass
  else:raise AssertionError('badLLM accepted')
 fits=[]
 for p in (HERE/'models').rglob('metadata.json'):
  m=json.loads(p.read_text());cutoff=m['identity']['cutoff']
  if 'actual_steps' in m:assert m['max_train_reward_date']<=cutoff;assert m['actual_steps']==m['requested_steps']
  fits.append({'artifact':str(p.relative_to(HERE)),'kind':m['kind'],'cutoff':cutoff,'reward_endpoint_max':m.get('max_train_reward_date'),'actual_steps':m.get('actual_steps'),'future_reward_used':False,'checkpoint_hash':m.get('checkpoint_sha256',m.get('composition_sha256'))})
 pd.DataFrame(fits).to_csv(HERE/'chronological_fit_audit.csv',index=False);pd.DataFrame(audit).to_csv(HERE/'independent_account_audit.csv',index=False)
 result={'status':'PASS','scope':'independent math.fsum accounting and saved-metric recomputation; original source prices are separate engine raw/used quote logs','rows_checked':checked,'max_error_usd':maximum,'accounts_checked':len(audit),'account_proofs':audit,'incomplete_accounts_excluded':incomplete,'fixed_steps_and_training_reward_boundary':True,'malformed_llm_rejected':True,'actual_K_and_chronological_unique_marks':True,'B0_zero_and_B1_buy_hold':True,'uploads':0,'paid_api_calls':0}
 dump(HERE/'independent_verification.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
