"""Read-only frozen-state feasible-profit witness; no new trading account.

A profitable six-stock basket establishes existence; its absence does not
establish impossibility. Never use realized returns to construct the basket.
"""
import json
import numpy as np,pandas as pd
from common import H,V6,BUNDLE
def main():
    with np.load(H/'features.npz') as f:days=f['days'];close=f['lastclose']
    dm={str(d):j for j,d in enumerate(days)};audit=pd.read_csv(H/'policy_daily_audit.csv');out=[]
    for year in [2024,2025]:
      for seed in [20261004,20261005]:
        rows=json.loads((V6/'accounts'/f'DIV_{seed}_{year}_annual'/'rounds.json').read_text())
        for r in rows:
          if not r['round_id'].endswith('-r1'):continue
          d=r['time'][:10];q=np.asarray(r['shares_before']);pc=close[dm[d]]
          old=q*np.nan_to_num(pc)/(r['cash_before']+q[q!=0]@pc[q!=0]);ex=old.sum();top3=np.sort(old)[-3:].sum()/ex if ex else 0
          feasible=top3<=.5+1e-10 and old.max()<=.3+1e-10
          with np.load(BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}'/(d+'.npz')) as z:s=z['samples']
          # Uniform top6 is feasible under both existing constraints.
          w=np.zeros(30);w[np.argsort(s.mean(0),kind='stable')[-6:]]=1/6
          gross=1+s@w-.001*np.abs(w-old).sum();held=1+s@old
          gain=float(np.log(gross).mean()-np.log(held).mean())
          out.append({'year':year,'seed':seed,'date':d,'old_top3':top3,'old_max_weight':old.max(),
            'hold_feasible':feasible,'feasible_top6_expected_log_gain':gain,'positive_profit_witness':gain>1e-10})
    df=pd.DataFrame(out).merge(audit,on=['year','seed','date'],validate='one_to_one');df.to_csv(H/'projection_feasibility.csv',index=False)
    p=df.query("category=='CONCENTRATION_CORRECTION' and negative_final_gain")
    p.groupby(['year','seed']).agg(negative_projected_days=('date','size'),feasible_old_days=('hold_feasible','sum'),
      profitable_feasible_basket_days=('positive_profit_witness','sum')).to_csv(H/'feasible_profit_witness_totals.csv')
    print(p.groupby(['year','seed']).agg(days=('date','size'),feasible_old=('hold_feasible','sum'),profitable_witness=('positive_profit_witness','sum')).to_string())
if __name__=='__main__':main()
