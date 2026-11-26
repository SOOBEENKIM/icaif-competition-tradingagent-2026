"""Saved forecast/action attribution; future prices only in explicit expost diagnostics."""
import numpy as np
import pandas as pd
from study import HERE,common,replay

def main():
    rows=[];returns={}
    for year in (2024,2025,2026):
        window=f'{year}_annual' if year<2026 else '2026_ytd'
        z,signals,_=replay.source(year)
        months=np.array([t[:7] for t in z['times']])
        for month in np.unique(months):
            ix=np.flatnonzero(months==month)
            returns[month]=float(np.mean(z['quotes'][ix[-1],:,3]/z['quotes'][ix[0],:,0]-1))
        for r in common.read(HERE/'accounts'/f'SLEEVE_20261005_{window}'/'rounds.json'):
            if not r['policy'].get('decision_day'):continue
            day=r['day'];s=signals[day];S=replay.prediction(year,20261005,day)
            rows.append({'year':year,'month':day[:7],'day':day,'risk_on':s['binary_cap']>0,
                'held_before':sum(r['shares_before'])>1e-12,'action':r['action'],'traded':r['gross']>1e-6,
                'forecast_mean_market':float(S.mean()),'best_asset_mean':float(S.mean(0).max()),
                'forecast_median_asset_std':float(np.median(S.std(0,ddof=1))),
                'nonpositive_profit_hold':r['action']=='NONPOSITIVE_BASE_GAIN_HOLD'})
    f=pd.DataFrame(rows);f.to_csv(HERE/'decision_cause_diagnostic.csv',index=False)
    a=f.groupby(['year','month']).agg(days=('day','size'),risk_on_days=('risk_on','sum'),trades=('traded','sum'),
        nonpositive_profit_hold=('nonpositive_profit_hold','sum'),forecast_mean=('forecast_mean_market','mean'),
        forecast_std=('forecast_median_asset_std','mean')).reset_index()
    a['realized_equal_weight_month_price_return']=a.month.map(returns)
    a['expost_diagnostic_not_policy_input']=True;a.to_csv(HERE/'monthly_decision_diagnostic.csv',index=False)
if __name__=='__main__':main()
