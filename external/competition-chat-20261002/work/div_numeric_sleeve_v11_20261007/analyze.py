"""Rank against the baseline reproduced with the identical quote/account engine."""
import argparse,pandas as pd
from study import HERE,common
METRICS={'CR':False,'Sharpe':False,'MDD':True,'turnover':True}
def rows(year):
    baseline=[]
    for p in (HERE.parent/'div_risk_overlay_v10_20261007/accounts').glob('BASE_*/summary.json'):
        x=common.read(p)
        if x['year']==year and 'block' not in x['window']:baseline.append(x)
    assert len(baseline)==10
    f=pd.read_csv(HERE.parent/'div_holding_horizon_v8_20261007/final_fixed_cohort.csv')
    f=f[(f.year==year)&f.candidate.isin(['cash','equal_buy_hold'])]
    return pd.concat([pd.DataFrame(baseline),f,pd.read_csv(HERE/f'comparison_{year}_core.csv')],ignore_index=True)
def main(year,select=False):
    rr=[]
    for name,g in rows(year).groupby('window'):
        for seed in common.SEEDS:
            a=g[(g.seed==seed)|(g.seed==0)].copy();assert a.candidate.nunique()==5
            for k,asc in METRICS.items():a['rank_'+k]=a[k].rank(ascending=asc,method='average')
            a['score']=a[['rank_'+k for k in METRICS]].mean(axis=1);a['paired_seed']=seed;rr.append(a)
    r=pd.concat(rr);r.to_csv(HERE/f'ranks_{year}.csv',index=False)
    sh=r[~r.window.str.endswith('annual')&(r.window!='2026_ytd')]
    a=sh.groupby(['paired_seed','candidate'])[['score',*METRICS,'fees']].mean();a.to_csv(HERE/f'rank_means_{year}.csv');print(a.to_string(),flush=True)
    annual=r[(r.window.str.endswith('annual'))|(r.window=='2026_ytd')]
    annual.groupby(['paired_seed','candidate'])[[*METRICS,'fees','avg_stock_exposure','solver_fail_days']].mean().to_csv(HERE/f'annual_means_{year}.csv')
    if select:
        new=a.loc[(20261005,'SLEEVE'),'score'];base=a.loc[(20261005,'BASE'),'score']
        common.dump(HERE/'selection_freeze.json',{'selected':'SLEEVE','seed':20261005,
          'frozen_before_followup':True,'seed_chosen_before_this_research':True,'baseline_score':float(base),
          'new_score':float(new),'development_qualified':bool(new<base),
          'sources':{n:common.sha(HERE/n) for n in ('policy.py','run.py','analyze.py')},'not_pristine_holdout':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--year',type=int,required=True);p.add_argument('--select',action='store_true');a=p.parse_args();main(a.year,a.select)
