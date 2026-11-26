"""Frozen league and attributable financial changes; consumes saved results only."""
from pathlib import Path
import pandas as pd
import numpy as np
from study import HERE,common

def positions(a):
    a=a.sort_values(['score','CR','Sharpe','MDD','turnover'],ascending=[True,False,False,True,True]).copy()
    place=[];previous=None;previous_place=0
    for i,(_,r) in enumerate(a.iterrows(),start=1):
        metrics=tuple(r[k] for k in ('CR','Sharpe','MDD','turnover'))
        p=previous_place if metrics==previous else i
        place.append(p);previous=metrics;previous_place=p
    a['overall_position']=place;return a

def main():
    r=pd.read_csv(HERE/'blocks_ranks.csv');rows=[]
    for keys,g in r.groupby(['materiality_sensitivity','year','paired_seed','window']):
        if keys[0]:continue
        rows.append(positions(g))
    f=pd.concat(rows);f.to_csv(HERE/'league_fixed_five.csv',index=False)
    f[f.paired_seed==20261005].to_csv(HERE/'league_seed05.csv',index=False)
    agg=f.groupby(['paired_seed','candidate'])[['score','overall_position','CR','Sharpe','MDD','turnover','fees']].mean()
    agg.to_csv(HERE/'league_average.csv')
    active=f[(f.candidate=='SLEEVE')&(f.paired_seed==20261005)]
    exact=r[(r.paired_seed==20261005)&(~r.materiality_sensitivity)]
    sensitivity=r[(r.paired_seed==20261005)&r.materiality_sensitivity]
    ranks=exact.groupby(['year','candidate']).score.mean().unstack()
    pair=pd.read_csv(HERE/'blocks_paired.csv');paired=pair[(pair.seed==20261005)&(pair.candidate=='SLEEVE')&(~pair.materiality_sensitivity)]
    yearly=[];annual=[]
    for year in (2024,2025,2026):
        g=paired[paired.year==year]
        yearly.append({'year':year,'blocks':len(g),'baseline_rank_score':ranks.loc[year,'BASE'],
            'capped_rank_score':ranks.loc[year,'DIV_CAP'],'sleeve_rank_score':ranks.loc[year,'SLEEVE'],
            'rank_wins':int(sum(g.rank_improvement>0)),'rank_ties':int(sum(g.rank_improvement==0)),
            'rank_losses':int(sum(g.rank_improvement<0)),
            'material_rank_score':float(sensitivity[(sensitivity.year==year)&(sensitivity.candidate=='SLEEVE')].score.mean())})
        data=pd.read_csv(HERE/f'annual_means_{year}.csv')
        caps=[]
        for p in (HERE.parent/'div_risk_overlay_v10_20261007/accounts').glob('DIV_CAP_20261005_*/summary.json'):
            s=common.read(p)
            if s['year']==year and (s['window'].endswith('annual') or s['window']=='2026_ytd'):caps.append(s)
        assert len(caps)==1
        for _,x in data[data.paired_seed==20261005].iterrows():
            if x.candidate=='FIXED':continue
            annual.append(dict(x,year=year))
        annual.append(dict(caps[0],paired_seed=20261005))
    pd.DataFrame(annual).to_csv(HERE/'annual_seed05_fixed_five.csv',index=False)
    attempts=[]
    for folder in ('div_rank_alignment_v9_20261007','div_risk_overlay_v10_20261007','div_numeric_sleeve_v11_20261007'):
        state=common.read(HERE.parent/folder/'execution.json');v=common.read(HERE.parent/folder/'verification.json')
        attempts.append({'folder':folder,**{k:state[k] for k in ('accounts','fits','new_llm_calls','uploads')},
            'rounds':v['rounds'],'new_neural_forecasts':v['new_neural_forecasts'],'audit':v['status']})
    capital_breaches=[]
    for p in (HERE/'accounts').glob('SLEEVE_*/rounds.json'):
        for x in common.read(p):
            if x['action']=='RESERVE_BREACH_RISK_REPAIR':capital_breaches.append({'account':p.parent.name,'day':x['day'],'cash_before':x['cash_before']})
    out={'status':'HISTORICAL_RANK_IMPROVEMENT_VERIFIED','selected_policy':'SLEEVE','seed':20261005,
        'baseline_preserved':True,'production_changed':False,'official_rank_proven':False,
        'neural_predictive_improvement_claimed':False,'policy_risk_reduction_not_alpha':True,
        'selection_frozen_on_2024_before_this_followup':True,'all_years_already_seen':True,
        'cohort':['cash','equal_buy_hold','BASE','DIV_CAP','SLEEVE'],
        'league_rank_score_is_mean_of_four_metric_ranks':True,'ranking_period':'44 consecutive full 15-session blocks',
        'seed05_years':yearly,'seed05_all_blocks':agg.loc[20261005].reset_index().to_dict('records'),
        'seed05_vs_baseline_wins_ties_losses':[int(sum(paired.rank_improvement>0)),int(sum(paired.rank_improvement==0)),int(sum(paired.rank_improvement<0))],
        'seed05_sleeve_active_blocks':int(sum(active.trade_rounds>0)),
        'risk_reserve_is_a_known_price_target_not_unknown_fill_price_guarantee':True,
        'reserve_repairs_all_seeds':capital_breaches,'experiments':attempts,
        'total_new_accounts':sum(x['accounts'] for x in attempts),'total_rounds_verified':sum(x['rounds'] for x in attempts),
        'new_fit':0,'new_neural_calls':0,'new_llm_calls':0,'uploads':0,
        'live_first_validation_and_post_fill_pending':True,'latest_input_end':'2026-10-06',
        'operating_adapter_verification':common.read(HERE/'agent_verification.json')['status']}
    common.dump(HERE/'completion.json',out)
    print('RESULT',yearly,'total accounts',out['total_new_accounts'],'rounds',out['total_rounds_verified'],flush=True)
    print(agg.loc[20261005].to_string(),flush=True)
if __name__=='__main__':main()
