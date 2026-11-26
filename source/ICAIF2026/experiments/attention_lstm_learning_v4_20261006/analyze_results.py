"""Analysis of sealed outputs only; no new fit, model forwards or accounts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import H,R,read,write,sha

def main():
    verification=read('verification.json');assert verification['passed']
    reg=read('preregistration.json');frame=pd.read_csv(H/'comparison.csv')
    annual=pd.read_csv(H/'annual_aggregate.csv');rank=pd.read_csv(H/'short_rank_aggregate.csv')
    diagnostics=pd.read_csv(H/'policy_diagnostics.csv')
    candidates=['BASE_H60']+[v['name'] for v in reg['variants']]
    decisions=[];seed_rows=[];allocation_rows=[];ablation_rows=[];sector_rows=[]
    refannual=annual[annual.candidate=='BASE_H60'].set_index('year')
    refrank=rank[rank.candidate=='BASE_H60'].set_index('year')
    symbols=np.load(H/'data.npz')['symbols']
    sectors={'Technology':['AAPL','MSFT','NVDA','INTC','CRM'],'Finance':['JPM','BAC','GS','V','PYPL'],
             'Healthcare':['LLY','JNJ','UNH','PFE','TMO'],'Consumer':['AMZN','TSLA','WMT','NKE','KO'],
             'IndustrialEnergy':['CAT','GE','BA','XOM','CVX'],'CommunicationUtilities':['GOOGL','META','DIS','T','NEE']}
    for name in candidates:
        x=annual[annual.candidate==name].set_index('year');r=rank[rank.candidate==name].set_index('year')
        rank_both=all(r.loc[y,'mean_rank']<=refrank.loc[y,'mean_rank']+1e-12 for y in [2024,2025])
        rank_strict=any(r.loc[y,'mean_rank']<refrank.loc[y,'mean_rank']-1e-12 for y in [2024,2025])
        sharpe=all(x.loc[y,'Sharpe']>=refannual.loc[y,'Sharpe']-1e-12 for y in [2024,2025])
        mdd=all(x.loc[y,'MDD']<=refannual.loc[y,'MDD']+.01+1e-12 for y in [2024,2025])
        decisions.append({'candidate':name,'short_rank_no_worse_both':rank_both,'short_rank_strictly_better_one':rank_strict,
                          'annual_sharpe_no_worse_both':sharpe,'MDD_increase_at_most_1pp_both':mdd,
                          'passes_preregistered_promising_vs_BASE':bool(rank_both and rank_strict and sharpe and mdd)})
        fs={}
        for seed in reg['seeds']:
            parent=R/'experiments/attention_lstm_v1_20261006'/'forecasts'/str(seed) if name=='BASE_H60' else H/'forecasts'/f'{name}_{seed}'
            f=np.load(parent/'weights.npz');fs[seed]=(f['days'],f['weights'])
        for year in [2024,2025]:
            rows=frame[(frame.candidate==name)&(frame.year==year)&(frame.window=='annual')]
            seed_rows.append({'candidate':name,'year':year,'CR_seed_range_pp':100*(rows.CR.max()-rows.CR.min()),
                              'Sharpe_seed_range':rows.Sharpe.max()-rows.Sharpe.min(),'MDD_seed_range_pp':100*(rows.MDD.max()-rows.MDD.min())})
            mask=np.array([d.startswith(str(year)) for d in fs[reg['seeds'][0]][0]])
            assert np.array_equal(fs[reg['seeds'][0]][0],fs[reg['seeds'][1]][0])
            a,b=fs[reg['seeds'][0]][1][mask],fs[reg['seeds'][1]][1][mask]
            allocation_rows.append({'candidate':name,'year':year,'mean_daily_seed_L1_distance':float(np.abs(a-b).sum(-1).mean()),
                                    'seed04_weight_day_to_day_L1':float(np.abs(np.diff(a,axis=0)).sum(-1).mean()),
                                    'seed05_weight_day_to_day_L1':float(np.abs(np.diff(b,axis=0)).sum(-1).mean()),
                                    'seed04_mean_HHI':float(np.square(a).sum(-1).mean()),'seed05_mean_HHI':float(np.square(b).sum(-1).mean())})
            for seed in reg['seeds']:
                selected=rows[rows.seed==seed].iloc[0]
                weights=fs[seed][1][mask]
                for sector,names in sectors.items():
                    ix=[i for i,s in enumerate(symbols) if s in names]
                    sector_rows.append({'candidate':name,'year':year,'seed':seed,'sector':sector,
                                        'average_model_weight':float(weights[:,ix].sum(-1).mean())})
                if name=='BASE_H60':continue
                other=diagnostics[(diagnostics.candidate==name)&(diagnostics.year==year)&(diagnostics.seed==seed)].set_index('mode')
                ablation_rows.append({'candidate':name,'year':year,'seed':seed,'SLOW_CR':selected.CR,'DAILY_CR':other.loc['daily','CR'],
                                      'STATIC_SLOW_CR':other.loc['static','CR'],'FEE0_SLOW_CR':other.loc['fee0','CR'],
                                      'dynamic_minus_static_CR_pp':100*(selected.CR-other.loc['static','CR']),
                                      'same_target_path_fee_drag_CR_pp':100*(other.loc['fee0','CR']-selected.CR),
                                      'fees_dollars':selected.fees})
    pd.DataFrame(decisions).to_csv(H/'preregistered_decision_checks.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(H/'seed_stability.csv',index=False)
    pd.DataFrame(allocation_rows).to_csv(H/'allocation_stability.csv',index=False)
    pd.DataFrame(sector_rows).to_csv(H/'model_sector_allocation.csv',index=False)
    pd.DataFrame(ablation_rows).to_csv(H/'effect_decomposition.csv',index=False)
    frame[frame.window=='annual'].to_csv(H/'annual_by_seed.csv',index=False)
    for year in [2024,2025]:
        fig,ax=plt.subplots(figsize=(11,5));target=['B1','DIV']+candidates
        for candidate in target:
            curves=[]
            for row in frame[(frame.candidate==candidate)&(frame.year==year)&(frame.window=='annual')].itertuples():
                marks=json.loads((Path(row.source_dir)/'marks.json').read_text());curves.append(pd.Series({m['time']:m['nav']/1e6 for m in marks}).sort_index())
            c=pd.concat(curves,axis=1);t=pd.to_datetime(c.index)
            line=ax.plot(t,c.mean(axis=1),label=candidate,lw=1.3)[0]
            if len(curves)==2:ax.fill_between(t,c.min(axis=1),c.max(axis=1),color=line.get_color(),alpha=.09)
        ax.axhline(1,color='black',lw=.5);ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=3)
        ax.set(title=f'{year}: fixed-policy learning ablations; fees included; mean and range of two seeds',ylabel='NAV / initial capital')
        fig.autofmt_xdate();fig.tight_layout();fig.savefig(H/f'nav_{year}.png',dpi=160);plt.close(fig)
    write('analysis.json',{'passed':True,'decisions':decisions,'seed_stability':seed_rows,'allocation_stability':allocation_rows,
                          'effect_decomposition':ablation_rows,'new_fit_inference_accounts':0,'no_v6_replacement':True})
    print(json.dumps({'decisions':decisions,'seed_stability':seed_rows,'allocation_stability':allocation_rows},indent=2))

if __name__=='__main__':main()
