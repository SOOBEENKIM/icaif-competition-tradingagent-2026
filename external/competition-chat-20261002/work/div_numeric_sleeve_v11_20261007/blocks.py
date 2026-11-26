"""Compare both overlays against identical baseline accounts; exact and material ranks."""
import numpy as np
import pandas as pd
from study import HERE,common
from analyze import METRICS

def ranked(a,material=False):
    a=a.copy()
    # Sensitivity only. Official rules use exact values, not these tolerances.
    quantum={'CR':.0001,'Sharpe':.01,'MDD':.0001,'turnover':.00001}
    for k,asc in METRICS.items():
        value=(a[k]/quantum[k]).round()*quantum[k] if material else a[k]
        a['rank_'+k]=value.rank(ascending=asc,method='average')
    a['score']=a[['rank_'+k for k in METRICS]].mean(axis=1)
    return a

def main():
    all_rows=[];pairs=[]
    for year in (2024,2025,2026):
        base=pd.read_csv(HERE.parent/'div_rank_alignment_v9_20261007'/f'comparison_{year}_blocks.csv')
        base=base[base.candidate.isin(['BASE','cash','equal_buy_hold'])]
        cap=pd.read_csv(HERE.parent/'div_risk_overlay_v10_20261007'/f'comparison_{year}_blocks.csv')
        own=pd.read_csv(HERE/f'comparison_{year}_blocks.csv')
        f=pd.concat([base,cap,own],ignore_index=True)
        for window,g in f.groupby('window'):
            for seed in common.SEEDS:
                a=g[(g.seed==seed)|(g.seed==0)].copy()
                assert a.candidate.nunique()==5 and len(a)==5
                for material in (False,True):
                    r=ranked(a,material);r['paired_seed']=seed;r['materiality_sensitivity']=material
                    all_rows.append(r)
                    b=r[r.candidate=='BASE'].iloc[0]
                    for c in ('DIV_CAP','SLEEVE'):
                        n=r[r.candidate==c].iloc[0]
                        pairs.append({'year':year,'seed':seed,'window':window,'candidate':c,
                            'materiality_sensitivity':material,'rank_improvement':float(b.score-n.score),
                            'baseline_score':float(b.score),'new_score':float(n.score),
                            'delta_CR':float(n.CR-b.CR),'delta_MDD':float(n.MDD-b.MDD),
                            'delta_turnover':float(n.turnover-b.turnover)})
    r=pd.concat(all_rows);p=pd.DataFrame(pairs)
    r.to_csv(HERE/'blocks_ranks.csv',index=False);p.to_csv(HERE/'blocks_paired.csv',index=False)
    m=r.groupby(['materiality_sensitivity','year','paired_seed','candidate'])[['score',*METRICS,'fees']].mean()
    m.to_csv(HERE/'blocks_rank_means.csv')
    print(m.to_string(),flush=True)
    summaries=[]
    for keys,g in p.groupby(['materiality_sensitivity','year','seed','candidate']):
        v=g.rank_improvement.to_numpy()
        summaries.append(dict(zip(('materiality_sensitivity','year','seed','candidate'),keys),
            blocks=len(v),mean_rank_improvement=float(v.mean()),wins=int(sum(v>0)),ties=int(sum(v==0)),losses=int(sum(v<0))))
    common.dump(HERE/'block_verification_summary.json',summaries)
    print('PAIR',pd.DataFrame(summaries).to_string(index=False),flush=True)
if __name__=='__main__':main()
