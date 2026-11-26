"""One frozen cohort; exact official metric ranks, exploratory paired diagnostics."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from study import common
L=common.load('v22_authoritative_rank',HERE.parent/'div_continued_research_20261007/league.py')
def main():
    selected=common.read(HERE/'selection_freeze.json')['selected']
    refs=[r for n in L.COHORTS['preserved_fixed9'] for r in L.rows(n,True)]
    new=[common.read(p) for p in (HERE/'accounts').glob(selected+'_*/summary.json') if 'block' in p.parent.name]
    rr=[]
    for x in new:
        window=x['window'];seed=x['seed']
        rows=[r for r in refs if r['window']==window and r['seed'] in (0,seed)]+[x]
        assert len(rows)==10 and len({r['candidate'] for r in rows})==10
        a=L.rank(pd.DataFrame(rows));a['paired_seed']=seed;rr.append(a)
    a=pd.concat(rr,ignore_index=True);a.to_csv(HERE/'fixed10_blocks_ranks.csv',index=False)
    cols=['score','position','CR','Sharpe','MDD','turnover','fees','avg_stock_exposure']
    allmean=a.groupby(['paired_seed','candidate'])[cols].mean();allmean.to_csv(HERE/'fixed10_all44.csv')
    byyear=a.groupby(['paired_seed','year','candidate'])[cols].mean();byyear.to_csv(HERE/'fixed10_years.csv')
    paired=[]
    for seed in common.SEEDS:
        s=a[a.paired_seed==seed];one=s[s.candidate==selected].set_index('window');base=s[s.candidate=='LW_PAST'].set_index('window').loc[one.index]
        diff=(base.score-one.score).to_numpy();rng=np.random.default_rng(22)
        boot=rng.choice(diff,(10000,len(diff)),replace=True).mean(1)
        paired.append({'seed':seed,'windows':len(diff),'mean_rank_improvement':float(diff.mean()),
            'wins':int((diff>0).sum()),'ties':int((diff==0).sum()),'losses':int((diff<0).sum()),
            'exploratory_bootstrap95':np.quantile(boot,[.025,.975]).tolist(),
            'new_unseen_holdout':False,'history_search_corrected':False,
            'mean_return_change':float((one.CR-base.CR).mean()),'active_windows':int((one.trade_rounds>0).sum())})
    common.dump(HERE/'rank_evidence.json',{'candidate':selected,'fixed_cohort':L.COHORTS['preserved_fixed9']+[selected],
        'paired':paired,'accounts_completed':len(new),'unique_windows':a.window.nunique(),
        'official_competition_score':None,'aggregation_is_research_average':True})
    print(allmean.loc[(slice(None),[selected,'LW_PAST','BASE','cash']),:].to_string(),flush=True)
    print('PAIRED',paired,flush=True)
if __name__=='__main__':main()
