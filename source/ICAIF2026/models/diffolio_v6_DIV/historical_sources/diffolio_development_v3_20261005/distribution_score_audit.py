"""Empirical-distribution ES includes diagonal pairs; legacy checkpoint unchanged."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from common import H,OLD,write

def main():
    z=np.load(H/'features.npz');days=z['days'];hist=z['history'];z.close()
    y=np.load(H/'labels.npz')['target1'];lookup={str(d):j for j,d in enumerate(days)};rows=[]
    for year,stage in [(2024,'development'),(2025,'final')]:
        for seed in [20261004,20261005]:
            for d in days[np.char.startswith(days,str(year))]:
                j=lookup[str(d)]
                if j+1>=len(days) or not str(days[j+1]).startswith(str(year)) or not np.isfinite(y[j]).all():continue
                for family,root in [('F0',OLD),('F1',H)]:
                    p=root/'forecasts'/f'{stage}_{seed}_{year}'/(str(d)+'.npz')
                    if not p.exists():continue
                    s=np.load(p)['samples'];k=len(s);pair=pdist(s).mean();legacy=np.linalg.norm(s-y[j],axis=1).mean()-.5*pair
                    rows.append({'year':year,'seed':seed,'date':str(d),'predictor':family,'ES_legacy':legacy,'ES_empirical_distribution':legacy+.5*pair/k})
                s=hist[j];k=len(s);pair=pdist(s).mean();legacy=np.linalg.norm(s-y[j],axis=1).mean()-.5*pair
                rows.append({'year':year,'seed':seed,'date':str(d),'predictor':'EMP120','ES_legacy':legacy,'ES_empirical_distribution':legacy+.5*pair/k})
    df=pd.DataFrame(rows);df.to_csv(H/'distribution_score_audit.csv',index=False)
    df.groupby(['year','seed','predictor'])[['ES_legacy','ES_empirical_distribution']].mean().reset_index().to_csv(H/'distribution_score_audit_means.csv',index=False)
    write('score_audit_scope.json',{'new_neural_inference':0,'new_fit':0,'checkpoint_selection_unchanged':True,'reason':'Legacy off-diagonal ES is an estimator assuming IID draws; antithetic scenarios are dependent. Report the score of the actual empirical distribution including diagonal pairs too.','CRPS':'already includes all pairs','does_not_change_financial_or_promotion_rules':True})
    print('DISTRIBUTION_SCORE_AUDIT_DONE',len(rows),flush=True)
if __name__=='__main__':main()
