"""Separate point-mean errors from equal-stock volatility association."""
import numpy as np
import pandas as pd
from common import H,OLD,write

def main():
    z=np.load(H/'features.npz');days=z['days'];hist=z['history'];valid=z['valid'];z.close();y=np.load(H/'labels.npz')['target1'];end=np.concatenate([days[1:],['9999-12-31']]);rows=[]
    for year,stage,cut in [(2024,'development','2023-09-29'),(2025,'final','2024-12-31')]:
        train=(days>='2021-01-01')&(end<=cut)&valid&np.isfinite(y).all(axis=1)
        mu=y[train].mean(0);market_var=np.var(y[train].mean(1),ddof=1)
        for seed in [20261004,20261005]:
            for family,root in [('F0',OLD),('F1',H)]:
                for j in np.flatnonzero(np.char.startswith(days,str(year))):
                    if end[j]>str(year)+'-12-31' or not np.isfinite(y[j]).all():continue
                    s=np.load(root/'forecasts'/f'{stage}_{seed}_{year}'/(str(days[j])+'.npz'))['samples'];m=s.mean(0);emp=hist[j].mean(0);market=y[j].mean();variance=s.mean(1).var(ddof=1);ev=hist[j].mean(1).var(ddof=1)
                    rows.append({'year':year,'seed':seed,'family':family,'date':str(days[j]),'MSE_model_mean':float(np.mean((m-y[j])**2)),'MSE_training_unconditional_mean':float(np.mean((mu-y[j])**2)),'MSE_past120_mean':float(np.mean((emp-y[j])**2)),'model_market_variance':variance,'empirical_market_variance':ev,'realized_market_abs_return':abs(market),'realized_market_sq_return':market**2,'model_market_variance_sq_error':(variance-market**2)**2,'empirical_market_variance_sq_error':(ev-market**2)**2,'training_market_variance_sq_error':(market_var-market**2)**2})
    df=pd.DataFrame(rows);df.to_csv(H/'signal_decomposition_daily.csv',index=False);out=[]
    for (year,seed,family),g in df.groupby(['year','seed','family']):
        row={'year':year,'seed':seed,'family':family,'days':len(g),**g.drop(columns=['year','seed']).mean(numeric_only=True).to_dict()}
        row['model_volatility_Spearman_vs_abs_market_return']=g.model_market_variance.corr(g.realized_market_abs_return,method='spearman')
        row['empirical_volatility_Spearman_vs_abs_market_return']=g.empirical_market_variance.corr(g.realized_market_abs_return,method='spearman');out.append(row)
    pd.DataFrame(out).to_csv(H/'signal_decomposition_summary.csv',index=False)
    write('signal_decomposition_scope.json',{'new_fit_or_inference_account':0,'train_mean_ends':{'2024':'2023-09-29','2025':'2024-12-31'},'interpretation':'Point-mean MSE and descriptive variance diagnostics. One realized return is noisy evidence about conditional variance. Not a significance test or a trading strategy selection.','2025_not_used_for_tuning':True})
    print('SIGNAL_DECOMPOSITION_DONE',len(rows),flush=True)
if __name__=='__main__':main()
