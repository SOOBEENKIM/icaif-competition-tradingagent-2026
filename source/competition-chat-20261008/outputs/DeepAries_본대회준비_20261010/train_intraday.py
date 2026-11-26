"""Chronological ridge selection; no 2026 labels enter gradient/fitting."""
from pathlib import Path
import sys,json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.covariance import LedoitWolf
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'agent'))
from intraday_head import features,FEATURES

def main():
    source=ROOT.parents[1]/'work/deeparies_joint_v2/data.npz'
    d=np.load(source);times=d['times'];idx=d['events'];results=[]
    xx=np.stack([features(d['intraday'][i],d['meta'][d['day_index'][i]]) for i in idx])
    for horizon in [1,7]:
        end=idx+horizon
        valid=(end<len(times)) & d['valid'][idx] & d['valid'][np.minimum(end,len(times)-1)]
        starts=np.array([times[i][:10] for i in idx]);ends=np.array([times[min(i,len(times)-1)][:10] for i in end])
        target=np.log(d['opening'][np.minimum(end,len(times)-1)]/d['opening'][idx])
        X=xx.reshape(-1,47);Y=target.reshape(-1)
        fit=valid & (ends<'2024-01-01');select=valid & (starts>='2024-01-01') & (ends<'2025-01-01');test=valid & (starts>='2025-01-01') & (ends<'2026-01-01')
        def mask(v):return np.repeat(v,30)
        mu=X[mask(fit)].mean(0);scale=X[mask(fit)].std(0);scale=np.maximum(scale,1e-8);Z=(X-mu)/scale
        sweep=[]
        for alpha in [1.,100.,10000.]:
            m=Ridge(alpha=alpha).fit(Z[mask(fit)],Y[mask(fit)])
            pred=m.predict(Z[mask(select)]);sweep.append(dict(alpha=alpha,selection_rmse=float(np.sqrt(np.mean((pred-Y[mask(select)])**2)))))
        best=min(sweep,key=lambda r:r['selection_rmse']);train=valid & (ends<'2025-01-01');mu=X[mask(train)].mean(0);scale=np.maximum(X[mask(train)].std(0),1e-8);Z=(X-mu)/scale
        model=Ridge(alpha=best['alpha']).fit(Z[mask(train)],Y[mask(train)]);pred=model.predict(Z[mask(test)]);actual=Y[mask(test)]
        rmse=float(np.sqrt(np.mean((pred-actual)**2)));corr=float(np.corrcoef(pred,actual)[0,1]);rankics=[]
        from scipy.stats import spearmanr
        for p,y in zip(pred.reshape(-1,30),actual.reshape(-1,30)):
            r=spearmanr(p,y).statistic
            if np.isfinite(r):rankics.append(float(r))
        full=valid & (ends<'2026-01-01');mu=X[mask(full)].mean(0);scale=np.maximum(X[mask(full)].std(0),1e-8);model=Ridge(alpha=best['alpha']).fit(((X-mu)/scale)[mask(full)],Y[mask(full)])
        cov=LedoitWolf().fit(target[full]).covariance_
        spec=dict(horizon_steps=horizon,features=FEATURES+['asset_'+str(i) for i in range(30)],feature_mean=mu.tolist(),feature_scale=scale.tolist(),coefficient=model.coef_.tolist(),intercept=float(model.intercept_),target_covariance=cov.tolist(),selected_alpha=best['alpha'],selection_sweep=sweep,retrospective_2025_rmse=rmse,retrospective_2025_ic=corr,retrospective_2025_rankic=float(np.mean(rankics)),test_was_previously_inspected=True,training='2021-2023 alpha selection 2024, retrospective 2025 audit; final refit 2021-2025',target='log original observed hourly-grid open[i+h]/open[i]; exact competition minute-open not available for training',source=str(source),future_inputs=False,refit_events=int(full.sum()))
        path=ROOT/'agent'/f'intraday_head_h{horizon}.json';path.write_text(json.dumps(spec,indent=2)+'\n');results.append({k:spec[k] for k in ['horizon_steps','selected_alpha','retrospective_2025_rmse','retrospective_2025_ic','retrospective_2025_rankic','refit_events']});print(json.dumps(results[-1]),flush=True)
    (ROOT/'stage2_training.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
