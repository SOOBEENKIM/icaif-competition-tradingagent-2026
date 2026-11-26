"""Fit2021-2023, choose2024, audit2025, refit through2025 only."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import json,time
import numpy as np,joblib
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.covariance import LedoitWolf
from linear_head import features
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
ALPHAS=[1000.,10000.,100000.]

def metric(model,x,y):
    pred=model.predict(x).reshape(-1,30);truth=y.reshape(-1,30)
    rankic=np.mean([spearmanr(a,b).statistic for a,b in zip(pred,truth)])
    return dict(rankic=float(rankic),rmse=float(np.sqrt(np.mean((pred-truth)**2))))

def main():
    d=np.load(WS/'work/deeparies_joint_v2/data.npz');ix=d['events'];times=d['times'];day=d['day_index'];start=np.array([v[:10] for v in times[ix]])
    x=np.stack([features(d['intraday'][i],d['meta'][day[i]],d['X'][day[i]]) for i in ix]).reshape(-1,220)
    records=[];started=time.time()
    for h in (1,7,35):
        endpoint=ix+h;safe=np.minimum(endpoint,len(times)-1);end=np.array([v[:10] for v in times[safe]])
        valid=(endpoint<len(times))&d['valid'][ix]&d['valid'][safe]
        y=np.log(d['opening'][safe]/d['opening'][ix]);relative=y-y.mean(1,keepdims=True);flat=relative.ravel();rep=lambda z:np.repeat(z,30)
        fit=valid&(end<'2024-01-01');sel=valid&(start>='2024-01-01')&(end<'2025-01-01');audit=valid&(start>='2025-01-01')&(end<'2026-01-01')
        full=valid&(end<'2026-01-01');through2024=valid&(end<'2025-01-01')
        sweep=[]
        for alpha in ALPHAS:
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver='cholesky')).fit(x[rep(fit)],flat[rep(fit)])
            row=dict(horizon_steps=h,alpha=alpha,selection_2024=metric(model,x[rep(sel)],flat[rep(sel)]));sweep.append(row)
        best=max(sweep,key=lambda v:v['selection_2024']['rankic'])
        def train(mask):return make_pipeline(StandardScaler(),Ridge(alpha=best['alpha'],solver='cholesky')).fit(x[rep(mask)],flat[rep(mask)])
        am=train(through2024);ametric=metric(am,x[rep(audit)],flat[rep(audit)]);joblib.dump(dict(model=am,horizon_days=h/7,selection=best),ROOT/f'linear_audit_h{h}.joblib')
        final=train(full);cov=LedoitWolf().fit(y[full]).covariance_/(h/7)
        spec=dict(model=final,covariance=cov,horizon_days=h/7,selection=best,retrospective_2025=ametric,feature_count=220,training_last_target=max(end[full]),fit_origins=int(fit.sum()),selection_origins=int(sel.sum()),audit_origins=int(audit.sum()),refit_origins=int(full.sum()),target='cross-sectional log(open[t+h]/open[t])',input_contract='completed hourly surrogate, previous completed daily history',execution_grid_exact_competition_match=False,covariance_units='daily return covariance: observed h-step covariance / (h/7)',unseen_2026_labels_used_in_fit=False)
        joblib.dump(spec,ROOT/f'linear_h{h}.joblib');records.append({k:v for k,v in spec.items() if k not in ('model','covariance')});(ROOT/'training_results.json').write_text(json.dumps(records,indent=2)+'\n')
        print(json.dumps(dict(event='historical_linear_fit_complete',horizon_steps=h,elapsed_seconds=time.time()-started)),flush=True)

if __name__=='__main__':main()
