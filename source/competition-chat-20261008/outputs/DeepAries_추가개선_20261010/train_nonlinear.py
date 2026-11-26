"""Fixed chronological selection; no 2026 targets enter any fit."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import json,time
import joblib,numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.covariance import LedoitWolf
from nonlinear_head import features
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
GRID=[dict(max_leaf_nodes=7,l2_regularization=100.,max_iter=100),dict(max_leaf_nodes=15,l2_regularization=100.,max_iter=150),dict(max_leaf_nodes=15,l2_regularization=1000.,max_iter=150)]

def score(model,X,Y):
    p=model.predict(X).reshape(-1,30);y=Y.reshape(-1,30)
    # Cross-sectional rank is more relevant to allocation than a market-wide RMSE.
    return dict(rmse=float(np.sqrt(np.mean((p-y)**2))),ic=float(np.corrcoef(p.ravel(),y.ravel())[0,1]),rankic=float(np.mean([spearmanr(a,b).statistic for a,b in zip(p,y)])))

def main():
    d=np.load(WS/'work/deeparies_joint_v2/data.npz');idx=d['events'];times=d['times'];dayidx=d['day_index'];start=np.array([times[i][:10] for i in idx]);started=time.time()
    X=np.stack([features(d['intraday'][i],d['meta'][dayidx[i]],d['X'][dayidx[i]]) for i in idx]).reshape(-1,66)
    rows=[]
    for h in (7,35):
        end=idx+h;safe=np.minimum(end,len(times)-1);ends=np.array([times[i][:10] for i in safe]);valid=(end<len(times))&d['valid'][idx]&d['valid'][safe]
        Y=np.log(d['opening'][safe]/d['opening'][idx]);flat=Y.ravel();mask=lambda z:np.repeat(z,30)
        fit=valid&(ends<'2024-01-01');select=valid&(start>='2024-01-01')&(ends<'2025-01-01');audit=valid&(start>='2025-01-01')&(ends<'2026-01-01')
        sweep=[]
        for k,g in enumerate(GRID):
            model=HistGradientBoostingRegressor(learning_rate=.05,min_samples_leaf=200,early_stopping=False,categorical_features=[False]*65+[True],random_state=20261010,**g).fit(X[mask(fit)],flat[mask(fit)])
            row=dict(horizon_steps=h,setting=k,parameters=g,selection_2024=score(model,X[mask(select)],flat[mask(select)]));sweep.append(row)
            (ROOT/f'selection_h{h}_{k}.json').write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(dict(event='selection_complete',horizon=h,setting=k,elapsed_seconds=time.time()-started)),flush=True)
        best=max(sweep,key=lambda v:v['selection_2024']['rankic']);g=best['parameters']
        def train(on):return HistGradientBoostingRegressor(learning_rate=.05,min_samples_leaf=200,early_stopping=False,categorical_features=[False]*65+[True],random_state=20261010,**g).fit(X[mask(on)],flat[mask(on)])
        through2024=valid&(ends<'2025-01-01');auditmodel=train(through2024);result=score(auditmodel,X[mask(audit)],flat[mask(audit)]);joblib.dump(dict(model=auditmodel,horizon_days=h/7,covariance=LedoitWolf().fit(Y[through2024]/(h/7)).covariance_),ROOT/f'audit_head_h{h}.joblib')
        full=valid&(ends<'2026-01-01');model=train(full);spec=dict(model=model,covariance=LedoitWolf().fit(Y[full]/(h/7)).covariance_,horizon_days=h/7,selection=best,retrospective_2025=result,train_last_target=max(ends[full]),refit_events=int(full.sum()),source='Provided hourly grid; no exact competition-minute training price claim',feature_count=66)
        joblib.dump(spec,ROOT/f'head_h{h}.joblib');rows.append({k:v for k,v in spec.items() if k not in ['model','covariance']})
        (ROOT/'training_results.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(dict(event='expert_refit_complete',horizon=h,elapsed_seconds=time.time()-started)),flush=True)
if __name__=='__main__':main()
