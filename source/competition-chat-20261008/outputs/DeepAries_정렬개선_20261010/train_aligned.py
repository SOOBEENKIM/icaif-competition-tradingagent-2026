"""Chronological forecasting on newly observed :30 training opens."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import json,time,sys
import numpy as np,joblib
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from aligned_head import features
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
GRID=[dict(max_leaf_nodes=7,l2_regularization=10.,max_iter=100),dict(max_leaf_nodes=15,l2_regularization=100.,max_iter=100),dict(max_leaf_nodes=7,l2_regularization=1000.,max_iter=150)]

def measure(model,x,y,scale):
    p=(model.predict(x)*scale).reshape(-1,30);truth=y.reshape(-1,30)
    return dict(rankic=float(np.mean([spearmanr(a,b).statistic for a,b in zip(p,truth)])),rmse=float(np.sqrt(np.mean((p-truth)**2)))),p

def main():
    d={k:v for k,v in np.load(ROOT/'aligned_data.npz').items()};historic=np.load(WS/'work/deeparies_joint_v2/data.npz');calendar=historic['days'].tolist();lookup={v:i for i,v in enumerate(d['times'].tolist())};daymap={v:i for i,v in enumerate(calendar)}
    x=np.zeros((len(d['valid']),30,66),np.float32)
    for i in np.flatnonzero(d['valid']):x[i]=features(d['ex'][i],d['meta'][i],d['X'][i])
    x=x.reshape(-1,66);start=d['days'];records=[];started=time.time()
    for h in (1,7,35):
        if h==1:
            endidx=np.minimum(np.arange(len(start))+1,len(start)-1);exists=np.arange(len(start))+1<len(start)
        else:
            endidx=[]
            for day,t in zip(start,d['times']):
                k=daymap[day]+h//7;dest=calendar[k]+t[10:] if k<len(calendar) else 'unavailable';endidx.append(lookup.get(dest,-1))
            endidx=np.array(endidx);exists=endidx>=0;endidx=np.maximum(endidx,0)
        ends=start[endidx];valid=exists&d['valid']&d['valid'][endidx]
        y=np.log(d['execution'][endidx]/d['execution']);y=y-y.mean(1,keepdims=True);flat=y.ravel();rep=lambda z:np.repeat(z,30)
        fit=valid&(ends<'2024-01-01');sel=valid&(start>='2024-01-01')&(ends<'2025-01-01');audit=valid&(start>='2025-01-01')&(ends<'2026-01-01');through2024=valid&(ends<'2025-01-01');full=valid&(ends<'2026-01-01');scale=float(np.std(y[fit]))
        if scale<=0 or not np.isfinite(scale):raise ValueError('Invalid historical scale')
        def train(mask,parameters):
            return HistGradientBoostingRegressor(learning_rate=.05,min_samples_leaf=200,early_stopping=False,categorical_features=[False]*65+[True],random_state=20261010,**parameters).fit(x[rep(mask)],flat[rep(mask)]/scale)
        sweep=[]
        for g in GRID:
            model=train(fit,g);score,p=measure(model,x[rep(sel)],flat[rep(sel)],scale);sweep.append(dict(parameters=g,selection_2024=score));print(json.dumps(dict(event='aligned_selection_complete',horizon=h,leaves=g['max_leaf_nodes'],elapsed_seconds=time.time()-started)),flush=True)
        best=max(sweep,key=lambda r:r['selection_2024']['rankic']);calmodel=train(fit,best['parameters']);score,p=measure(calmodel,x[rep(sel)],flat[rep(sel)],scale);p=p-p.mean(1,keepdims=True);truth=y[sel];beta=float(np.clip((p*truth).sum()/max(1e-16,(p*p).sum()),0,1))
        am=train(through2024,best['parameters']);auditmetric,_=measure(am,x[rep(audit)],flat[rep(audit)],scale);joblib.dump(dict(model=am,target_scale=scale,calibration_beta=beta,horizon_days=h/7),ROOT/f'aligned_audit_h{h}.joblib')
        final=train(full,best['parameters']);spec=dict(model=final,target_scale=scale,calibration_beta=beta,horizon_days=h/7,selection=best,retrospective_2025=auditmetric,feature_count=66,training_last_target=max(ends[full]),last_selection_target=max(ends[sel]),training_events=int(fit.sum()),refit_events=int(full.sum()),label='cross-sectional log(normalized observed :30 open destination / observed :30 open execution)',source_quote_anchor='completed30min candle ending no later than execution minus30minutes',source_volume_reference='previous completed source session volume /13',normalized_historical_price_basis=True,actual_organizer_feed_verified=False,no_2026_training_labels=True)
        spec['source_volume_reference']='log1p(complete30min raw share volume)/20; same fit and inference formula'
        joblib.dump(spec,ROOT/f'aligned_h{h}.joblib');records.append({k:v for k,v in spec.items() if k!='model'});(ROOT/'aligned_training_results.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(dict(event='aligned_refit_complete',horizon=h,elapsed_seconds=time.time()-started)),flush=True)

if __name__=='__main__':main()
