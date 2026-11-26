"""Chronological actual LightGBM experts, purged at target endpoints."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import sys,time,json,hashlib
import numpy as np,torch,joblib
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'dependencies'))
import lightgbm as lgb
from features import features

def metrics(p,y):
    p=p-p.mean(1,keepdims=True)
    a=rankdata(p,axis=1);b=rankdata(y,axis=1);a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    ic=(a*b).sum(1)/np.maximum(1e-12,np.sqrt((a*a).sum(1)*(b*b).sum(1)))
    return dict(rankic=float(ic.mean()),rmse=float(np.sqrt(np.mean((p-y)**2))),directional_accuracy=float(((p>0)==(y>0)).mean()))

def main():
    ranking="--ranking" in sys.argv
    horizon=5
    contract=json.loads((ROOT/'EXPERIMENT_CONTRACT.json').read_text())
    model_name="lightgbm_rank_h35.joblib" if ranking else "lightgbm_h35.joblib"
    report_name="TRAINING_H5_RANK_RESULTS.json" if ranking else "TRAINING_H5_RESULTS.json"
    started=time.time();contract=json.loads((ROOT/'EXPERIMENT_CONTRACT.json').read_text())
    path=ROOT.parent/'DeepAries_정렬개선_20261010/aligned_data.npz'
    d=dict(np.load(path));calendar=np.load(WS/'work/deeparies_joint_v2/data.npz')['days'].tolist()
    lookup={t:i for i,t in enumerate(d['times'])};daymap={v:i for i,v in enumerate(calendar)}
    destination=np.array([lookup.get(calendar[daymap[day]+horizon]+t[10:],-1) if daymap[day]+horizon<len(calendar) else -1 for day,t in zip(d['days'],d['times'])])
    safe=np.maximum(destination,0);ends=d['days'][safe]
    valid=(destination>=0)&d['valid']&d['valid'][safe]
    y=np.log(d['execution'][safe]/d['execution']);y-=y.mean(1,keepdims=True)
    valid&=np.isfinite(y).all(1)
    masks=dict(train=valid&(ends<'2024-01-01'),select=valid&(d['days']>='2024-01-01')&(ends<'2025-01-01'),audit=valid&(d['days']>='2025-01-01')&(ends<'2026-01-01'),through2024=valid&(ends<'2025-01-01'),full=valid&(ends<'2026-01-01'))
    assert max(ends[masks['train']])<'2024-01-01' and max(ends[masks['select']])<'2025-01-01'
    import pandas as pd
    src=pd.to_datetime(d['source_ends']);execution=pd.to_datetime(d['times'])
    assert ((execution-src)[d['valid']]>=pd.Timedelta(minutes=30)).all()
    x=np.zeros((len(valid),30,66),np.float32)
    for i in np.flatnonzero(valid):x[i]=features(d['ex'][i],d['meta'][i],d['X'][i])
    scale=1. if ranking else float(np.std(y[masks['train']]));records=[]
    def fit(mask,g,seed):
        model=(lgb.LGBMRanker if ranking else lgb.LGBMRegressor)(n_estimators=contract['trees'],learning_rate=contract['learning_rate'],min_child_samples=200,
           max_depth=-1,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_alpha=.1,random_state=seed,n_jobs=4,verbosity=-1,**g)
        if ranking:
            labels=((rankdata(y[mask],axis=1,method='ordinal')-1)//6).astype(int).ravel()
            return model.fit(x[mask].reshape(-1,66),labels,group=[30]*int(mask.sum()),categorical_feature=[65])
        return model.fit(x[mask].reshape(-1,66),y[mask].ravel()/scale,categorical_feature=[65])
    for g in contract['tree_grid']:
        models=[fit(masks['train'],g,seed) for seed in contract['seeds']]
        pred=np.mean([m.predict(x[masks['select']].reshape(-1,66)).reshape(-1,30)*scale for m in models],axis=0)
        pred-=pred.mean(1,keepdims=True);score=metrics(pred,y[masks['select']])
        beta=float(np.clip((pred*y[masks['select']]).sum()/max(1e-16,(pred*pred).sum()),0,1))
        row=dict(parameters=g,selection_2024=score,beta=beta,calibrated_selection_2024=metrics(pred*beta,y[masks['select']]));records.append(row)
        print(json.dumps(dict(event='LIGHTGBM_2024_SELECTION',**row,elapsed=time.time()-started)),flush=True)
    best=min(records,key=lambda r:r['calibrated_selection_2024']['rmse']);beta=best['beta'];g=best['parameters']
    models=[fit(masks['train'],g,s) for s in contract['seeds']]
    select_predictions=np.stack([m.predict(x[masks['select']].reshape(-1,66)).reshape(-1,30)*scale*beta for m in models]);select_predictions-=select_predictions.mean(2,keepdims=True)
    p=select_predictions.mean(0);truth=y[masks['select']]
    # Calibration scale is prediction magnitude, not outcome RMSE: raw outcome noise
    # dwarfs conditional return and would suppress every trade.
    disagreement_scale=float(np.sqrt(np.mean((select_predictions[0]-select_predictions[1])**2)))
    confidence_scale=float(np.sqrt(np.mean(p*p)))
    audit_models=[fit(masks['through2024'],g,s) for s in contract['seeds']]
    ap=np.mean([m.predict(x[masks['audit']].reshape(-1,66)).reshape(-1,30)*scale*beta for m in audit_models],axis=0);ap-=ap.mean(1,keepdims=True)
    audit=metrics(ap,y[masks['audit']]);np.savez_compressed(ROOT/('chronological_h5_rank_predictions.npz' if ranking else 'chronological_h5_predictions.npz'),selection=p,selection_truth=truth,audit=ap,audit_truth=y[masks['audit']],selection_times=d['times'][masks['select']],audit_times=d['times'][masks['audit']])
    spec=dict(models=[fit(masks['full'],g,s) for s in contract['seeds']],target_scale=scale,calibration_beta=beta,disagreement_scale_2024=disagreement_scale,confidence_scale_2024=confidence_scale,selection=best,retrospective_2025=audit,horizon_days=horizon,feature_count=66,training_last_target=max(ends[masks['full']]),lightgbm_version=lgb.__version__,no_2026_training_labels=True)
    joblib.dump(spec,ROOT/model_name)
    report={k:v for k,v in spec.items() if k!='models'}
    report.update(objective='lambdarank cross-sectional quintiles' if ranking else 'squared_error cross-sectional returns',grid=records,events={k:int(m.sum()) for k,m in masks.items()},target_endpoint_maxima={k:str(max(ends[m])) for k,m in masks.items()},dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),elapsed_seconds=time.time()-started,source_asof_order_passed=True,raw_vs_adjusted_price_basis_limitation=json.loads((path.parent/'aligned_data_contract.json').read_text())['daily_scale_normalization'])
    (ROOT/report_name).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(event='LIGHTGBM_FINAL_REFIT_COMPLETE',**report)),flush=True)

if __name__=='__main__':main()
