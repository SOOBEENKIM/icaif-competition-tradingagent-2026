"""One-session absolute return10th percentile; no2026labels."""
from pathlib import Path
import sys,json,time
import numpy as np,joblib
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'dependencies'))
import lightgbm as lgb
from features import features

def main():
    started=time.time();d=dict(np.load(ROOT.parent/'DeepAries_정렬개선_20261010/aligned_data.npz'));calendar=np.load(WS/'work/deeparies_joint_v2/data.npz')['days'].tolist();lookup={t:i for i,t in enumerate(d['times'])};dm={v:i for i,v in enumerate(calendar)}
    destination=np.array([lookup.get(calendar[dm[day]+1]+t[10:],-1) if dm[day]+1<len(calendar) else -1 for day,t in zip(d['days'],d['times'])]);safe=np.maximum(destination,0);ends=d['days'][safe]
    valid=(destination>=0)&d['valid']&d['valid'][safe];y=np.log(d['execution'][safe]/d['execution']);valid&=np.isfinite(y).all(1)
    masks=dict(train=valid&(ends<'2024-01-01'),select=valid&(d['days']>='2024-01-01')&(ends<'2025-01-01'),audit=valid&(d['days']>='2025-01-01')&(ends<'2026-01-01'),through2024=valid&(ends<'2025-01-01'),full=valid&(ends<'2026-01-01'))
    x=np.zeros((len(y),30,66),np.float32)
    for i in np.flatnonzero(valid):x[i]=features(d['ex'][i],d['meta'][i],d['X'][i])
    seeds=[20261010,20261011];quantile=.1
    def score(p,y):return dict(pinball=float(np.maximum(quantile*(y-p),(quantile-1)*(y-p)).mean()),fraction_below_predicted_tail=float((y<p).mean()),mean_prediction=float(p.mean()))
    def fit(mask,lam,seed):return lgb.LGBMRegressor(objective='quantile',alpha=quantile,n_estimators=160,learning_rate=.03,num_leaves=7,min_child_samples=200,reg_lambda=lam,reg_alpha=.1,subsample=.8,subsample_freq=1,colsample_bytree=.8,random_state=seed,n_jobs=4,verbosity=-1).fit(x[mask].reshape(-1,66),y[mask].ravel(),categorical_feature=[65])
    grid=[]
    for lam in [100.,1000.]:
        models=[fit(masks['train'],lam,s) for s in seeds];p=np.mean([m.predict(x[masks['select']].reshape(-1,66)).reshape(-1,30) for m in models],axis=0)
        row=dict(reg_lambda=lam,selection_2024=score(p,y[masks['select']]));grid.append(row);print(json.dumps(dict(event='TAIL_RISK_2024_SELECTION',**row)),flush=True)
    selected=min(grid,key=lambda z:z['selection_2024']['pinball']);lam=selected['reg_lambda'];models=[fit(masks['through2024'],lam,s) for s in seeds];p=np.mean([m.predict(x[masks['audit']].reshape(-1,66)).reshape(-1,30) for m in models],axis=0)
    audit=score(p,y[masks['audit']]);spec=dict(models=[fit(masks['full'],lam,s) for s in seeds],quantile=quantile,selected=selected,grid=grid,retrospective_2025=audit,training_last_target=str(max(ends[masks['full']])),no_2026_training_labels=True,label='one session absolute log return, same wallclock execution; no cross-sectional centering',seeds=seeds)
    joblib.dump(spec,ROOT/'lightgbm_tail_h7.joblib');report={k:v for k,v in spec.items() if k!='models'};report.update(target_endpoint_maxima={k:str(max(ends[v])) for k,v in masks.items()},events={k:int(v.sum()) for k,v in masks.items()},elapsed_seconds=time.time()-started)
    (ROOT/'TAIL_RISK_TRAINING.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(event='TAIL_RISK_REFIT_DONE',**report)),flush=True)

if __name__=='__main__':main()
