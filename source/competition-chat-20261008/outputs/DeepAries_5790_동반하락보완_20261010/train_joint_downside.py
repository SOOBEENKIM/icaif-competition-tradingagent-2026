"""Chronological pair co-loss model, not symbol-specific portfolio rules."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,joblib
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'dependencies'))
import lightgbm as lgb
from joint_downside_model import PAIRS,pair_features,positive_matrix

def main():
    multiple='--multi-origin' in sys.argv
    worst='--worst3' in sys.argv
    started=time.time();path=ROOT.parent/'DeepAries_정렬개선_20261010/aligned_data.npz';d=dict(np.load(path));calendar=np.load(WS/'work/deeparies_joint_v2/data.npz')['days'].tolist();lookup={t:i for i,t in enumerate(d['times'])};dm={day:i for i,day in enumerate(calendar)}
    horizons=[1,2,3] if worst else [1]
    dest=np.array([[lookup.get(calendar[dm[day]+h]+t[10:],-1) if dm[day]+h<len(calendar) else -1 for day,t in zip(d['days'],d['times'])] for h in horizons]);safe=np.maximum(dest,0);valid=(dest>=0).all(0)&d['valid']&d['valid'][safe].all(0)
    # One origin per session prevents near-identical overlapping hours from
    # being counted as independent pair observations. Fixed before2026replays.
    ix=[]
    for day in sorted(set(d['days'])):
        choices=np.flatnonzero(valid&(d['days']==day))
        if not len(choices):continue
        selected=np.unique([choices[0],choices[len(choices)//2],choices[-1]]) if multiple else choices[:1]
        ix.extend(selected.tolist())
    ix=np.asarray(ix)
    ends=d['days'][safe[-1,ix]];days=d['days'][ix];ret=np.log(d['execution'][safe[:,ix]]/d['execution'][ix][None]);down=np.maximum(-ret,0);i,j=PAIRS.T;y=np.max(down[:,:,i]*down[:,:,j],axis=0)
    symbols='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split();sectors=json.loads((ROOT/'runtime/agent/universe.json').read_text())['sectors'];codes=np.zeros(30,int)
    for code,members in enumerate(sectors.values()):
        for symbol in members:codes[symbols.index(symbol)]=code
    x=np.stack([pair_features(d['ex'][k],d['meta'][k],d['X'][k],codes) for k in ix])
    masks=dict(train=ends<'2024-01-01',select=(days>='2024-01-01')&(ends<'2025-01-01'),audit=(days>='2025-01-01')&(ends<'2026-01-01'),through2024=ends<'2025-01-01',full=ends<'2026-01-01')
    scale=float(np.maximum(np.std(y[masks['train']]),1e-8));seeds=[20261010,20261011]
    def fit(mask,lam,seed):return lgb.LGBMRegressor(n_estimators=120,num_leaves=7,learning_rate=.03,min_child_samples=500,reg_lambda=lam,reg_alpha=.1,subsample=.8,subsample_freq=1,colsample_bytree=.8,random_state=seed,n_jobs=4,verbosity=-1).fit(x[mask].reshape(-1,137),y[mask].ravel()/scale,categorical_feature=[135,136])
    def predict(models,mask):return np.maximum(0,np.mean([m.predict(x[mask].reshape(-1,137)).reshape(-1,465) for m in models],axis=0)*scale)
    def score(p,truth):return dict(rmse=float(np.sqrt(np.mean((p-truth)**2))),off_diagonal_rmse=float(np.sqrt(np.mean((p[:,i!=j]-truth[:,i!=j])**2))))
    prior=y[masks['train']].mean(0);truth=y[masks['select']];grid=[]
    for lam in [100.,1000.]:
        models=[fit(masks['train'],lam,s) for s in seeds];p=predict(models,masks['select']);delta=p-prior;beta=float(np.clip(np.sum(delta*(truth-prior))/max(1e-16,np.sum(delta*delta)),0,1));cal=prior+beta*delta
        row=dict(reg_lambda=lam,calibration_beta=beta,selection_2024=score(cal,truth),prior_2024=score(np.broadcast_to(prior,truth.shape),truth));grid.append(row);print(json.dumps(dict(event='JOINT_DOWNSIDE_2024_SELECTION',**row)),flush=True)
    selected=min(grid,key=lambda z:z['selection_2024']['rmse']);lam=selected['reg_lambda'];beta=selected['calibration_beta']
    audit_models=[fit(masks['through2024'],lam,s) for s in seeds];prior_audit=y[masks['through2024']].mean(0);p=predict(audit_models,masks['audit']);ap=prior_audit+beta*(p-prior_audit);audit=score(ap,y[masks['audit']]);audit_prior=score(np.broadcast_to(prior_audit,ap.shape),y[masks['audit']])
    spec=dict(models=[fit(masks['full'],lam,s) for s in seeds],target_scale=scale,prior_pair_moment=y[masks['full']].mean(0).tolist(),calibration_beta=beta,selected=selected,grid=grid,retrospective_2025=audit,prior_2025=audit_prior,sector_codes=codes.tolist(),training_last_target=str(max(ends[masks['full']])),no2026_gradient_labels=True,target='next session same wallclock absolute downside product max(-logreturn_i,0)*max(-logreturn_j,0)',feature_count=137,pair_count=465,seeds=seeds)
    suffix=('_intraday' if multiple else '')+('_worst3' if worst else '')
    spec.update(origins_per_session=3 if multiple else 1,origin_rule='first,middle,lastvalid,chronologicaldategroups' if multiple else 'firstvalid',overlapping_targets_not_independent=True)
    if worst:spec.update(target='maximum simultaneous downside product over next1/2/3 sessions at same wallclock; not separate nonsimultaneous perasset minima',future_path_sessions=3)
    joblib.dump(spec,ROOT/f'joint_downside{suffix}_h7.joblib');report={k:v for k,v in spec.items() if k!='models'};report.update(events={k:int(m.sum()) for k,m in masks.items()},target_endpoint_maxima={k:str(max(ends[m])) for k,m in masks.items()},dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),elapsed_seconds=time.time()-started,original_paper_reproduction=False)
    (ROOT/f'JOINT_DOWNSIDE{suffix.upper()}_TRAINING.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(event='JOINT_DOWNSIDE_REFIT_DONE',**{k:v for k,v in report.items() if k!='prior_pair_moment'})),flush=True)

if __name__=='__main__':main()
