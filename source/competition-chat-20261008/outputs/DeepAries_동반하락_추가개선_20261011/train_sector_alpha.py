from pathlib import Path
import sys,time,json,argparse
import numpy as np,joblib
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'dependencies'))
import lightgbm as lgb
from sector_alpha import sector_features

def main(horizon):
    started=time.time();d=dict(np.load(ROOT.parent/'DeepAries_정렬개선_20261010/aligned_data.npz'));calendar=np.load(WS/'work/deeparies_joint_v2/data.npz')['days'].tolist();dm={v:i for i,v in enumerate(calendar)};lookup={v:i for i,v in enumerate(d['times'])}
    dest=np.array([lookup.get(calendar[dm[day]+horizon]+t[10:],-1) if dm[day]+horizon<len(calendar) else -1 for day,t in zip(d['days'],d['times'])]);safe=np.maximum(dest,0);ends=d['days'][safe];valid=(dest>=0)&d['valid']&d['valid'][safe]
    y=np.log(d['execution'][safe]/d['execution']);y-=y.mean(1,keepdims=True)
    masks=dict(train=valid&(ends<'2024-01-01'),select=valid&(d['days']>='2024-01-01')&(ends<'2025-01-01'),audit=valid&(d['days']>='2025-01-01')&(ends<'2026-01-01'),through2024=valid&(ends<'2025-01-01'),full=valid&(ends<'2026-01-01'))
    symbols='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split();groups=json.loads((ROOT/'runtime/agent/universe.json').read_text())['sectors'];codes=np.zeros(30,int)
    for k,members in enumerate(groups.values()):
        for s in members:codes[symbols.index(s)]=k
    x=np.zeros((len(y),30,66),np.float32)
    for i in np.flatnonzero(valid):x[i]=sector_features(d['ex'][i],d['meta'][i],d['X'][i],codes)
    scale=float(y[masks['train']].std());seeds=[20261010,20261011]
    def score(p,y):
        a=rankdata(p,axis=1);b=rankdata(y,axis=1);a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
        return dict(rmse=float(np.sqrt(np.mean((p-y)**2))),rankic=float(np.mean((a*b).sum(1)/np.maximum(1e-12,np.sqrt((a*a).sum(1)*(b*b).sum(1))))))
    def fit(mask,g,s):return lgb.LGBMRegressor(n_estimators=160,learning_rate=.03,min_child_samples=200,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_alpha=.1,random_state=s,n_jobs=4,verbosity=-1,**g).fit(x[mask].reshape(-1,66),y[mask].ravel()/scale,categorical_feature=[65])
    def predict(models,mask):
        p=np.stack([m.predict(x[mask].reshape(-1,66)).reshape(-1,30)*scale for m in models]);return p-p.mean(2,keepdims=True)
    grid=[]
    for g in [dict(num_leaves=7,reg_lambda=100.),dict(num_leaves=15,reg_lambda=100.),dict(num_leaves=7,reg_lambda=1000.)]:
        models=[fit(masks['train'],g,s) for s in seeds];p=predict(models,masks['select']).mean(0);truth=y[masks['select']];beta=float(np.clip(np.sum(p*truth)/max(1e-16,np.sum(p*p)),0,1));row=dict(parameters=g,beta=beta,selection_2024=score(p*beta,truth));grid.append(row);print(json.dumps(dict(event='SECTOR_ALPHA_SELECTION',**row)),flush=True)
    selected=min(grid,key=lambda z:z['selection_2024']['rmse']);g=selected['parameters'];beta=selected['beta'];models=[fit(masks['train'],g,s) for s in seeds];p=predict(models,masks['select'])*beta;confidence=float(np.sqrt(np.mean(p.mean(0)**2)))
    audit_models=[fit(masks['through2024'],g,s) for s in seeds];audit=score(predict(audit_models,masks['audit']).mean(0)*beta,y[masks['audit']]);spec=dict(models=[fit(masks['full'],g,s) for s in seeds],target_scale=scale,calibration_beta=beta,confidence_scale_2024=confidence,sector_codes=codes.tolist(),selected=selected,grid=grid,retrospective_2025=audit,training_last_target=str(max(ends[masks['full']])),no2026_gradient_labels=True,individual_stock_identifier=False,seeds=seeds,label=f'{horizon}session samewallclock crosssectional logreturn',horizon_sessions=horizon,feature_count=66)
    joblib.dump(spec,ROOT/f'sector_alpha_h{horizon*7}.joblib');report={k:v for k,v in spec.items() if k!='models'};report.update(events={k:int(m.sum()) for k,m in masks.items()},target_endpoint_maxima={k:str(max(ends[m])) for k,m in masks.items()},elapsed_seconds=time.time()-started)
    (ROOT/f'SECTOR_ALPHA_H{horizon}_TRAINING.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(event='SECTOR_ALPHA_REFIT_DONE',**report)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--horizon',type=int,choices=[1,5,20],default=1);main(p.parse_args().horizon)
