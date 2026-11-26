from pathlib import Path
import numpy as np,json,time
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from rank_tree import xgb,standardized
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
def historical_features(d,idx):
    e=d['intraday'][idx,:30].astype('float32');m=d['meta'][d['day_index'][idx]];x=d['X'][d['day_index'][idx],:30]
    n=len(idx);parts=[e,m,e[:,:,:1]-e[:,:,:1].mean(1,keepdims=True),np.broadcast_to(e.mean(1,keepdims=True),(n,30,6)),np.broadcast_to(m.mean(1,keepdims=True),(n,30,10))]
    for h in [1,5,20]:
        z=x[:,:,-h:,:5];parts.extend([z.mean(2),z.std(2)])
    parts.extend([m[:,:,0:1]/np.maximum(m[:,:,8:9],.005),m[:,:,1:2]/np.maximum(m[:,:,8:9],.005),np.broadcast_to(np.eye(30,dtype='float32'),(n,30,30))])
    return np.concatenate(parts,axis=2).reshape(-1,95)
def main():
    d=np.load(WS/'work/deeparies_joint_v2/data.npz');idx=d['events'];times=d['times'];X=historical_features(d,idx);np.save(ROOT/'historical_tree_features.npy',X);start=np.array([times[i][:10] for i in idx]);results=[]
    grid=[dict(max_depth=3,n_estimators=150,objective='rank:pairwise'),dict(max_depth=3,n_estimators=300,objective='rank:ndcg'),dict(max_depth=5,n_estimators=150,objective='rank:ndcg')]
    for h in [7,35]:
        end=idx+h;safe=np.minimum(end,len(times)-1);ends=np.array([times[i][:10] for i in safe]);valid=(end<len(times))&d['valid'][idx]&d['valid'][safe];Y=np.log(d['opening'][safe]/d['opening'][idx]);labels=np.argsort(np.argsort(Y,axis=1),axis=1).ravel();mask=lambda v:np.repeat(v,30)
        pre=valid&(ends<'2024-01-01');select=valid&(start>='2024-01-01')&(ends<'2025-01-01');audit=valid&(start>='2025-01-01')&(ends<'2026-01-01');sweep=[]
        def fit(on,g):
            return xgb.XGBRanker(learning_rate=.05,min_child_weight=100,reg_lambda=100,subsample=.8,colsample_bytree=.8,random_state=20261024,n_jobs=4,tree_method='hist',lambdarank_num_pair_per_sample=6,ndcg_exp_gain=False,**g).fit(X[mask(on)],labels[mask(on)],qid=np.repeat(np.arange(on.sum()),30))
        def metric(model,on):
            p=model.predict(X[mask(on)]).reshape(-1,30);y=Y[on];return dict(rankic=float(np.mean([spearmanr(a,b).statistic for a,b in zip(p,y)])),scores=p)
        for k,g in enumerate(grid):
            model=fit(pre,g);m=metric(model,select);r=dict(setting=k,parameters=g,selection_2024_rankic=m['rankic']);sweep.append(r);(ROOT/f'rank_tree_selection_h{h}_{k}.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(event='rank_tree_selection_complete',horizon=h,setting=k)),flush=True)
        best=max(sweep,key=lambda r:r['selection_2024_rankic']);model=fit(pre,best['parameters']);z=standardized(metric(model,select)['scores']);target=Y[select]/(h/7);target-=target.mean(1,keepdims=True);beta=max(0.,float(np.sum(z*target)/np.sum(z*z)))
        through2024=valid&(ends<'2025-01-01');amodel=fit(through2024,best['parameters']);am=metric(amodel,audit);amodel.save_model(ROOT/f'rank_tree_audit_h{h}.ubj')
        full=valid&(ends<'2026-01-01');model=fit(full,best['parameters']);model.save_model(ROOT/f'rank_tree_h{h}.ubj');spec=dict(horizon_steps=h,selection=best,retrospective_2025_rankic=am['rankic'],oos_calibration_beta=beta,beta_calibration_period='2024 predictions from2021-2023 fitted model',daily_covariance=(LedoitWolf().fit(Y[full]).covariance_/(h/7)).tolist(),training_last_target=max(ends[full]),gradient_targets_2026_used=False,library=xgb.__version__)
        (ROOT/f'rank_tree_h{h}.json').write_text(json.dumps(spec,indent=2)+'\n');results.append({k:v for k,v in spec.items() if k!='daily_covariance'});print(json.dumps(dict(event='rank_tree_refit_complete',horizon=h)),flush=True)
    (ROOT/'rank_tree_training_results.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
