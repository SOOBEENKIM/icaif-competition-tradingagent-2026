"""Market component selected chronologically, with no2026 targets."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import json,time
import numpy as np,joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from market_head import pooled
ROOT=Path(__file__).resolve().parent
def main():
    d={k:v for k,v in np.load(ROOT/'aligned_data.npz').items()};calendar=np.load(ROOT.parents[1]/'work/deeparies_joint_v2/data.npz')['days'].tolist();daymap={v:i for i,v in enumerate(calendar)};lookup={v:i for i,v in enumerate(d['times'].tolist())};start=d['days'];x=np.zeros((len(start),130),np.float32)
    for i in np.flatnonzero(d['valid']):x[i]=pooled(d['ex'][i],d['meta'][i],d['X'][i])
    choices=[dict(kind='ridge',alpha=a) for a in [100.,1000.,10000.]]+[dict(kind='tree',leaves=l,l2=r) for l,r in [(7,10.),(7,100.),(7,1000.)]]
    def train(ids,y,g):
        if g['kind']=='ridge':model=make_pipeline(StandardScaler(),Ridge(alpha=g['alpha']))
        else:model=HistGradientBoostingRegressor(max_leaf_nodes=g['leaves'],l2_regularization=g['l2'],learning_rate=.05,max_iter=100,min_samples_leaf=100,early_stopping=False,random_state=20261010)
        return model.fit(x[ids],y[ids])
    reports=[]
    for h in [1,7,35]:
        if h==1:ix=np.minimum(np.arange(len(start))+1,len(start)-1);exists=np.arange(len(start))+1<len(start)
        else:
            dest=[lookup.get(calendar[daymap[a]+h//7]+t[10:],-1) if daymap[a]+h//7<len(calendar) else -1 for a,t in zip(start,d['times'])];ix=np.maximum(dest,0);exists=np.array(dest)>=0
        end=start[ix];valid=d['valid']&d['valid'][ix]&exists;fit=valid&(end<'2024-01-01');sel=valid&(start>='2024-01-01')&(end<'2025-01-01');audit=valid&(start>='2025-01-01')&(end<'2026-01-01');through=valid&(end<'2025-01-01');full=valid&(end<'2026-01-01');y=np.log(d['execution'][ix]/d['execution']).mean(1);mean=float(y[fit].mean());scores=[]
        for g in choices:
            model=train(fit,y,g);p=model.predict(x[sel]);scores.append(dict(parameters=g,mse2024=float(np.mean((p-y[sel])**2)),correlation2024=float(np.corrcoef(p,y[sel])[0,1])))
            print(json.dumps(dict(event='market2024_selection_complete',horizon=h,parameters=g)),flush=True)
        best=min(scores,key=lambda s:s['mse2024']);cm=train(fit,y,best['parameters']);p=cm.predict(x[sel])-mean;truth=y[sel]-mean;beta=float(np.clip(np.dot(p,truth)/max(np.dot(p,p),1e-15),0,1));am=train(through,y,best['parameters']);ap=am.predict(x[audit]);final=train(full,y,best['parameters']);spec=dict(model=final,horizon_days=h/7,refit_mean=float(y[full].mean()),calibration_beta=beta,innovation_cap=float(np.quantile(abs(y[fit]-mean),.995)/(h/7)),selection=best,all2024_scores=scores,retrospective_2025=dict(mse=float(np.mean((ap-y[audit])**2)),correlation=float(np.corrcoef(ap,y[audit])[0,1]),constant_mse=float(np.mean((y[through].mean()-y[audit])**2))),training_last_target=max(end[full]),last_selection_target=max(end[sel]),feature_count=130,common_return_innovation=True,no_2026_training_labels=True)
        joblib.dump(spec,ROOT/f'market_h{h}.joblib');reports.append({k:v for k,v in spec.items() if k!='model'});(ROOT/'market_training_results.json').write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(dict(event='market_component_refit_complete',horizon=h)),flush=True)
if __name__=='__main__':main()
