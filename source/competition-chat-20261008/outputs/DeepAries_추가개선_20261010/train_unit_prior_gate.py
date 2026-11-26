"""Train an anonymous market-regime gate for prior adaptation on historical data."""
from pathlib import Path
import sys,json,joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1];PREP=ROOT.parent/'DeepAries_본대회준비_20261010';sys.path.insert(0,str(PREP/'agent'))
from base_optimizer import optimize
def gate_features(metadata,baseline_weights,recent_weights):
 m=np.array(metadata);sign=np.where(abs(m[:,:3])<=1e-6,0,np.sign(m[:,:3]));stable=np.all(sign==sign[:,:1],axis=1)&(sign[:,0]!=0);rev=(sign[:,0]*sign[:,1]==-1)&(sign[:,1]==sign[:,2]);diff=recent_weights-baseline_weights
 return np.r_[m.mean(0),m.std(0),(m[:,:4]>0).mean(0),stable.mean(),rev.mean(),1-stable.mean()-rev.mean(),baseline_weights@m[:,:4],recent_weights@m[:,:4],diff@m[:,:4],np.abs(diff).sum(),recent_weights.sum()].astype('float32')
def main():
 d=np.load(WS/'work/deeparies_joint_v2/data.npz');P=json.loads((PREP/'agent/prior.json').read_text());old=np.array(P['mean']);cov=np.array(P['covariance'])/20;w,_=optimize(old/20,cov,np.zeros(30),.5,1.);features=[];alternative=[];days=d['days'];ids=d['train'];c=d['close'];prior=[]
 for t in ids:
  recent=np.log(c[t-60:t]/c[t-80:t-20]).mean(0);m=d['meta'][t];sign=np.where(abs(m[:,:3])<=1e-6,0,np.sign(m[:,:3]));stable=np.all(sign==sign[:,:1],axis=1)&(sign[:,0]!=0);b=.25*stable;updated=np.expm1((1-b)*np.log1p(old)+b*recent);rw,_=optimize(updated/20,cov,np.zeros(30),.5,1.);rw=w.copy() if rw is None else rw;features.append(gate_features(d['meta'][t],w,rw));alternative.append(rw);prior.append(recent)
 X=np.array(features);alternative=np.array(alternative);result=[]
 for h,k in [(5,1),(20,2)]:
  future=np.expm1(d['Y'][ids,:,k]*np.sqrt(h));fee=.001*abs(alternative-w).sum(1);target=((alternative-w)*future).sum(1)/h-fee/h
  pre=np.array([days[t+h]<'2024-01-01' for t in ids]);select=np.array([days[t]>='2024-01-01' and days[t+h]<'2025-01-01' for t in ids]);audit=np.array([days[t]>='2025-01-01' and days[t+h]<'2026-01-01' for t in ids]);sweep=[]
  grid=[dict(max_leaf_nodes=3,l2_regularization=10.,max_iter=100),dict(max_leaf_nodes=7,l2_regularization=100.,max_iter=100),dict(max_leaf_nodes=7,l2_regularization=100.,max_iter=200)]
  def fit(mask,g):return HistGradientBoostingRegressor(learning_rate=.05,min_samples_leaf=60,early_stopping=False,random_state=20261026,**g).fit(X[mask],target[mask])
  for g in grid:
   model=fit(pre,g);p=model.predict(X[select]);sweep.append(dict(parameters=g,selection_2024_average_net_advantage=float(np.mean(np.where(p>0,target[select],0))),selection_rmse=float(np.sqrt(np.mean((p-target[select])**2)))))
  best=max(sweep,key=lambda r:r['selection_2024_average_net_advantage']);through2024=np.array([days[t+h]<'2025-01-01' for t in ids]);amodel=fit(through2024,best['parameters']);p=amodel.predict(X[audit]);auditgain=float(np.mean(np.where(p>0,target[audit],0)));model=fit(np.ones(len(ids),bool),best['parameters']);spec=dict(model=model,baseline_weights=w,prior=old,covariance=cov,horizon=h,selection=best,selection_sweep=sweep,retrospective_2025_average_net_advantage=auditgain,posterior_units='20-session log-space blend, then expm1',adaptation_blend=.25,baseline_proxy='2021-2023 statistical component; not future-trained neural predictions',meta_target='forward expert return difference minus entry-switch fee; surrogate training objective',training_last_target=str(days[ids[-1]+h]),features='anonymous aggregate momentum/dispersion/breadth, rule-validated trend regimes, prior portfolio features',gradient_labels_2026=False)
  joblib.dump(spec,ROOT/f'unit_prior_gate_h{h}.joblib');result.append({k:v for k,v in spec.items() if k not in ['model','baseline_weights','prior','covariance']});print(json.dumps(dict(event='prior_regime_gate_fitted',horizon=h)),flush=True)
 (ROOT/'unit_prior_gate_training_results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
