"""Swappable local model adapters. No live-market or external inference calls."""
import json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from replay import EXP,ROOT,NUMERIC,dump,sha

def code_identity():
 return hashlib.sha256(''.join(sha(EXP/x) for x in ['replay.py','adapters.py']).encode()).hexdigest()
def cache_identity(cfg,revision):
 return {'config':sha(EXP/'config.json'),'data':cfg['data_sha256'],'code':code_identity(),'revision':revision,'seed':cfg['seed'],'window':140,'clock':'ET-label-start-plus60m cutoff-minus1m'}
class RidgeAdapter:
 id='M0'
 def __init__(self,replay,end,smoke=False):
  from sklearn.pipeline import Pipeline
  from sklearn.compose import ColumnTransformer
  from sklearn.preprocessing import StandardScaler,OneHotEncoder
  from sklearn.linear_model import Ridge
  import sklearn
  self.revision='sklearn-'+sklearn.__version__+'-train-end-'+end;self.identity=cache_identity(replay.cfg,self.revision)
  path=EXP/'cache'/('ridge_smoke.joblib' if smoke else 'ridge_main.joblib');meta=path.with_suffix('.json')
  if path.exists():
   assert json.loads(meta.read_text())['identity']==self.identity;self.model=joblib.load(path);self.fit_seconds=json.loads(meta.read_text())['fit_seconds'];return
  started=time.perf_counter();x,y,idx,audit=replay.train(end)
  pre=ColumnTransformer([('numeric',StandardScaler(),NUMERIC),('categorical',OneHotEncoder(categories=[replay.symbols,[str(x) for x in range(1,8)],[str(x) for x in range(5)]],handle_unknown='error',sparse_output=False),['ticker','round','weekday'])])
  self.model=Pipeline([('preprocessor',pre),('regressor',Ridge(alpha=10.,fit_intercept=True))]);self.model.fit(x,y)
  self.fit_seconds=time.perf_counter()-started
  tmp=path.with_suffix('.partial');joblib.dump(self.model,tmp);tmp.replace(path)
  audit.to_csv(path.with_suffix('.samples.csv'),index=False)
  np.savez_compressed(path.with_suffix('.training.npz'),numeric=x[NUMERIC].to_numpy(),target=y,indices=idx)
  dump(meta,{'identity':self.identity,'fit_seconds':self.fit_seconds,'samples':len(y),'rounds':len(idx),'train_end':end,'max_label_end':audit.label_end.max(),'no_evaluation_fit':True,'joblib_sha256':sha(path),'training_sha256':sha(path.with_suffix('.training.npz'))})
 def predict(self,r,indices,finals):return [self.model.predict(r.feature(i,final)) for i,final in zip(indices,finals)]

class ChronosAdapter:
 id='M1'
 def __init__(self,cfg,device='cpu'):
  import torch
  from chronos import Chronos2Pipeline
  from huggingface_hub import snapshot_download
  self.device=device
  snap=Path(snapshot_download(cfg['chronos_id'],cache_dir=str(EXP/'cache/huggingface'),allow_patterns=['*.json','*.safetensors','README.md'],token=False))
  self.revision=snap.name;self.identity=cache_identity(cfg,self.revision)
  self.pipeline=Chronos2Pipeline.from_pretrained(str(snap),device_map=device,torch_dtype=torch.float32)
  self.cfg=cfg
  dump(EXP/'cache/M1_checkpoint.json',{'model_id':cfg['chronos_id'],'revision':self.revision,'files':{p.name:sha(p) for p in snap.iterdir() if p.is_file()},'device':device,'channels':['open','close'],'cross_learning':False,'batch_grouping':'each ticker/window separate multivariate group with two target channels; no sharing across tickers or forecast origins','pretraining_evaluation_overlap':'unknown'})
 def predict(self,r,indices,finals):
  import torch
  inputs=[];maps=[]
  for i,final in zip(indices,finals):
   m=r.mapping(i,final);_,_,h,_=r.window(i);maps.append(m)
   for j in range(30):inputs.append(torch.tensor(r.values[h,j][:,[0,3]].T.copy(),dtype=torch.float32))
  length=max(m['prediction_length'] for m in maps)
  pred=self.pipeline.predict(inputs,prediction_length=length,context_length=140,batch_size=120,cross_learning=False)
  # Official predict returns one [target_channels, quantiles, horizon] tensor per group.
  quantiles=list(self.pipeline.quantiles);qi=quantiles.index(.5);mus=[];self.last_endpoints=[]
  for b,m in enumerate(maps):
   rows=[];ep=[]
   for j in range(30):
    forecast=pred[b*30+j].detach().cpu().numpy();assert forecast.shape[0]==2
    start=forecast[0,qi,m['current_open_forecast_offset']];end=forecast[1 if finalS(finals,b) else 0,qi,m['endpoint_forecast_offset']]
    if not np.isfinite(start) or start<=0 or not np.isfinite(end) or end<=0:raise ValueError('Invalid Chronos forecast endpoint')
    rows.append(float(end/start-1));ep.append([float(start),float(end)])
   mus.append(np.array(rows));self.last_endpoints.append(ep)
  return mus

def finalS(finals,b):return finals[b]

class KronosAdapter:
 id='M2'
 def __init__(self,cfg,device='cpu'):
  import sys,torch
  from huggingface_hub import snapshot_download
  sys.path.insert(0,str(EXP/'official_kronos'));from model import Kronos,KronosTokenizer,KronosPredictor
  self.cfg=cfg;self.device=device
  paths=[Path(snapshot_download(mid,cache_dir=str(EXP/'cache/huggingface'),allow_patterns=['*.json','*.safetensors','README.md'],token=False)) for mid in [cfg['kronos_id'],cfg['tokenizer_id']]]
  self.revision='+'.join(p.name for p in paths);self.identity=cache_identity(cfg,self.revision)
  model=Kronos.from_pretrained(str(paths[0]));tok=KronosTokenizer.from_pretrained(str(paths[1]));self.pipeline=KronosPredictor(model,tok,device=device,max_context=512)
  dump(EXP/'cache/M2_checkpoint.json',{'model_id':cfg['kronos_id'],'tokenizer_id':cfg['tokenizer_id'],'revisions':[p.name for p in paths],'files':[{p.name:sha(p) for p in path.iterdir() if p.is_file()} for path in paths],'device':device,'amount':'not supplied; official source computes volume times mean(open,high,low,close); derived proxy, not observed transaction amount','channels':['open','high','low','close','volume'],'pretraining_evaluation_overlap':'unknown'})
 def predict(self,r,indices,finals):
  import torch,random
  # Stable per-origin seed permits exact resumption independently of previous origins/batches.
  mus=[];self.last_endpoints=[]
  for i,final in zip(indices,finals):
   seed=self.cfg['seed'];torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
   if self.device=='mps':torch.mps.manual_seed(seed)
   m=r.mapping(i,final);_,_,h,_=r.window(i);k=m['first_forecast_index'];length=m['prediction_length']
   df=[pd.DataFrame(r.values[h,j],columns=['open','high','low','close','volume']) for j in range(30)]
   xs=[pd.Series(r.labels[h].tz_localize(None)) for j in range(30)]
   ys=[pd.Series(r.labels[k:k+length].tz_localize(None)) for j in range(30)]
   preds=self.pipeline.predict_batch(df_list=df,x_timestamp_list=xs,y_timestamp_list=ys,pred_len=length,T=1.,top_p=.9,sample_count=4,verbose=False)
   rows=[];ep=[]
   for pred in preds:
    start=float(pred.iloc[m['current_open_forecast_offset']]['open']);end=float(pred.iloc[m['endpoint_forecast_offset']][m['endpoint_field']])
    if not np.isfinite(start) or start<=0 or not np.isfinite(end) or end<=0:raise ValueError('Invalid Kronos forecast endpoint')
    rows.append(end/start-1);ep.append([start,end])
   mus.append(np.array(rows));self.last_endpoints.append(ep)
  return mus
