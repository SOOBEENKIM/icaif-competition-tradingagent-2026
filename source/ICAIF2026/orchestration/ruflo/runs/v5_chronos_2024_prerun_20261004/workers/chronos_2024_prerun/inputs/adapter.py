"""Preregistered one-origin Chronos comparison, no training or account backtests."""
import copy, hashlib, json, os, signal, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
LEGACY=PROJECT/'experiments/continuous_research_v4_20261003'
sys.path.insert(0,str(LEGACY))
# Verify pinned project and installed dependencies before importing scientific code.
REG_PATH=ROOT/'immutable_preregistrations/001_chronos_cross_origin_diagnostic_v4.json'
if REG_PATH.exists():
 _reg=json.loads(REG_PATH.read_text())
 import importlib.metadata
 for _package,_version in _reg['package_versions'].items():
  assert importlib.metadata.version(_package)==_version,_package
 for _name,_hash in _reg['dependencies'].items():
  assert hashlib.sha256((PROJECT/_name).read_bytes()).hexdigest()==_hash,_name
from corrected_comparison import DailyReplay
from clock_contract import allocation
sys.path.insert(0,str(ROOT))
from v5_guard_v4 import Budget,save,sha
CYCLE='001_chronos_cross_origin_diagnostic_v4'

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()
def tasks_for(r,start,end):
 days=[d for d in r.days_available if start<=d<=end]
 result=[];excluded=[]
 for p,day in enumerate(days):
  i=int(np.flatnonzero(r.days==day)[0]);j=int(np.flatnonzero(r.days==days[p+1])[0]) if p+1<len(days) else (int(np.flatnonzero(r.days==day)[-1]),'close')
  _,_,_,reason=r.window(i,140)
  if reason!='VALID':excluded.append({'date':day,'reason':reason});continue
  truth=r.target(i,j)
  if not np.isfinite(truth).all():excluded.append({'date':day,'reason':'label missing, diagnostic unavailable; date retained in audit'});continue
  result.append((i,j))
 return result,excluded

class Adapter:
 def __init__(self,path,reg,budget,out):
  import torch
  from chronos import Chronos2Pipeline
  torch.set_num_threads(4)
  self.torch=torch;self.reg=reg;self.budget=budget;self.out=out
  self.pipeline=Chronos2Pipeline.from_pretrained(str(path),device_map='cpu',torch_dtype=torch.float32)
  self.qi=list(self.pipeline.quantiles).index(.5)
  self.latencies=[]
 def predict(self,r,i,j,cross,key,allow_cache=True):
  cut,_,h,reason=r.window(i,140);assert reason=='VALID'
  mapping=r.mapping(i,j,140)
  inputs=np.stack([r.values[h,t][:,[0,3]].T.copy() for t in range(30)])
  assert inputs.shape==(30,2,140) and np.isfinite(inputs).all() and (inputs>0).all()
  assert len(set(r.symbols))==30 and (r.completions[h]<=cut).all()
  identity={'revision':self.reg['revision'],'checkpoint_manifest_sha256':self.reg['checkpoint_manifest_sha256'],
    'installed_pipeline_sha256':self.reg['installed_pipeline_sha256'],'driver_sha256':self.reg['driver_sha256'],
    'input_sha256':hashlib.sha256(inputs.tobytes()+r.labels[h].asi8.tobytes()).hexdigest(),
    'ticker_order':r.symbols,'cutoff':cut.isoformat(),'mapping':mapping,
    'context':140,'channels':['open','close'],'cross_learning':cross,'batch_size':100,
    'dtype':'float32','device':'cpu','seed':20261004,'transform':'raw_price_no_adjustment_inference',
    'output_meaning':'ratio_of_marginal_price_medians_minus1_center_proxy_not_expected_return',
    'availability':'research_modeled_completion_not_provider_confirmed'}
  ck=digest(identity);p=self.out/'cache'/f'{ck}.json'
  if allow_cache and p.exists():
   old=json.loads(p.read_text());assert old['identity']==identity
   assert old['payload_sha256']==digest(old['payload']);return old['payload']
  reservation=self.budget.reserve('forecast_origin',key)
  started=time.monotonic()
  try:
   self.torch.manual_seed(20261004)
   arrays=[self.torch.tensor(a,dtype=self.torch.float32) for a in inputs]
   with self.torch.inference_mode():
    result=self.pipeline.predict(arrays,prediction_length=mapping['prediction_length'],context_length=140,batch_size=100,cross_learning=cross)
   assert len(result)==30
   endpoints=[];shape=[];raw=[]
   for a in result:
    a=a.detach().cpu().numpy();shape.append(list(a.shape));raw.append(a)
    assert a.shape[0]==2 and a.shape[2]==mapping['prediction_length'] and np.isfinite(a).all()
    s=float(a[0,self.qi,mapping['current_open_forecast_offset']])
    e=float(a[1 if mapping['endpoint_field']=='close' else 0,self.qi,mapping['endpoint_forecast_offset']])
    assert min(s,e)>0;endpoints.append([s,e])
   raw=np.stack(raw);raw_hash=hashlib.sha256(raw.tobytes()).hexdigest()
   ep=np.array(endpoints);payload={'prediction_return':(ep[:,1]/ep[:,0]-1).tolist(),
    'predicted_entry_endpoint':endpoints,'mapping':mapping,'input_sha256':identity['input_sha256'],
    'ticker_order':r.symbols,'shape':shape,'cache_key':ck,'identity':identity,'raw_output_sha256':raw_hash,
    'center_return':(ep[:,1]/ep[:,0]-1).tolist(),'calibrated_expected_return':None,
    'quality':['finite_positive_price_endpoints','availability_assumed','not_calibrated','no_joint_returns'],
    'model_hash':self.reg['checkpoint_manifest_sha256'],
    'config_hash':digest({'cross':cross,'batch':100,'context':140,'seed':20261004,'device':'cpu','dtype':'float32'}),
    'train_cutoff':'pretraining_unknown_no_localfit'}
   sec=time.monotonic()-started;self.latencies.append(sec)
   evidence={'identity':identity,'payload':payload,'payload_sha256':digest(payload),
    'latency_seconds':sec,'internal_forward_batches':1,'budget_reservation':reservation}
   if not p.exists():
    np.savez_compressed(self.out/'raw'/f'{ck}.npz',quantile_prices=raw)
    save(p,evidence)
   else:save(self.out/'probes'/f'{key}.json',evidence)
   self.budget.finish(reservation);return payload
  except Exception:
   self.budget.finish(reservation,'FAILED');raise

def main():
 out=ROOT/'cycles'/CYCLE
 reg=json.loads((ROOT/'immutable_preregistrations'/f'{CYCLE}.json').read_text())
 assert sha(Path(__file__))==reg['driver_sha256'] and sha(ROOT/'v5_guard_v4.py')==reg['guard_sha256']
 assert sha(PROJECT/reg['checkpoint_manifest'])==reg['checkpoint_manifest_sha256']
 assert sha(PROJECT/'.venv-model-comparison/lib/python3.11/site-packages/chronos/chronos2/pipeline.py')==reg['installed_pipeline_sha256']
 review=json.loads((ROOT/'reviews'/f'{CYCLE}.json').read_text())
 assert review['approved'] is True and review['driver_sha256']==reg['driver_sha256'] and review['registration_sha256']==sha(ROOT/'immutable_preregistrations'/f'{CYCLE}.json')
 if out.exists():raise RuntimeError('cycle already exists; inspect spent ledger and exact cache, no blind replay')
 out.mkdir(parents=True);(out/'cache').mkdir();(out/'probes').mkdir();(out/'raw').mkdir()
 g=Budget(CYCLE,reg['limits']);signal.signal(signal.SIGALRM,lambda a,b:(_ for _ in ()).throw(TimeoutError('cycle cap')));signal.alarm(reg['limits']['science_seconds'])
 with g.compute():
  cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21
  assert sha(PROJECT/cfg['data_relative'])==cfg['data_sha256']==reg['data_sha256']
  r=DailyReplay(cfg);tasks,excluded=tasks_for(r,'2023-07-01','2023-12-31')
  save(out/'origin_audit.json',{'valid_origins':len(tasks),'exclusions':excluded,
   'tasks':[{'origin':r.labels[i].isoformat(),'mapping':r.mapping(i,j,140)} for i,j in tasks]})
  manifest=json.loads((PROJECT/reg['checkpoint_manifest']).read_text())
  path=PROJECT/reg['checkpoint_path'];assert all(sha(path/n)==h for n,h in manifest['files'].items())
  model=Adapter(path,reg,g,out)
  # Build append fixture from the full raw dataframe then use the real Replay constructor.
  # This is synthetic future test data, never claimed to be a live2026 feed.
  import pyarrow.parquet as pq
  frame=pq.ParquetFile(PROJECT/cfg['data_relative']).read(use_threads=False).to_pandas(use_threads=False)
  extra=frame.groupby('ticker',sort=False).tail(1).copy()
  extra['trading_date']=pd.Timestamp('2026-01-05')
  extra['timestamp_et']=pd.Timestamp('2026-01-05 09:30')
  frame=pd.concat([frame,extra],ignore_index=True)
  fixture=out/'synthetic_future_append.parquet';frame.to_parquet(fixture,index=False)
  append_cfg={**cfg,'data_relative':str(fixture.relative_to(PROJECT))}
  rebuilt=DailyReplay(append_cfg)
  assert len(rebuilt.days_available)>len(r.days_available) and rebuilt.days_available[-1]=='2026-01-05'
  picked=[tasks[0],tasks[len(tasks)//2],tasks[-1]];probes=[]
  for cross in [False,True]:
   for pos,(i,j) in enumerate(picked):
    base=model.predict(r,i,j,cross,f'preflight_{cross}_{pos}')
    cut,k,_,_=r.window(i,140)
    for mode in ['extreme','nan','append']:
     changed=copy.copy(r);changed.values=r.values.copy()
     if mode=='append':
      changed=rebuilt
     else:changed.values[k:]=1e9 if mode=='extreme' else np.nan
     other=model.predict(changed,i,j,cross,f'probe_{cross}_{pos}_{mode}',allow_cache=False)
     assert base==other
     assert allocation(base['prediction_return'],np.zeros(30))==allocation(other['prediction_return'],np.zeros(30))
     probes.append({'cross':cross,'origin':r.labels[i].isoformat(),'mutation':mode,'status':'PASS'})
   # Permutation tolerance checks alignment; cache input ticker order changes explicitly.
   i,j=picked[0];base=model.predict(r,i,j,cross,f'cached_for_permutation_{cross}')
   perm=np.arange(29,-1,-1);changed=copy.copy(r);changed.symbols=[r.symbols[p] for p in perm];changed.values=r.values[:,perm,:].copy()
   other=model.predict(changed,i,j,cross,f'permutation_{cross}',allow_cache=False)
   assert np.allclose(np.array(other['prediction_return'])[perm],base['prediction_return'],atol=1e-5,rtol=1e-4)
  latency_pass=bool(np.quantile(model.latencies,.95)<=120)
  save(out/'preflight.json',{'status':'PASS' if latency_pass else 'FAIL','probes':probes,'ticker_permutation_tolerance':{'atol':1e-5,'rtol':1e-4},
   'scope':'fresh real model, pure allocator; no account engine','device':'cpu','joint_return_samples':False,
   'preflight_latency_p95':float(np.quantile(model.latencies,.95))})
  if not latency_pass:raise RuntimeError('operational latency preflight failed; one reviewed device correction permitted')
  rows=[]
  for cross in [False,True]:
   for pos,(i,j) in enumerate(tasks):
    g.time();p=model.predict(r,i,j,cross,f'diagnostic_{cross}_{pos}');mu=np.array(p['prediction_return']);truth=r.target(i,j)
    order=sorted(range(30),key=lambda t:(-mu[t],r.symbols[t]))[:10]
    ic=float(spearmanr(mu,truth).statistic) if np.ptp(mu)>0 and np.ptp(truth)>0 else None
    rows.append({'cross_learning':cross,'origin':r.labels[i].isoformat(),'date':r.days[i],
      'endpoint':p['mapping']['endpoint_time'],'endpoint_kind':'final_close' if isinstance(j,tuple) else 'next_open',
      'rank_ic':ic,'selected_minus_ew':float(truth[order].mean()-truth.mean()),
      'bias':float((mu-truth).mean()),'mae':float(abs(mu-truth).mean()),'cache_key':p['cache_key']})
  df=pd.DataFrame(rows);df.to_csv(out/'raw_diagnostics.csv',index=False);agg=[]
  for cross,part in df.groupby('cross_learning'):
   final=part[part.endpoint_kind=='final_close'];part=part[part.endpoint_kind=='next_open']
   ic=float(part.rank_ic.mean());selection=float(part.selected_minus_ew.mean())
   bootstrap=[];rng=np.random.default_rng(20261004);vals=part[['rank_ic','selected_minus_ew']].to_numpy()
   for _ in range(2000):bootstrap.append(np.nanmean(vals[rng.integers(0,len(vals),len(vals))],axis=0))
   intervals=np.quantile(bootstrap,[.025,.975],axis=0).tolist()
   agg.append({'cross_learning':bool(cross),'mean_rank_ic':ic,'mean_selected_minus_ew':selection,
    'mean_bias':float(part.bias.mean()),'mean_mae':float(part.mae.mean()),'bootstrap_day_ci95':intervals,
    'positive_alpha_screen':ic>0 and selection>0,'next_open_origins':len(part),
    'final_close_separate':final[['origin','rank_ic','selected_minus_ew','bias','mae']].to_dict('records')})
  base,joint=agg;passes=joint['positive_alpha_screen'] and (joint['mean_rank_ic']>base['mean_rank_ic'] or joint['mean_selected_minus_ew']>base['mean_selected_minus_ew'])
  save(out/'screen.json',{'summaries':agg,'cross_learning_candidate_pass':passes,
    'risk_only_screen':'not registered in this alpha comparison',
    'next':'full2024 diagnostic and costinclusive model comparison ifpass; else switch family',
    'pretraining_overlap':'unknown, development evidence only','latency_p95_seconds':float(np.quantile(model.latencies,.95))})
  save(out/'completion.json',{'status':'COMPLETED_VALIDATED_DIAGNOSTIC_ONLY','new_fits':0,'new_accounts':0,
   'scientific_gate_pending_post_review':True,'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
 signal.alarm(0)
 print(json.dumps({'cycle':CYCLE,'stage':'diagnostic_only','candidate_pass':passes,'new_accounts':0,'new_fits':0}))
if __name__=='__main__':
 try:main()
 except BaseException as error:
  out=ROOT/'cycles'/CYCLE
  if out.exists():save(out/'failure.json',{'status':'FAILED_NOT_VALIDATED','exception_type':type(error).__name__,
   'reason':str(error),'completed_cache_preserved':True,'no_automatic_replay':True})
  raise
