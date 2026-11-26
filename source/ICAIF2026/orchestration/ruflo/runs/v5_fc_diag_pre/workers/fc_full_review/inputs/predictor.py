"""Official pinned FinCast research-only zero-shot adapter; one cutoff per invocation."""
import hashlib,json,sys,time,resource
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
class Predictor:
 def __init__(self,reg,budget,out):
  sys.path.insert(0,str(PROJECT/reg['dependencies_target']));sys.path.insert(0,str(PROJECT/reg['official_source']/'src'))
  import torch
  from ffm import FFM,FFmHparams
  self.torch=torch;self.reg=reg;self.budget=budget;self.out=out;self.latencies=[];torch.set_num_threads(4);torch.manual_seed(20261004)
  self.model=FFM(hparams=FFmHparams(backend='cpu',context_len=160,horizon_len=16,per_core_batch_size=60,load_from_compile=True,point_forecast_mode='median',num_experts=4,gating_top_n=2),checkpoint=None,loading_mode=1)
  self.model.load_from_checkpoint_ffm(str(PROJECT/reg['weight_relative']));self.model.model_eval_mode()
  assert self.model._device.type=='cpu' and all(p.dtype==torch.float32 for p in self.model._model.parameters())
  save(out/'model_resource.json',{'device':'cpu','dtype':'float32','parameters':sum(p.numel() for p in self.model._model.parameters()),'parameter_bytes':sum(p.numel()*p.element_size() for p in self.model._model.parameters()),'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'Mac_total_memory_bytes':25769803776,'actual_compile':False,'weight_strict_load':True,'load_from_compile_flag_only_keyprefix_strip':True,'installed_FinCast_source':reg['official_source']})
 def predict(self,r,i,j,key,cache=True):
  cut,_,h,reason=r.window(i,140);assert reason=='VALID' and (r.completions[h]<=cut).all();mapping=r.mapping(i,j,140);assert mapping['prediction_length']<=16
  canonical=self.reg['symbols'];order=np.array([r.symbols.index(s) for s in canonical]);arrays=np.stack([r.values[h,t][:,[0,3]].T.copy() for t in order]);assert arrays.shape==(30,2,140) and np.isfinite(arrays).all() and (arrays>0).all()
  identity={'predictor_source_sha256':self.reg['predictor_sha256'],'weight_sha256':self.reg['weight_sha256'],'code_commit':self.reg['code_commit'],'input_sha256':hashlib.sha256(arrays.tobytes()+r.labels[h].asi8.tobytes()).hexdigest(),'ticker_order':r.symbols,'canonical_ticker_order':canonical,'mapping':mapping,'cutoff':cut.isoformat(),'information_context':140,'backend_context':160,'masked_padding':20,'horizon_len':16,'batch':60,'seed':20261004,'normalize':True,'price_quantile_axis':5,'frequency':0,'device':'cpu','dtype':'float32','quality':'ratio_of_marginal_price_medians_notEreturn_or_jointreturnquantile'}
  ck=hashlib.sha256(json.dumps(identity,sort_keys=True,allow_nan=False).encode()).hexdigest();cp=self.out/'cache'/f'{ck}.json';rp=self.out/'raw'/f'{ck}.npz'
  if cache and cp.exists():
   meta=json.loads(cp.read_text());assert meta['identity']==identity and sha(rp)==meta['file_sha256'];return np.array(meta['return_center']),identity
  reserved=self.budget.reserve('forecast_origin',key);start=time.monotonic()
  try:
   self.torch.manual_seed(20261004);np.random.seed(20261004)
   with self.torch.inference_mode():point,full=self.model.forecast([x[c] for x in arrays for c in range(2)],freq=[0]*60,normalize=True)
   assert full.shape==(60,16,10) and point.shape==(60,16) and np.isfinite(full).all() and np.isfinite(point).all();raw=full.reshape(30,2,16,10).transpose(0,1,3,2);startprice=raw[:,0,5,mapping['current_open_forecast_offset']];endprice=raw[:,1 if mapping['endpoint_field']=='close' else 0,5,mapping['endpoint_forecast_offset']];assert (startprice>0).all() and (endprice>0).all(),'nonpositive forecast price endpoints'
   prediction=(endprice/startprice-1)[np.argsort(order)];elapsed=time.monotonic()-start;self.latencies.append(elapsed);body={'identity':identity,'return_center':prediction.tolist(),'latency_seconds':elapsed,'internal_batches':1,'price_shape':list(raw.shape),'origin_reservation':reserved,'NOTcalibrated_expected_returns':True}
   if not cp.exists():np.savez_compressed(rp,price_forecasts=raw);body['file_sha256']=sha(rp);save(cp,body)
   else:body['generated_array_sha256']=hashlib.sha256(raw.tobytes()).hexdigest();save(self.out/'probes'/f'{key}.json',body)
   self.budget.finish(reserved);return prediction,identity
  except BaseException:self.budget.finish(reserved,'FAILED');raise

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,default=str,allow_nan=False)+'\n')
