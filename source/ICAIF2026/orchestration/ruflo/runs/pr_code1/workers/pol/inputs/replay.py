"""Research-only point-in-time replay under explicitly unverified clock assumptions."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
FIELDS=['open','high','low','close','volume']
NUMERIC=['return_1','return_3','return_7','return_35','return_139','volatility_7','volatility_35','range_over_close','close_over_open_minus_1','volume_over_mean35','overnight']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):
 p=Path(p); tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n');tmp.replace(p)
def vector(x):return json.dumps(np.asarray(x).tolist(),allow_nan=False)
class Replay:
 def __init__(self,cfg):
  self.cfg=cfg; self.symbols=sorted(s for v in json.loads((ROOT/'vendor/starter-kit/universe.json').read_text())['sectors'].values() for s in v)
  raw=pq.ParquetFile(ROOT/cfg['data_relative']).read(use_threads=False).to_pandas(use_threads=False)
  dates=raw.trading_date.dt.strftime('%Y-%m-%d');times=raw.timestamp_et.dt.strftime('%H:%M')
  allowed=times.isin(cfg['core_labels']) & (~dates.isin(cfg['early_close_dates']) | (times<'13:00'))
  self.labels=pd.DatetimeIndex([pd.Timestamp(d+' '+t).tz_localize(cfg['research_timezone']) for d in sorted(dates.unique()) for t in cfg['core_labels'] if d not in cfg['early_close_dates'] or t<'13:00'])
  self.completions=self.labels+pd.Timedelta(minutes=60)
  frame=raw.loc[allowed].copy();frame['label']=frame.timestamp_et.dt.tz_localize(cfg['research_timezone'])
  self.values=np.stack([frame.pivot(index='label',columns='ticker',values=f).reindex(index=self.labels,columns=self.symbols).to_numpy(float) for f in FIELDS],axis=2).copy()
  self.rounds=np.array([cfg['core_labels'].index(t)+1 for t in self.labels.strftime('%H:%M')])
  self.days=self.labels.strftime('%Y-%m-%d')
  self.valid_rows=np.isfinite(self.values).all(axis=(1,2)) & (self.values[:,:,:4]>0).all(axis=(1,2)) & (self.values[:,:,4]>=0).all(axis=1)
 def window(self,i):
  cutoff=self.labels[i]-pd.Timedelta(minutes=1); k=int(self.completions.searchsorted(cutoff,side='right')); h=np.arange(max(0,k-140),k)
  reason='VALID'
  if len(h)!=140:reason='INSUFFICIENT_HISTORY'
  elif not self.valid_rows[h].all():reason='MISSING_OR_INVALID_OHLCV'
  elif (self.values[h[-35:],:,4].mean(axis=0)<=0).any():reason='INVALID_VOLUME_DENOMINATOR'
  assert len(h)==0 or (self.completions[h]<=cutoff).all()
  return cutoff,k,h,reason
 def mapping(self,i,final=False):
  cutoff,k,h,reason=self.window(i); endpoint=i if final else i+1
  assert endpoint<len(self.labels) and k<=i<=endpoint
  return {'round_index':int(i),'time':self.labels[i].isoformat(),'cutoff':cutoff.isoformat(),'first_history_index':int(h[0]) if len(h) else None,'last_history_index':int(h[-1]) if len(h) else None,'last_history_completion':self.completions[h[-1]].isoformat() if len(h) else None,'first_forecast_index':k,'current_open_forecast_offset':int(i-k),'endpoint_forecast_offset':int(endpoint-k),'prediction_length':int(endpoint-k+1),'endpoint_field':'close' if final else 'open','endpoint_time':(self.completions[i] if final else self.labels[endpoint]).isoformat(),'overnight':bool(not final and self.days[i]!=self.days[endpoint]),'input_valid':reason=='VALID','input_reason':reason}
 def feature(self,i,final=False):
  _,_,h,reason=self.window(i);assert reason=='VALID'
  v=self.values[h];c=v[:,:,3];ret=c[1:]/c[:-1]-1
  numbers=[c[-1]/c[-1-lag]-1 for lag in [1,3,7,35,139]]
  numbers += [ret[-n:].std(axis=0,ddof=1) for n in [7,35]]
  numbers += [(v[-1,:,1]-v[-1,:,2])/c[-1],c[-1]/v[-1,:,0]-1,v[-1,:,4]/v[-35:,:,4].mean(axis=0),np.full(30,self.mapping(i,final)['overnight'],dtype=float)]
  frame=pd.DataFrame(np.stack(numbers,axis=1),columns=NUMERIC)
  frame['ticker']=self.symbols;frame['round']=str(self.rounds[i]);frame['weekday']=str(self.labels[i].weekday())
  assert np.isfinite(frame[NUMERIC].to_numpy()).all()
  return frame
 def target(self,i,final=False):
  start=self.values[i,:,0];end=self.values[i,:,3] if final else self.values[i+1,:,0]
  return end/start-1
 def train(self,end_date):
  frames=[];ys=[];indices=[];audit=[]
  bound=pd.Timestamp(end_date+' 23:59:59').tz_localize(self.cfg['research_timezone'])
  for i in range(len(self.labels)-1):
   if self.labels[i].year<2021 or self.labels[i]>bound:continue
   m=self.mapping(i)
   if pd.Timestamp(m['endpoint_time'])>bound:continue
   if not m['input_valid'] or not np.isfinite(self.target(i)).all() or (self.values[i:i+2,:,0]<=0).any():continue
   frames.append(self.feature(i));ys.append(self.target(i));indices.append(i)
   audit.append({'round_index':i,'cutoff':m['cutoff'],'label_start':m['time'],'label_end':m['endpoint_time'],'last_input_completion':m['last_history_completion']})
  return pd.concat(frames,ignore_index=True),np.concatenate(ys),indices,pd.DataFrame(audit)

def prepare():
 assert not (EXP/'config.json').exists()
 cfg=json.loads((ROOT/'experiments/hourly_proxy_v1_20261002/config.json').read_text())
 cfg={k:cfg[k] for k in ['data_relative','data_sha256','kit_commit','core_labels','early_close_dates','research_timezone','assumed_bar_minutes','cutoff_before_open_minutes','initial_cash','fee_rate','sharpe_annualizer']}
 cfg.update({'window':140,'train_start':'2021-01-01','train_end':'2023-12-31','smoke_train_end':'2022-12-31','smoke_days':['2023-01-03','2023-01-04'],'candidates':['B0','B1','M0','M1','M2'],'ridge_alpha':10.,'cost_margin':.0002,'max_positive_tickers':5,'target_weight':.2,'target_cap':.3,'seed':20261003,'public_model_budget_seconds':5400,'max_correction_retries':2,'chronos_id':'autogluon/chronos-2-small','chronos_channels':['open','close'],'chronos_quantile':.5,'chronos_cross_learning':False,'kronos_id':'NeoQuasar/Kronos-mini','tokenizer_id':'NeoQuasar/Kronos-Tokenizer-2k','kronos_T':1.,'kronos_top_p':.9,'kronos_sample_count':4,'pretraining_overlap':'unknown','production_guard_unchanged':True,'actual_availability_verified':False,'features':NUMERIC,'volatility_ddof':1,'volume_denominator':'mean of last 35 completed observations, includes last','normalization':'fit train only; ticker/round/weekday one-hot; Ridge intercept unpenalized','rank_metrics':{'net_cumulative_return':'descending','sharpe_ratio':'descending','maximum_drawdown':'ascending','average_turnover':'ascending'},'selection':'first 15 observed non-early-close research trading days in Jan/Apr/Jul/Oct 2024','cache_identity_fields':['data hash','config hash','code hash','checkpoint revision','preprocessing','clock','seed'],'execution_limits':'4 independent blocks per completed candidate; separate 2-day real integration smoke; speed/repro/causality probes only; 2 correction retries per candidate; no tuning'})
 assert sha(ROOT/cfg['data_relative'])==cfg['data_sha256']
 r=Replay(cfg);blocks={};rows=[]
 for month in [1,4,7,10]:
  days=sorted(set(d for d in r.days if d.startswith(f'2024-{month:02}') and d not in cfg['early_close_dates']))[:15]
  indices=np.flatnonzero(np.isin(r.days,days));assert len(indices)==105
  mappings=[r.mapping(int(i),j==len(indices)-1) for j,i in enumerate(indices)]
  blocks[f'2024_{month:02}']={'dates':days,'indices':indices.tolist(),'expected_rounds':len(indices),'valid_mask':[m['input_valid'] for m in mappings],'input_reasons':[m['input_reason'] for m in mappings]}
  rows += [{'block':f'2024_{month:02}',**m} for m in mappings]
 cfg['blocks']=blocks;cfg['frozen_before_performance_utc']=pd.Timestamp.now(tz='UTC').isoformat()
 dump(EXP/'config.json',cfg);pd.DataFrame(rows).to_csv(EXP/'endpoint_mapping.csv',index=False)
 dump(EXP/'data_prepare_summary.json',{'rows':len(r.labels),'symbols':r.symbols,'data_min':r.labels[0].isoformat(),'data_max':r.labels[-1].isoformat(),'blocks':{b:{'dates':x['dates'],'rounds':x['expected_rounds'],'valid':sum(x['valid_mask'])} for b,x in blocks.items()},'no_performance_computed':True})
 print('Frozen four 105-round blocks and masks')
if __name__=='__main__':prepare()
