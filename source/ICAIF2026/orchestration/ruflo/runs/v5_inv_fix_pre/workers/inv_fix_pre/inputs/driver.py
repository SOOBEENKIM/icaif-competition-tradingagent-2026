"""One fixed iTransformer-inspired return estimator; original small implementation, not author reproduction."""
import copy,hashlib,importlib.metadata,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1];CYCLE='012_inverted_return_label_correction'
reg=json.loads((ROOT/'immutable_preregistrations'/f'{CYCLE}.json').read_text())
for n,h in reg['dependencies'].items():assert hashlib.sha256((PROJECT/n).read_bytes()).hexdigest()==h,n
for n,v in reg['package_versions'].items():assert importlib.metadata.version(n)==v,n
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v4_20261003'))
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from corrected_comparison import DailyReplay
from chronos_diagnostic_v4 import tasks_for
from v5_guard_v4 import Budget,sha,save

class Inverted(torch.nn.Module):
 def __init__(self):
  super().__init__();self.embed=torch.nn.Linear(154,64);layer=torch.nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True,norm_first=True);self.enc=torch.nn.TransformerEncoder(layer,2,enable_nested_tensor=False);self.head=torch.nn.Linear(64,1)
 def forward(self,x):return self.head(self.enc(self.embed(x))).squeeze(-1)

def condition(r,i,j):
 cut,_,h,reason=r.window(i,140);assert reason=='VALID' and (r.completions[h]<=cut).all()
 v=r.values[h];close=v[:,:,3];history=np.r_[np.zeros((1,30)),close[1:]/close[:-1]-1].T
 f=r.features(i,j,140).iloc[:,:11].to_numpy(float);mapping=r.mapping(i,j,140)
 extra=np.tile([mapping['prediction_length']/14,float(mapping['endpoint_field']=='close'),pd.Timestamp(mapping['endpoint_time']).hour/24],(30,1));x=np.c_[history,f,extra];assert x.shape==(30,154) and np.isfinite(x).all()
 identity={'input_sha256':hashlib.sha256(v.tobytes()+r.labels[h].asi8.tobytes()).hexdigest(),'mapping':mapping,'cutoff':cut.isoformat(),'ticker_order':r.symbols,'source':reg['driver_sha256'],'seed':reg['seed']};return x,identity

def partition(r,start,end):
 tasks,_=tasks_for(r,'2021-01-01','2025-12-31');kept=[];purged=[];bound=pd.Timestamp(end+' 23:59:59').tz_localize(r.cfg['research_timezone'])
 for i,j in tasks:
  if start<=r.days[i]<=end:
   same=np.where(r.days==r.days[i])[0];close=(int(same[-1]),'close')
   endpoints=[j,close];maps=[r.mapping(i,e,140) for e in endpoints]
   availability=[r.completions[e[0] if isinstance(e,tuple) else e] for e in endpoints]
   if any(pd.Timestamp(m['endpoint_time'])>bound or available>bound for m,available in zip(maps,availability)):
    purged.append({'origin':r.days[i],'all30stocks_and_both_endpoint_tasks_purged':True,'endpoints':[m['endpoint_time'] for m in maps],'assumed_label_available':[a.isoformat() for a in availability]});continue
   labels=[r.target(i,endpoint) for endpoint in endpoints]
   if not all(np.isfinite(y).all() and (y>-1).all() for y in labels):
    purged.append({'origin':r.days[i],'all30stocks_and_both_endpoint_tasks_purged':True,'reason':'nonfinite_or_physical_invalid_holdinglabel; panelmissingnotoriginalrawnull; noimputation','nonfinite_cells_per_task':[int((~np.isfinite(y)).sum()) for y in labels]});continue
   for endpoint,available,y in zip(endpoints,availability,labels):
    x,ident=condition(r,i,endpoint);ident['assumed_label_available']=available.isoformat();assert available<=bound and np.isfinite(y).all() and (y>-1).all();kept.append((x,y,ident))
 return kept,purged

def main():
 assert sha(Path(__file__))==reg['driver_sha256'];out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('existing cycle; no replay')
 out.mkdir();(out/'raw').mkdir();g=Budget(CYCLE,reg['limits'])
 with g.compute():
  torch.set_num_threads(4);torch.manual_seed(reg['seed']);cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21;assert sha(PROJECT/cfg['data_relative'])==reg['data_sha256'];r=DailyReplay(cfg)
  calendar=json.loads((ROOT/'xnys_public_schedule_2021_2025.json').read_text());expected=[pd.Timestamp(s['date']+' '+l).tz_localize(cfg['research_timezone']) for s in calendar['sessions'] for l in cfg['core_labels'] if pd.Timestamp(s['date']+' '+l).tz_localize(cfg['research_timezone'])<pd.Timestamp(s['close_et'])];assert list(r.labels)==expected
  rebuilt=DailyReplay({**cfg,'data_relative':reg['future_append_fixture']});tasks,excluded=tasks_for(r,'2023-07-01','2023-12-31');assert len(tasks)==126 and sum(isinstance(j,tuple) for i,j in tasks)==1;tests=[tasks[0],tasks[len(tasks)//2],tasks[-1]];model=Inverted().eval();scale=None;latencies=[];probes=[]
  def predict(rr,i,j,key):
   x,ident=condition(rr,i,j);canonical=[rr.symbols.index(s) for s in cfg['symbols']];x=x[canonical]
   if scale is not None:x=np.clip((x-scale['xc'])/scale['xs'],-10,10)
   ticket=g.reserve('forecast_origin',key);started=time.monotonic()
   try:
    with torch.inference_mode():mu=model(torch.tensor(x,dtype=torch.float32)[None]).numpy()[0].astype(float)
    if scale is not None:mu=mu*scale['ys']+scale['yc']
    mu=mu[np.argsort(canonical)];assert mu.shape==(30,) and np.isfinite(mu).all();elapsed=time.monotonic()-started;latencies.append(elapsed);np.savez(out/'raw'/f'{key}.npz',prediction=mu);save(out/'raw'/f'{key}.json',{'identity':ident,'file_sha256':sha(out/'raw'/f'{key}.npz'),'latency_seconds':elapsed});g.finish(ticket);return mu
   except BaseException:g.finish(ticket,'FAILED');raise
  def invariance(prefix):
   for k,(i,j) in enumerate(tests):
    base=predict(r,i,j,f'{prefix}_{k}_base');cut=r.window(i,140)[0];future=r.completions>cut
    for mode in ['nan','extreme']:
     other=copy.copy(r);other.values=r.values.copy();other.values[future]=np.nan if mode=='nan' else 1e20;changed=predict(other,i,j,f'{prefix}_{k}_{mode}');assert np.array_equal(base,changed)
    assert np.array_equal(base,predict(rebuilt,i,j,f'{prefix}_{k}_append'));probes.append({'stage':prefix,'origin':r.days[i],'nan_extreme_append_PASS':True})
   order=np.arange(29,-1,-1);other=copy.copy(r);other.symbols=[r.symbols[k] for k in order];other.values=r.values[:,order].copy();i,j=tests[0];base=predict(r,i,j,f'{prefix}_perm_reference');changed=predict(other,i,j,f'{prefix}_perm');assert np.array_equal(base,changed[np.argsort(order)])
  invariance('untrained');save(out/'untrained_preflight.json',{'status':'PASS','parameters':sum(p.numel() for p in model.parameters()),'probes':probes,'device':'cpu','no_performance_claim':True})
  assert reg['limits']['science_seconds']<=reg['limits']['fit_seconds'];ticket=g.reserve('fit','train_only_scaler_network_inner_checkpoint');start=time.monotonic()
  def fit_time():
   g.time();assert time.monotonic()-start<reg['limits']['fit_seconds'],'fit walltime cap'
  fit_time()
  try:
   train,pt=partition(r,'2021-01-01','2022-09-30');fit_time();valid,pv=partition(r,'2022-10-01','2022-12-31');fit_time();assert len(train)>=600 and len(valid)>=100
   x=np.stack([a[0] for a in train]);y=np.stack([a[1] for a in train]);xv=np.stack([a[0] for a in valid]);yv=np.stack([a[1] for a in valid])
   xc=np.median(x,axis=(0,1));xs=np.maximum(np.quantile(x,.75,axis=(0,1))-np.quantile(x,.25,axis=(0,1)),1e-6);yc=float(np.median(y));ys=float(max(np.quantile(y,.75)-np.quantile(y,.25),1e-6));assert np.isfinite(xc).all() and np.isfinite(xs).all() and (xs>0).all() and np.isfinite(yc) and np.isfinite(ys) and ys>0;scale=dict(xc=xc,xs=xs,yc=yc,ys=ys)
   x=torch.tensor(np.clip((x-xc)/xs,-10,10),dtype=torch.float32);y=torch.tensor((y-yc)/ys,dtype=torch.float32);xv=torch.tensor(np.clip((xv-xc)/xs,-10,10),dtype=torch.float32);yv=torch.tensor((yv-yc)/ys,dtype=torch.float32);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01);best=float('inf');checkpoint=None;history=[];stale=0
   for step in range(1,2001):
    fit_time()
    if time.monotonic()-start>reg['fit_soft_stop_seconds']:break
    model.train();ix=torch.randint(len(x),(32,));pred=model(x[ix]);loss=(pred-y[ix]).square().mean();assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
    if step%250==0:
     fit_time();model.eval()
     with torch.inference_mode():vl=sum(float((model(xv[k:k+32])-yv[k:k+32]).square().sum()) for k in range(0,len(xv),32))/yv.numel()
     fit_time();history.append({'updates':step,'inner_mse':vl,'train_mse':float(loss.detach()),'elapsed':time.monotonic()-start})
     if vl<best-.001:best=vl;checkpoint=copy.deepcopy(model.state_dict());stale=0
     else:stale+=1
     if stale>=3:break
   fit_time();assert checkpoint is not None;model.load_state_dict(checkpoint);model.eval();torch.save(checkpoint,out/'checkpoint.pt');np.savez(out/'transform.npz',**scale);save(out/'fit.json',{'status':'COMPLETED_VALIDATED','integrated_fit_count':1,'history':history,'train_tasks':len(train),'inner_tasks':len(valid),'train_identity':[a[2] for a in train],'inner_identity':[a[2] for a in valid],'purged':pt+pv,'train_only_scalers':True,'target':'actual open-to-next-open AND same-day-final-close simple holdingreturns','global_target_scale_no_asset_specific_target_stats':True,'checkpoint_sha256':sha(out/'checkpoint.pt'),'transform_sha256':sha(out/'transform.npz'),'fit_seconds':time.monotonic()-start});fit_time();g.finish(ticket)
  except BaseException:g.finish(ticket,'FAILED');raise
  invariance('trained');rows=[]
  for k,(i,j) in enumerate(tasks):
   mu=predict(r,i,j,f'diagnostic_{k}');truth=r.target(i,j);assert (mu>-1).all();pick=sorted(range(30),key=lambda z:(-mu[z],r.symbols[z]))[:10];rows.append({'date':r.days[i],'endpoint_kind':'final_close' if isinstance(j,tuple) else 'next_open','rank_ic':float(spearmanr(mu,truth).statistic),'selected_minus_ew':float(truth[pick].mean()-truth.mean()),'mae':float(abs(mu-truth).mean()),'bias':float((mu-truth).mean())})
  df=pd.DataFrame(rows);df.to_csv(out/'diagnostics.csv',index=False);d=df[df.endpoint_kind=='next_open'];ref=pd.read_csv(PROJECT/reg['C0_diagnostics']);ref=ref[ref.cross_learning==False][['date','endpoint_kind','rank_ic','selected_minus_ew']];paired=df.merge(ref,on=['date','endpoint_kind'],suffixes=('_candidate','_C0'),validate='one_to_one');assert len(paired)==126;paired.to_csv(out/'C0_comparison.csv',index=False);p=paired[paired.endpoint_kind=='next_open'];passed=bool(d.rank_ic.mean()>0 and d.selected_minus_ew.mean()>0 and (p.rank_ic_candidate-p.rank_ic_C0).mean()>0 and (p.selected_minus_ew_candidate-p.selected_minus_ew_C0).mean()>0)
  save(out/'screen.json',{'screen':'PASS' if passed else 'FAIL','means':d.mean(numeric_only=True).to_dict(),'excluded':excluded,'finalclose_separate':df[df.endpoint_kind=='final_close'].to_dict('records'),'p95_seconds':float(np.quantile(latencies,.95)),'fresh_forecasts':len(latencies),'not_author_reproduction':True,'not_blind':True,'joint_distribution':False,'calibration_verified':False,'promoted':False});assert np.quantile(latencies,.95)<=120;save(out/'causality.json',{'status':'PASS','probes':probes,'permutation_untrained_and_trained':True});save(out/'completion.json',{'status':'COMPLETED_DIAGNOSTIC_ONLY','files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='execution_ledger.json'}})
if __name__=='__main__':main()
