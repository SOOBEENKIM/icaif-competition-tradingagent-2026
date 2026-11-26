"""Single integrated train-only fit and frozen joint-return diagnostic, no account engines."""
import copy,hashlib,importlib.metadata,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1];CYCLE='004_diffolio_reduced_joint_diagnostic_v2'
REG=ROOT/'immutable_preregistrations'/f'{CYCLE}.json';reg=json.loads(REG.read_text())
for name,h in reg['dependencies'].items():assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==h,name
for name,v in reg['package_versions'].items():assert importlib.metadata.version(name)==v,name
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v4_20261003'))
from corrected_comparison import DailyReplay
from chronos_diagnostic_v4 import tasks_for,digest
from v5_guard_v4 import Budget,save,sha
import torch
from diffolio_reduced import Denoiser,schedule,sample

def condition(r,i,j):
 cut,_,h,reason=r.window(i,140);assert reason=='VALID' and (r.completions[h]<=cut).all()
 values=r.values[h];close=values[:,:,3];returns=close[1:]/close[:-1]-1
 raw=r.features(i,j,140).iloc[:,:11].to_numpy(float)
 mapping=r.mapping(i,j,140)
 extra=np.tile([mapping['prediction_length']/14,float(mapping['endpoint_field']=='close'),float(pd.Timestamp(mapping['endpoint_time']).hour)/24],(30,1))
 features=np.c_[raw,extra]
 rr=np.r_[np.zeros((1,30)),returns];vol=values[:,:,4]/np.maximum(values[-35:,:,4].mean(axis=0),1e-8)
 seq=np.stack([rr,(values[:,:,1]-values[:,:,2])/close,close/values[:,:,0]-1,np.log1p(vol)],axis=2)
 history=seq.transpose(1,0,2).reshape(30,14,10,4).mean(axis=2)
 identity={'input_sha256':hashlib.sha256(values.tobytes()+r.labels[h].asi8.tobytes()).hexdigest(),'cutoff':cut.isoformat(),'mapping':mapping,'ticker_order':r.symbols,'context':140,'seed':20261004,'source':reg['driver_sha256']}
 assert np.isfinite(features).all() and np.isfinite(history).all()
 return features,history,identity

def partition(r,start,end):
 # Preserve chronological actual next day endpoint, never relabel split's last day as finalclose.
 tasks,_=tasks_for(r,'2021-01-01','2025-12-31');kept=[];purged=[]
 bound=pd.Timestamp(end+' 23:59:59').tz_localize(r.cfg['research_timezone'])
 for i,j in tasks:
  if start<=r.days[i]<=end:
   endpoint=pd.Timestamp(r.mapping(i,j,140)['endpoint_time'])
   if endpoint>bound:purged.append({'date':r.days[i],'endpoint':endpoint.isoformat(),'reason':'whole30asset label ends outside split'});continue
   f,h,identity=condition(r,i,j);y=r.target(i,j)
   kept.append((i,j,f,h,y,identity))
 return kept,purged

def energy(samples,y):
 first=np.linalg.norm(samples-y,axis=1).mean();second=np.linalg.norm(samples[:,None,:]-samples[None,:,:],axis=2).mean();return float(first-.5*second)
def crps(samples,y):return float((abs(samples-y).mean(axis=0)-.5*abs(samples[:,None,:]-samples[None,:,:]).mean(axis=(0,1))).mean())
def main():
 assert sha(Path(__file__))==reg['driver_sha256'];out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('no automatic replay')
 out.mkdir();(out/'raw').mkdir();(out/'cache').mkdir();g=Budget(CYCLE,reg['limits'])
 with g.compute():
  torch.set_num_threads(4);torch.manual_seed(20261004);np.random.seed(20261004)
  cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21
  assert sha(PROJECT/cfg['data_relative'])==reg['data_sha256'];r=DailyReplay(cfg)
  sectors=json.loads((PROJECT/'vendor/starter-kit/universe.json').read_text())['sectors'];si=torch.tensor([next(k for k,(name,members) in enumerate(sectors.items()) if sym in members) for sym in r.symbols])
  append_cfg={**cfg,'data_relative':reg['future_append_fixture']};rebuilt=DailyReplay(append_cfg)
  ab=schedule();model=Denoiser();parameter_count=sum(p.numel() for p in model.parameters());tasks,excluded=tasks_for(r,'2023-07-01','2023-12-31')
  # Preflight uses untrained weights and identity scale only; no fitted transformer before reservation.
  tests=[tasks[0],tasks[len(tasks)//2],tasks[-1]];probe=[]
  def raw_predict(replay,i,j,key,model=model,transform=None):
   f,h,identity=condition(replay,i,j);reservation=g.reserve('forecast_origin',key);start=time.monotonic()
   try:
    canonical=np.array([replay.symbols.index(sym) for sym in cfg['symbols']]);f=f[canonical];h=h[canonical]
    if transform is not None:f=np.clip((f-transform['feature_center'])/transform['feature_scale'],-10,10);h=np.clip((h-transform['history_center'])/transform['history_scale'],-10,10)
    x=sample(model,torch.tensor(f,dtype=torch.float32)[None],torch.tensor(h,dtype=torch.float32)[None],si,ab)
    if transform is not None:x=x*transform['target_scale']+transform['target_center']
    x=x[:,np.argsort(canonical)]
    assert x.shape==(64,30) and np.isfinite(x).all();elapsed=time.monotonic()-start
    g.finish(reservation);return x,identity,elapsed
   except BaseException:g.finish(reservation,'FAILED');raise
  for number,(i,j) in enumerate(tests):
   base,identity,latency=raw_predict(r,i,j,f'untrained_{number}');_,k,_,_=r.window(i,140)
   for mode in ['nan','extreme','append']:
    changed=copy.copy(r);changed.values=r.values.copy()
    if mode=='append':changed=rebuilt
    else:changed.values[k:]=np.nan if mode=='nan' else 1e9
    xx,ii,_=raw_predict(changed,i,j,f'untrained_{number}_{mode}');assert ii==identity and np.array_equal(xx,base)
   probe.append({'origin':r.days[i],'shape':[64,30],'latency_seconds':latency,'nan_extreme_fresh_PASS':True,'not_predictive_performance':True})
  order=np.arange(29,-1,-1);permuted=copy.copy(r);permuted.symbols=[r.symbols[k] for k in order];permuted.values=r.values[:,order].copy();i,j=tests[0];xx,_,_=raw_predict(permuted,i,j,'untrained_permutation');base,_,_=raw_predict(r,i,j,'untrained_permutation_reference');assert np.array_equal(xx[:,np.argsort(order)],base)
  assert max(x['latency_seconds'] for x in probe)<=120,'untrained latency target failed'
  save(out/'untrained_preflight.json',{'status':'PASS','device':'cpu','parameters':parameter_count,'probes':probe,'terminal_alpha_bar':float(ab[-1]),'samples_not_returns_until_fit':True})
  fit=g.reserve('fit','integrated_train_only_scaler_prior_network_checkpoint_selection');fitstart=time.monotonic()
  try:
   train,purged_train=partition(r,'2021-01-01','2022-09-30');valid,purged_valid=partition(r,'2022-10-01','2022-12-31');assert len(train)>=300 and len(valid)>=40
   f=np.stack([x[2] for x in train]);h=np.stack([x[3] for x in train]);y=np.stack([x[4] for x in train]);fv=np.stack([x[2] for x in valid]);hv=np.stack([x[3] for x in valid]);yv=np.stack([x[4] for x in valid])
   def robust(x,axis):
    center=np.median(x,axis=axis);scale=np.quantile(x,.75,axis=axis)-np.quantile(x,.25,axis=axis);return center,np.maximum(scale,1e-6)
   fc,fs=robust(f,(0,1));hc,hs=robust(h,(0,1,2));yc,ys=robust(y,0)
   transform={'feature_center':fc,'feature_scale':fs,'history_center':hc,'history_scale':hs,'target_center':yc,'target_scale':ys}
   f=torch.tensor(np.clip((f-fc)/fs,-10,10),dtype=torch.float32);h=torch.tensor(np.clip((h-hc)/hs,-10,10),dtype=torch.float32);y=torch.tensor((y-yc)/ys,dtype=torch.float32)
   fv=torch.tensor(np.clip((fv-fc)/fs,-10,10),dtype=torch.float32);hv=torch.tensor(np.clip((hv-hc)/hs,-10,10),dtype=torch.float32);yv=torch.tensor((yv-yc)/ys,dtype=torch.float32)
   prior=np.corrcoef(np.clip(np.stack([x[4] for x in train]),yc-5*ys,yc+5*ys),rowvar=False);prior=.8*prior+.2*np.eye(30);assert np.isfinite(prior).all()
   corr=torch.tensor(prior,dtype=torch.float32);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01);best=float('inf');best_state=None;history=[];stale=0
   vg=torch.Generator().manual_seed(20261004);vtime=torch.randint(0,100,(len(valid),),generator=vg);vnoise=torch.randn(yv.shape,generator=vg)
   for step in range(1,3001):
    g.time()
    if time.monotonic()-fitstart>=reg['fit_soft_stop_seconds']:break
    model.train();ix=torch.randint(0,len(train),(32,));t=torch.randint(0,100,(32,));noise=torch.randn((32,30));a=ab[t,None];noisy=a.sqrt()*y[ix]+(1-a).sqrt()*noise
    eps,att=model(noisy,t,f[ix],h[ix],si);mse=(eps-noise).square().mean();align=-torch.nn.functional.cosine_similarity(att,corr[None],dim=-1).mean();loss=mse+.01*align
    assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
    if step%250==0:
     model.eval();vl=[]
     with torch.inference_mode():
      for k in range(0,len(valid),32):
       g.time();aa=ab[vtime[k:k+32],None];vn=aa.sqrt()*yv[k:k+32]+(1-aa).sqrt()*vnoise[k:k+32]
       ev,_=model(vn,vtime[k:k+32],fv[k:k+32],hv[k:k+32],si);vl.append((ev-vnoise[k:k+32]).square().mean().item()*len(ev))
     value=sum(vl)/len(valid);history.append({'updates':step,'train_noise_mse':float(mse),'train_correlation_loss':float(align),'inner_noise_mse':value,'elapsed':time.monotonic()-fitstart})
     if value<best-.001:best=value;best_state=copy.deepcopy(model.state_dict());stale=0
     else:stale+=1
     if stale>=3:break
   assert best_state is not None,'fit wall stop before first inner validation'
   model.load_state_dict(best_state);model.eval();torch.save(best_state,out/'checkpoint.pt');np.savez(out/'transform.npz',**transform,correlation_prior=prior)
   save(out/'fit.json',{'status':'COMPLETED_VALIDATED','integrated_fit_count':1,'parameters':parameter_count,'optimizer':'AdamW lr1e-4 weightdecay.01','history':history,'train_days':len(train),'inner_days':len(valid),'train_origins':[x[5] for x in train],'inner_origins':[x[5] for x in valid],'whole_day_purge':purged_train+purged_valid,'train_only_scaler_and_correlation':True,'best_inner_loss':best,'checkpoint_sha256':sha(out/'checkpoint.pt'),'transform_sha256':sha(out/'transform.npz'),'fit_seconds':time.monotonic()-fitstart,'calibration_fit':0,'max3000updates':True})
   g.finish(fit)
  except BaseException:g.finish(fit,'FAILED');raise
  rows=[];latencies=[]
  for number,(i,j) in enumerate(tasks):
   g.time();samples,identity,latency=raw_predict(r,i,j,f'trained_{number}',transform=transform);truth=r.target(i,j);latencies.append(latency)
   # Online closed-form past EWMA reference is not optimizer fitting; one actual reference origin counted.
   reserve=g.reserve('forecast_origin',f'ewma_reference_{number}')
   try:
    _,_,hi,_=r.window(i,140);opens=[k for k in hi if r.labels[k].strftime('%H:%M')=='09:30']
    if not isinstance(j,tuple):rr=r.values[opens[1:],:,0]/r.values[opens[:-1],:,0]-1
    else:
     pairs=[(k,int(hi[r.days[hi]==r.days[k]][-1])) for k in opens];rr=np.stack([r.values[e,:,3]/r.values[k,:,0]-1 for k,e in pairs])
    assert len(rr)>=10 and np.isfinite(rr).all();weights=.94**np.arange(len(rr)-1,-1,-1);weights/=weights.sum();cov=(rr*weights[:,None]).T@rr;cov=.8*cov+.2*np.diag(np.diag(cov))
    # explicit hourly-count scaled covariance proxy, no learned mean/covariance or future prices.
    baseline=np.random.default_rng(20261004).multivariate_normal(np.zeros(30),cov,64);g.finish(reserve)
   except BaseException:g.finish(reserve,'FAILED');raise
   mu=samples.mean(axis=0);pick=sorted(range(30),key=lambda k:(-mu[k],r.symbols[k]))[:10]
   es=energy(samples,truth);be=energy(baseline,truth);coverage=float(((truth>=np.quantile(samples,.1,axis=0))&(truth<=np.quantile(samples,.9,axis=0))).mean())
   np.savez_compressed(out/'raw'/f'{number}.npz',joint_returns=samples,ewma_reference=baseline,truth=truth)
   save(out/'cache'/f'{number}.json',{'identity':identity,'checkpoint_sha256':sha(out/'checkpoint.pt'),'transform_sha256':sha(out/'transform.npz'),'samples_sha256':hashlib.sha256(samples.tobytes()).hexdigest(),'sample_mean':mu.tolist(),'output_meaning':'conditional64jointholdingreturn samples and finiteMonteCarlo mean, uncalibrated model distribution','lineage':'price-only reduction inspiredbyDiffolio;originalauthorcode/licensenotestablished;notexactreproduction','latency_seconds':latency})
   rows.append({'date':r.days[i],'endpoint_kind':'final_close' if isinstance(j,tuple) else 'next_open','rank_ic':float(spearmanr(mu,truth).statistic),'selected_minus_ew':float(truth[pick].mean()-truth.mean()),'bias':float((mu-truth).mean()),'mae':float(abs(mu-truth).mean()),'energy_score':es,'ewma_energy_score':be,'crps':crps(samples,truth),'ewma_crps':crps(baseline,truth),'coverage80':coverage})
   if (i,j) in tests:
    _,k,_,_=r.window(i,140)
    for mode in ['nan','extreme','append']:
     changed=copy.copy(r);changed.values=r.values.copy()
     if mode=='append':changed=rebuilt
     else:changed.values[k:]=np.nan if mode=='nan' else 1e9
     x,ident,_=raw_predict(changed,i,j,f'trained_future_{number}_{mode}',transform=transform);assert ident==identity and np.array_equal(x,samples)
  i,j=tests[0];base,_,_=raw_predict(r,i,j,'trained_permutation_reference',transform=transform);xx,_,_=raw_predict(permuted,i,j,'trained_permutation',transform=transform);assert np.array_equal(xx[:,np.argsort(order)],base)
  assert np.quantile(latencies,.95)<=120,'trained latency target failed'
  df=pd.DataFrame(rows);df.to_csv(out/'diagnostics.csv',index=False);d=df[df.endpoint_kind=='next_open'];alpha=bool(d.rank_ic.mean()>0 and d.selected_minus_ew.mean()>0);risk=bool(d.energy_score.mean()<d.ewma_energy_score.mean() and d.crps.mean()<d.ewma_crps.mean() and .7<=d.coverage80.mean()<=.95)
  save(out/'screen.json',{'alpha_screen':'PASS' if alpha else 'FAIL','risk_distribution_screen':'PASS' if risk else 'FAIL','means':d.mean(numeric_only=True).to_dict(),'finalclose_separate':df[df.endpoint_kind=='final_close'].to_dict('records'),'exclusions':excluded,'latency_p95_seconds':float(np.quantile(latencies,.95)),'not_investment_risk_contribution_proof':True,'past_ewma_holdingvariance_proxy_limit':'EWMA.94 ofavailablepastdailyopen-tonextopen orpastopen-tomodeledclose, context140, zeroMean,20pctdiagonalshrink;small~20daywindow;fixedclosedformonlineforecast notoptimizedfit' , 'promotion':False})
  save(out/'completion.json',{'status':'COMPLETED_VALIDATED_DIAGNOSTIC','new_accounts':0,'new_fits':1,'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
 print(json.dumps({'alpha_screen':alpha,'risk_screen':risk,'fits':1,'account':0}))
if __name__=='__main__':
 try:main()
 except BaseException as error:
  out=ROOT/'cycles'/CYCLE
  if out.exists():save(out/'failure.json',{'status':'FAILED_NOT_VALIDATED','type':type(error).__name__,'reason':str(error),'no_auto_replay':True})
  raise
