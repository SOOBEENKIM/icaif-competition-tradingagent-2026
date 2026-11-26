"""Frozen-checkpoint single sampling correction; pending independent reviewer approval."""
import copy,hashlib,importlib.metadata,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1];CYCLE='006_diffolio_sampling_stability_correction_v3'
REG=ROOT/'immutable_preregistrations'/f'{CYCLE}.json';reg=json.loads(REG.read_text())
for n,h in reg['dependencies'].items():assert hashlib.sha256((PROJECT/n).read_bytes()).hexdigest()==h,n
for n,v in reg['package_versions'].items():assert importlib.metadata.version(n)==v,n
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v4_20261003'))
from corrected_comparison import DailyReplay
from chronos_diagnostic_v4 import tasks_for,digest
from diffolio_diagnostic_v2 import condition,energy,crps
from diffolio_sampling_repair_v2 import Denoiser,sample,schedule
from v5_guard_v4 import Budget,save,sha
import torch

def main():
 assert sha(Path(__file__))==reg['driver_sha256'];out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('existing cycle no automatic replay')
 out.mkdir();(out/'raw').mkdir();(out/'cache').mkdir();(out/'probes').mkdir();g=Budget(CYCLE,reg['limits'])
 with g.compute():
  torch.set_num_threads(4);torch.manual_seed(20261004);cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21;assert sha(PROJECT/cfg['data_relative'])==reg['data_sha256'];r=DailyReplay(cfg)
  # Public secondary schedule fixes future session endpoints without market-value lookup.
  calendar=json.loads((ROOT/'xnys_public_schedule_2021_2025.json').read_text())
  expected=[]
  for session in calendar['sessions']:
   for label in cfg['core_labels']:
    stamp=pd.Timestamp(session['date']+' '+label).tz_localize(cfg['research_timezone'])
    if stamp<pd.Timestamp(session['close_et']):expected.append(stamp)
  assert list(r.labels)==expected,'raw-date grid differs from pinned public calendar; stop before any model calls'
  save(out/'calendar_preflight.json',{'status':'PASS','sessions':len(calendar['sessions']),'scheduled_bars':len(expected),'calendar_sha256':sha(ROOT/'xnys_public_schedule_2021_2025.json'),'raw_date_grid_equals_public_schedule':True,'provider_bar_meaning_unconfirmed':True})
  prior=PROJECT/reg['prior_cycle'];seal=json.loads((prior/'completion.json').read_text());assert all(sha(prior/n)==h for n,h in seal['files'].items());assert sha(prior/'completion.json')==reg['prior_completion_sha256']
  transform=dict(np.load(prior/'transform.npz'));assert sha(prior/'checkpoint.pt')==reg['checkpoint_sha256'] and sha(prior/'transform.npz')==reg['transform_sha256']
  assert all(np.isfinite(transform[n]).all() for n in ['feature_center','feature_scale','history_center','history_scale','target_center','target_scale'])
  assert all((transform[n]>0).all() for n in ['feature_scale','history_scale','target_scale'])
  assert np.isfinite(transform['target_center']+10*transform['target_scale']).all()
  assert (transform['target_center']-10*transform['target_scale']>-1).all(),'fixedboundsviolatephysicalsimplereturnsupport'
  model=Denoiser();model.load_state_dict(torch.load(prior/'checkpoint.pt',map_location='cpu',weights_only=True));model.eval();ab=schedule()
  sectors=json.loads((PROJECT/'vendor/starter-kit/universe.json').read_text())['sectors'];si=torch.tensor([next(k for k,(name,members) in enumerate(sectors.items()) if sym in members) for sym in cfg['symbols']]);latencies=[]
  def predict(replay,i,j,key,allow_cache=True):
   f,h,identity=condition(replay,i,j);identity.update(source=reg['driver_sha256'],model_sha256=reg['checkpoint_sha256'],transform_sha256=reg['transform_sha256'],sampler_sha256=reg['sampler_sha256'],device='cpu',dtype='float32',normalized_x0_clip=[-10,10],diffusion_steps=100,ddim_steps=20,samples=64);ck=digest(identity);cache=out/'cache'/f'{ck}.json'
   if allow_cache and cache.exists():
    old=json.loads(cache.read_text());assert old['identity']==identity;raw=np.load(out/'raw'/f'{ck}.npz')['joint_returns'];assert hashlib.sha256(raw.tobytes()).hexdigest()==old['samples_sha256'];return raw,identity
   reservation=g.reserve('forecast_origin',key);started=time.monotonic()
   try:
    order=np.array([replay.symbols.index(sym) for sym in cfg['symbols']]);f=f[order];h=h[order];f=np.clip((f-transform['feature_center'])/transform['feature_scale'],-10,10);h=np.clip((h-transform['history_center'])/transform['history_scale'],-10,10)
    normalized,sampling_stats=sample(model,torch.tensor(f,dtype=torch.float32)[None],torch.tensor(h,dtype=torch.float32)[None],si,ab,return_diagnostics=True);x=normalized*transform['target_scale']+transform['target_center'];x=x[:,np.argsort(order)];assert x.shape==(64,30) and np.isfinite(x).all() and (x>-1).all()
    latencies.append(time.monotonic()-started);body={'identity':identity,'samples_sha256':hashlib.sha256(x.tobytes()).hexdigest(),'sample_mean':x.mean(axis=0).tolist(),'latency_seconds':latencies[-1],'sampling_diagnostics':sampling_stats,'output':'joint64conditionalholdingreturn samples; fixedtraining-scaleclipped sampler; NOTcalibratedreturns','quality':['physicalreturngtminus1','boundsnotselectedwithdiagnosticreturns','priceavailabilityassumed','uncalibrated']}
    if not cache.exists():np.savez_compressed(out/'raw'/f'{ck}.npz',joint_returns=x);save(cache,body)
    else:save(out/'probes'/f'{key}.json',body)
    g.finish(reservation);return x,identity
   except BaseException:g.finish(reservation,'FAILED');raise
  tasks,excluded=tasks_for(r,'2023-07-01','2023-12-31');append=DailyReplay({**cfg,'data_relative':reg['future_append_fixture']});picked=[tasks[0],tasks[len(tasks)//2],tasks[-1]];proof=[]
  for pos,(i,j) in enumerate(picked):
   base,identity=predict(r,i,j,f'preflight_{pos}');_,k,_,_=r.window(i,140)
   for mode in ['nan','extreme','append']:
    changed=copy.copy(r);changed.values=r.values.copy()
    if mode=='append':changed=append
    else:changed.values[k:]=np.nan if mode=='nan' else 1e9
    other,ii=predict(changed,i,j,f'probe_{pos}_{mode}',allow_cache=False);assert ii==identity and np.array_equal(other,base);proof.append({'date':r.days[i],'mutation':mode,'PASS':True})
  i,j=picked[0];base,_=predict(r,i,j,'cached_permutation_ref');perm=np.arange(29,-1,-1);changed=copy.copy(r);changed.values=r.values[:,perm].copy();changed.symbols=[r.symbols[k] for k in perm];other,_=predict(changed,i,j,'fresh_permutation',allow_cache=False);assert np.array_equal(other[:,perm],base)
  assert np.quantile(latencies,.95)<=120;save(out/'preflight.json',{'status':'PASS','probes':proof,'permutation':'exact_aftercanonicaltickeralignment','sample_shape':[64,30],'physical_support':'>-1','p95':float(np.quantile(latencies,.95))})
  rows=[];oldcsv=pd.read_csv(prior/'diagnostics.csv');assert oldcsv.date.tolist()==[str(r.days[i]) for i,j in tasks]
  for number,(i,j) in enumerate(tasks):
   g.time();x,identity=predict(r,i,j,f'diagnostic_{number}');y=r.target(i,j);old=np.load(prior/'raw'/f'{number}.npz');assert np.allclose(old['truth'],y,atol=1e-12);baseline=old['ewma_reference'];mu=x.mean(axis=0);pick=sorted(range(30),key=lambda k:(-mu[k],r.symbols[k]))[:10]
   rows.append({'date':r.days[i],'endpoint_kind':'final_close' if isinstance(j,tuple) else 'next_open','rank_ic':float(spearmanr(mu,y).statistic),'selected_minus_ew':float(y[pick].mean()-y.mean()),'bias':float((mu-y).mean()),'mae':float(abs(mu-y).mean()),'energy_score':energy(x,y),'ewma_energy_score':energy(baseline,y),'crps':crps(x,y),'ewma_crps':crps(baseline,y),'coverage80':float(((y>=np.quantile(x,.1,axis=0))&(y<=np.quantile(x,.9,axis=0))).mean()),'at_normalized_bound_fraction':float(np.mean(np.isclose(x,(transform['target_center']-10*transform['target_scale'])[None],atol=1e-6)|np.isclose(x,(transform['target_center']+10*transform['target_scale'])[None],atol=1e-6)))})
  df=pd.DataFrame(rows);df.to_csv(out/'diagnostics.csv',index=False)
  comparison=df.merge(oldcsv,on=['date','endpoint_kind'],suffixes=('_clipped','_unbounded'),validate='one_to_one');comparison.to_csv(out/'comparison_vs_unbounded.csv',index=False)
  pair=comparison[comparison.endpoint_kind=='next_open'];metrics=['rank_ic','selected_minus_ew','bias','mae','energy_score','crps'];delta=np.stack([pair[k+'_clipped'].to_numpy()-pair[k+'_unbounded'].to_numpy() for k in metrics],axis=1);rng=np.random.default_rng(20261004);boot=np.array([delta[rng.integers(0,len(delta),len(delta))].mean(axis=0) for _ in range(2000)]);save(out/'paired_correction_changes.json',{'metrics':metrics,'mean_delta_clipped_minus_unbounded':dict(zip(metrics,delta.mean(axis=0).tolist())),'CI95_by_day':dict(zip(metrics,np.quantile(boot,[.025,.975],axis=0).T.tolist())),'not_blind':True,'old_distribution_failed_physicalsupport':True,'no_promotion_by_clipping_alone':True})
  d=df[df.endpoint_kind=='next_open'];alpha=bool(d.rank_ic.mean()>0 and d.selected_minus_ew.mean()>0);risk=bool(d.energy_score.mean()<d.ewma_energy_score.mean() and d.crps.mean()<d.ewma_crps.mean() and .7<=d.coverage80.mean()<=.95)
  save(out/'screen.json',{'alpha':'PASS' if alpha else 'FAIL','risk':'PASS' if risk else 'FAIL','means':d.mean(numeric_only=True).to_dict(),'final_close_separate':df[df.endpoint_kind=='final_close'].to_dict('records'),'exclusions':excluded,'p95':float(np.quantile(latencies,.95)),'promoted':False,'new_fit':0,'EWMAcached_origins_reused':126,'one_supported_correction_maximum':True,'next_ifbothfail':'stopDfamily—notlongertrainingoradditionalclippingtune','postreview_required':True})
  save(out/'completion.json',{'status':'COMPLETED_VALIDATED_DIAGNOSTIC','new_fits':0,'new_accounts':0,'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
 print(json.dumps({'alpha':alpha,'risk':risk,'newfit':0,'account':0}))
if __name__=='__main__':main()
