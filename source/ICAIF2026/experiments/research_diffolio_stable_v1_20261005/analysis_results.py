"""Local financial and distribution analyses; never tune on2025."""
import json,math,sys,hashlib,shutil,importlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from common import H,R,sha,write,Budget
SEEDS=[20261004,20261005]
def read(p):return json.loads(Path(p).read_text())
def summary_tables():
 rows=[];ab=[]
 for p in sorted((H/'accounts').glob('*/summary.json')):
  x=read(p);tag=x['account'];parts=tag.split('_')
  if tag.startswith('OPS_'):continue
  if parts[0] in ['B0','B1','B2']:candidate=parts[0];seed=None;year=int(parts[1]);window=parts[2]
  elif parts[0] in ['D','S','E'] and parts[1] in ['20261004','20261005']:candidate=parts[0];seed=int(parts[1]);year=int(parts[2]);window=parts[3]
  else:ab.append({'kind':'common_GOP_firststep','source_model':'S','account':tag,**x});continue
  row={'year':year,'candidate':candidate,'seed':seed,'window':window,**x}
  if window in ['cost0','matched']:ab.append({'kind':'same_target_cost0' if window=='cost0' else 'target_exposure_matched_EW','source_model':candidate,**row})
  else:rows.append(row)
 df=pd.DataFrame(rows)
 if df.empty:return
 df[df.window=='annual'].to_csv(H/'annual_comparison.csv',index=False);df[df.window!='annual'].to_csv(H/'window_comparison.csv',index=False)
 ranks=[]
 for year in [2024,2025]:
  for window in ['annual','01','04','07','10']:
   for seed in SEEDS:
    for group,candidates in [('basic5',['B0','B1','B2','D','S']),('ensemble6',['B0','B1','B2','D','S','E'])]:
     sub=df[(df.year==year)&(df.window==window)&((df.seed==seed)|df.seed.isna())&df.candidate.isin(candidates)].copy()
     if set(sub.candidate)!=set(candidates):continue
     for metric,higher in [('CR',True),('Sharpe',True),('MDD',False),('turnover',False)]:sub[metric+'_rank']=sub[metric].rank(method='average',ascending=not higher)
     sub['average_rank']=sub[[x+'_rank' for x in ['CR','Sharpe','MDD','turnover']]].mean(axis=1);sub['seed']=seed;sub['candidate_group']=group;ranks+=sub.to_dict('records')
 pd.DataFrame(ranks).to_csv(H/'rank_comparison.csv',index=False);pd.DataFrame(ab).to_csv(H/'ablation.csv',index=False)
 if ranks:
  rk=pd.DataFrame(ranks);rk[rk.window!='annual'].groupby(['year','candidate_group','candidate','seed'])[['CR_rank','Sharpe_rank','MDD_rank','turnover_rank','average_rank']].mean().reset_index().to_csv(H/'short_window_rank_summary.csv',index=False)
 df.groupby(['year','window','candidate'])[['CR','Sharpe','MDD','turnover']].agg(['mean','min','max']).to_csv(H/'seed_mean_range.csv')

def scores(samples,y):
 m=samples.mean(axis=0);bias=m-y;crps=np.abs(samples-y).mean(axis=0)-.5*np.abs(samples[:,None]-samples[None,:]).mean(axis=(0,1));corr=spearmanr(m,y).statistic
 out={'bias':float(bias.mean()),'MSE':float((bias**2).mean()),'MAE':float(np.abs(bias).mean()),'RankIC':float(corr) if np.isfinite(corr) else None,'CRPS':float(crps.mean()),'EnergyScore':float(np.linalg.norm(samples-y,axis=1).mean()-(pdist(samples).mean()*(len(samples)-1)/len(samples)/2 if len(samples)>1 else 0)),'signal_above_roundtrip_20bp_fraction':float((np.abs(m)>.002).mean()),'prediction_crossasset_std':float(m.std()),'sample_std_mean':float(samples.std(axis=0,ddof=1).mean()),'covariance_min_eigenvalue':float(np.linalg.eigvalsh(np.cov(samples.T,ddof=1)).min()),'sample_shape':str(samples.shape),'invalid_return_fraction':float((samples<=-1).mean())}
 for level in [.5,.8,.9]:
  lo,hi=np.quantile(samples,[(1-level)/2,(1+level)/2],axis=0);out[f'coverage_{int(level*100)}']=float(((y>=lo)&(y<=hi)).mean());out[f'width_{int(level*100)}']=float((hi-lo).mean())
 return out

def support_and_fallback(year):
 """Savedforecast validity and actualHOLD accounting; no subsetcounterfactual ornewcalls."""
 rows=[];summary=[]
 for name in ['D','S']:
  for seed in SEEDS:
   folder=H/'accounts'/f'{name}_{seed}_{year}_annual'
   if not (folder/'sealed.json').exists():continue
   account=read(folder/'summary.json');byday={}
   for r in read(folder/'rounds.json'):byday.setdefault(r['time'][:10],[]).append(r)
   current=[]
   for d,rr in sorted(byday.items()):
    with np.load(H/'forecasts'/f'{name}_{seed}_train{year-1}'/(d+'.npz')) as z:ss=z['samples']
    native=ss if name=='D' else np.expm1(ss.sum(axis=1));invalid=int((native<=-1).sum());nonfinite=int((~np.isfinite(native)).sum());guard=(invalid>0 or nonfinite>0) if name=='D' else (not np.isfinite(ss).all() or np.abs(ss.sum(axis=1)).max()>50)
    first,last=rr[0],rr[-1];detail=first['optimizer'] or {};reason=detail.get('failure',detail.get('status','none'));post=first['pre_nav']-first['fee']
    row={'year':year,'model':name,'seed':seed,'date':d,'origin_count':1,'forecast_samples':len(ss),'native_horizon':1 if name=='D' else 20,'native_units':'simple' if name=='D' else 'cumulative_simple_from_step_log','native_sample_elements':native.size,'path_elements':ss.size,'native_invalid_simple_elements':invalid,'native_nonfinite_elements':nonfinite,'native_invalid_fraction':invalid/native.size,'allocator_input_guard_pass':not guard,'model_numeric_domain_pass':invalid==nonfinite==0 and not guard,'r1_status':first['status'],'fallback_reason':reason,'cash_fraction_pre_execution':first['cash_before']/first['pre_nav'],'cash_fraction_post_execution':first['cash']/post,'stock_exposure_post_execution':first['exposure'],'actual_day_return_fee_and_overnight':last['end_nav']/first['pre_nav']-1,'actual_day_gross':sum(x['gross'] for x in rr),'actual_day_fees':sum(x['fee'] for x in rr),'sample_min':float(np.nanmin(native)),'sample_max':float(np.nanmax(native))};rows.append(row);current.append(row)
   g=pd.DataFrame(current);numeric=bool(g.model_numeric_domain_pass.all());guardfail=int((~g.allocator_input_guard_pass).sum());hold=g.r1_status!='TARGET_EXECUTED'
   summary.append({'year':year,'model':name,'seed':seed,'origins':len(g),'forecast_samples_per_origin':100 if name=='D' else 50,'model_numeric_domain_status':'PASS_ALL' if numeric else 'FAIL_PARTIAL_OR_GUARD','native_invalid_origins':int((g.native_invalid_simple_elements>0).sum()),'native_invalid_elements':int(g.native_invalid_simple_elements.sum()),'native_nonfinite_elements':int(g.native_nonfinite_elements.sum()),'native_sample_elements':int(g.native_sample_elements.sum()),'allocator_guard_HOLD_origins':guardfail,'pipeline_HOLD_origins':int(hold.sum()),'pipeline_TARGET_origins':int((~hold).sum()),'fallback_reason_counts':__import__('json').dumps(g[hold].fallback_reason.value_counts().to_dict()),'mean_cash_fraction_all':g.cash_fraction_post_execution.mean(),'mean_cash_fraction_guard_HOLD':g.loc[~g.allocator_input_guard_pass,'cash_fraction_post_execution'].mean() if guardfail else None,'mean_stock_exposure_all':g.stock_exposure_post_execution.mean(),'pipeline_CR_including_HOLD':account['CR'],'normal_forecast_only_CR':'notdefined; no counterfactual/subset annualCR','pipeline_ledger_validity':'Seeindependentallaccountaudit; shape/physicalvalidity isseparate','model_numeric_domain_pass':numeric})
 df=pd.DataFrame(rows);df.to_csv(H/f'support_fallback_by_date_{year}.csv',index=False);pd.DataFrame(summary).to_csv(H/f'support_fallback_summary_{year}.csv',index=False)
 if not df.empty:df.groupby(['year','model','seed','allocator_input_guard_pass','r1_status','fallback_reason'],dropna=False).agg(days=('date','count'),invalid_elements=('native_invalid_simple_elements','sum'),mean_cash_fraction=('cash_fraction_post_execution','mean'),mean_stock_exposure=('stock_exposure_post_execution','mean'),sum_fees=('actual_day_fees','sum'),sum_gross=('actual_day_gross','sum'),mean_actual_day_return=('actual_day_return_fee_and_overnight','mean')).reset_index().to_csv(H/f'support_fallback_groups_{year}.csv',index=False)
 combined=[pd.read_csv(p) for p in sorted(H.glob('support_fallback_summary_20*.csv'))];allsummary=pd.concat(combined,ignore_index=True) if combined else pd.DataFrame();allsummary.to_csv(H/'support_fallback_summary.csv',index=False)
 write(f'model_validity_{year}.json',{'scope':'Model output numerical/domain status vs fallback-awarepolicy financialresults; noforbiddenclip/samplediscard','model_results':summary,'ensemble_scope':'Onlyavailablevalid targetweights combined; eitherNone => wholeE HOLD. Optionalexistingchoice isadapter usable-output feasibility, notanassertionallmodeldraws numericallyvalid. No invalidweight/samples usedforallocations.','group_return_interpretation':'Descriptivemeanactualdayreturns ondistinctdategroups; notcausal effect/continuousannualCR/normalforecast-onlyperformance'})
 return summary

def diagnostics(year):
 support_and_fallback(year)
 z=np.load(H/'features.npz');y=np.load(H/'labels.npz');rows=[];empmeta=H/f'empirical_forecast_{year}.json';ids=np.flatnonzero(np.char.startswith(z['days'],str(year)))
 if not empmeta.exists():Budget().use('origins',len(ids),f'EMP_HISTORY120_{year}');write(empmeta.name,{'origins':len(ids),'samples_per_origin':120,'source':'features.history completedR1past120 only','features_sha256':sha(H/'features.npz'),'units':'simple_next_R1','fit':0})
 for j in ids:
  d=str(z['days'][j]);target=y['target1'][j]
  if np.isfinite(target).all() and j+1<len(z['days']) and z['days'][j+1]<=f'{year}-12-31':rows.append({'year':year,'date':d,'model':'EMP_HISTORY120','seed':None,'horizon':1,**scores(z['history'][j].astype(float),target)})
  for n in ['D','S']:
   for seed in SEEDS:
    p=H/'forecasts'/f'{n}_{seed}_train{year-1}'/(d+'.npz')
    if not p.exists():continue
    ss=np.load(p)['samples'];single=ss if n=='D' else np.expm1(ss[:,0])
    if np.isfinite(target).all() and j+1<len(z['days']) and z['days'][j+1]<=f'{year}-12-31':rows.append({'year':year,'date':d,'model':n,'seed':seed,'horizon':1,**scores(single,target)})
    if n=='S' and np.isfinite(y['path'][j]).all() and j+20<len(z['days']) and z['days'][j+20]<=f'{year}-12-31':rows.append({'year':year,'date':d,'model':n,'seed':seed,'horizon':20,**scores(np.expm1(ss.sum(axis=1)),np.expm1(y['path'][j].sum(axis=0)))})
 pd.DataFrame(rows).to_csv(H/f'prediction_diagnostics_{year}.csv',index=False)
 allrows=[pd.read_csv(p) for p in sorted(H.glob('prediction_diagnostics_20*.csv'))];allrows=pd.concat(allrows,ignore_index=True);allrows.to_csv(H/'prediction_diagnostics.csv',index=False)
 numeric=[c for c in allrows if c not in ['year','date','model','seed','horizon','sample_shape']];allrows.groupby(['year','model','seed','horizon'],dropna=False)[numeric].mean().reset_index().to_csv(H/'prediction_diagnostic_summary.csv',index=False)
 development_review(year)

def causality(year):
 import predict as module
 from allocators import gop,bl
 report=[];original_h=module.H;z=np.load(H/'features.npz');labels=np.load(H/'labels.npz');j=int(np.flatnonzero(np.char.startswith(z['days'],str(year)))[0]);d=str(z['days'][j]);old=np.zeros(30)
 for name in ['D','S']:
  for seed in [SEEDS[0]]:
   checkpoint=H/'fits'/f'{name}_{seed}_train{year-1}'/'checkpoint.pt'
   if not checkpoint.exists():continue
   source_name='features_factor_asof.npz' if name=='D' else 'features.npz';zz=np.load(H/source_name);outputs=[];weights=[];loaded=[]
   try:
    for world in ['base','future_tampered']:
     t=H/'verification'/'causality'/f'{name}_{seed}_{world}';t.mkdir(parents=True,exist_ok=True);fit=t/'fits'/f'{name}_{seed}_train{year-1}';fit.mkdir(parents=True,exist_ok=True)
     for dst,src in [(fit/'checkpoint.pt',checkpoint),(t/'models.py',H/'models.py')]:
      if not dst.exists():dst.symlink_to(src)
     subset={k:zz[k][[j,min(j+1,len(zz[k])-1)]].copy() if k!='symbols' else zz[k].copy() for k in zz.files};subset['days'][1]='2029-01-01'
     if world=='future_tampered':
      for k in ['asset','market','stable_macro','stable_corporate','history','lastclose']:subset[k][1]=999
     np.savez_compressed(t/source_name,**subset);np.savez_compressed(t/'labels.npz',target1=labels['target1'][[j]].copy()*(1000 if world=='future_tampered' else 1));np.savez_compressed(t/'quotes.npz',prices=np.array([999999 if world=='future_tampered' else 1.]))
     savedload=np.load
     def spy(path,*args,**kwargs):
      pp=Path(path);loaded.append(str(pp))
      if pp.name in ['labels.npz','quotes.npz']:raise AssertionError('EVALUATOR_DATA_READ')
      return savedload(path,*args,**kwargs)
     savedwrite=module.write
     def localwrite(rel,obj):
      dest=t/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
     module.H=t;module.write=localwrite;module.np.load=spy
     try:result=module.predict(name,seed,year-1,year)[d]
     finally:module.np.load=savedload;module.write=savedwrite
     outputs.append(result);w,_=gop(result,old) if name=='D' else bl(result,z['history'][j]);weights.append(w)
    error=float(np.max(np.abs(outputs[0]-outputs[1])));sameweights=(weights[0] is None and weights[1] is None) or (weights[0] is not None and weights[1] is not None and np.allclose(weights[0],weights[1],atol=1e-10,rtol=0));assert error==0 and sameweights
    report.append({'model':name,'seed':seed,'date':d,'future_labels_and_execution_prices_changed':True,'future_condition_row_changed':True,'past_tensor_fixed':True,'current_account_fixed':'Actual firstR1 initial$1M cash, zero shares','max_sample_difference':error,'weights_unchanged':sameweights,'evaluator_read_attempts':0,'actual_new_origins':2,'loaded_files':sorted(set(loaded)),'scope':'Inference isolation with fixed past input, not full raw preprocessing regeneration'})
   finally:module.H=original_h
 write('causality_verification.json',report)
 # Independently check monthly release assumptions andtrain purge/scaler ranges.
 sys.path.insert(0,str(H/'deps'));g=pd.read_excel(H/'history/goyal.xlsx',sheet_name='Monthly');g=g[g.yyyymm.between(201601,202512)];available=(pd.to_datetime(g.yyyymm.astype(str),format='%Y%m')+pd.offsets.MonthEnd(0)+pd.Timedelta(days=45)).to_numpy(dtype='datetime64[ns]');cut=np.asarray(z['days'],dtype='datetime64[D]')-np.timedelta64(1,'D');idx=np.searchsorted(available,cut,side='right')-1;assert (available[idx]<=cut).all()
 fits={}
 for p in (H/'fits').glob('*/completed.json'):
  x=read(p);yr=int(p.parent.name[-4:]);assert x['scaler']['max_label_end']<=f'{yr}-12-31' and x['scaler']['feature_fit_maxdate']<=f'{yr}-12-31';fits[p.parent.name]={k:x['scaler'][k] for k in ['max_label_end','feature_fit_maxdate','train_rows']}
 write('availability_and_purge_verification.json',{'macro_delay_days':45,'available_before_previous_day':True,'not_point_in_time_certification':True,'fits':fits,'previous_complete_observation_policy':True,'core_source_review':'reviews/review_scope.json'})

def plots():
 import os;os.environ['MPLCONFIGDIR']=str(H/'runtime/matplotlib')
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 (H/'plots').mkdir(exist_ok=True)
 for year in [2024,2025]:
  for window in ['annual','01','04','07','10']:
   fig,ax=plt.subplots(figsize=(11,5))
   for p in sorted((H/'accounts').glob(f'*{year}_{window}/marks.json')):
    if p.parent.name.startswith('S_GOP'):continue
    mm=read(p);points={x['time']:x['nav'] for x in mm};ts=sorted(points);ax.plot(pd.to_datetime(ts),np.array([points[t] for t in ts])/1e6,label=p.parent.name.replace('_'+str(year)+'_'+window,''),linewidth=1)
   ax.set_title(f'{year} {window}: NAV / initial; 0.1% fee; historical bar proxy, close timestamp assumption');ax.set_ylabel('NAV / $1M');ax.legend(fontsize=7,ncol=3);fig.autofmt_xdate();fig.tight_layout();fig.savefig(H/'plots'/f'nav_{year}_{window}.png',dpi=150);plt.close(fig)
 for p in (H/'fits').glob('*/training_log.json'):
  log=read(p);fig,ax=plt.subplots(figsize=(8,4));ax.plot([x['step'] for x in log],[x['noise_mse'] for x in log],label='noise MSE');ax.plot([x['step'] for x in log],[x['total_loss'] for x in log],label='total loss');ax.set_title(p.parent.name);ax.set_xlabel('updates');ax.legend();fig.tight_layout();fig.savefig(H/'plots'/(p.parent.name+'_loss.png'),dpi=130);plt.close(fig)

def time_accounting():
 """Conservative wall-plus-stages accounting, reservations are not actual use."""
 import datetime
 from common import now
 ledger=read(H/'budget_ledger.json');contract=read(H/'budget_contract.json')
 wall=(now()-datetime.datetime.fromisoformat(contract['started_utc'])).total_seconds()
 stages={}
 for e in ledger['events']:
  if 'seconds' in e:stages[e['kind']]=stages.get(e['kind'],0)+e['seconds']
 failures=read(H/'study_failures.json') if (H/'study_failures.json').exists() else []
 attempts=[e for e in ledger['events'] if e.get('kind')=='accounts' and e.get('identity')=='S_20261004_2024_annual']
 rounding=read(H/'verification/S_weight_roundoff_recovery.json')
 failure=next(e for e in failures if e['kind']=='account' and e['identity']=='S_20261004_2024_annual')
 measured_window=(datetime.datetime.fromisoformat(failure['utc'])-datetime.datetime.fromisoformat(attempts[0]['utc'])).total_seconds()
 out={'utc':now().isoformat(),'wall_elapsed_seconds':wall,'charged_stage_seconds_by_kind':stages,'stage_seconds_sum':sum(stages.values()),'current_conservative_charge_seconds':wall+sum(stages.values()),'limit_seconds':contract['limits']['active_seconds'],'stored_actual_active_seconds_last_count_event':ledger['actual']['active_seconds'],'counts':{k:v for k,v in ledger['actual'].items() if k!='active_seconds'},'unconsumed_reservations_not_actual_use':ledger['reserved_ids'],'policy':'Wall elapsed plus explicitly recorded stage durations deliberately double-counts time inside these stages; this is a conservative ceiling, not measured compute hours. Calendar wall includes idle/connection gaps. Reservations are protected future capacity and are not charged actual counts. Live fit check adds its current elapsed before its duration is sealed. Failed attempts remain counted, no refunds.','failed_S_account_measured_timestamp_window_seconds':measured_window,'failed_S_account_charged_conservative_seconds':rounding['failed_time_conservative_charged_seconds'],'failed_S_account_additional_conservative_overestimate_seconds':rounding['failed_time_conservative_charged_seconds']-measured_window,'failed_S_account_time_note':'Original recovery charged preceding D account completion through S failure, which also includes separately charged S fit/inference. Retained as disclosed conservative overestimate, no refund. Account start from original budget use event is available for actual measured window.'}
 write('verification/time_accounting.json',out);return out

def development_review(year):
 """No new training, sampling, portfolio runs or model-selection search."""
 import torch
 from models import STABLE
 from predict import conditions
 from common import now
 started=__import__('time').monotonic();torch.set_num_threads(1)
 z=np.load(H/'features.npz');ids=np.flatnonzero(np.char.startswith(z['days'],str(year)))
 core=[]
 for seed in SEEDS:
  cp=H/'fits'/f'S_{seed}_train{year-1}'/'checkpoint.pt'
  if not cp.exists():continue
  state=torch.load(cp,map_location='cpu',weights_only=False);net=STABLE();net.load_state_dict(state['model']);net.eval()
  assert all(torch.isfinite(v).all() for v in net.state_dict().values())
  c=conditions(z,state['scale'],'S');macro=torch.tensor(c[0][ids],dtype=torch.float32);corp=torch.tensor(c[1][ids],dtype=torch.float32)
  with torch.no_grad():
   full,shared,g=net.context(macro,corp)
   assert torch.equal(full[:,:,:16],shared[:,:,:16]) and torch.count_nonzero(shared[:,:,16:])==0
   assert g.min()>=0 and g.max()<=2
   # Independent expression check of the same fitted U-Net's two evaluations.
   rng=np.random.default_rng(seed);x=torch.tensor(rng.standard_normal((2,20,30)),dtype=torch.float32);t=torch.tensor([0,199]);f,sh,gg=net.context(macro[:2],corp[:2])
   xx=x.permute(0,2,1).reshape(60,20);tt=t[:,None].expand(2,30).reshape(-1)
   base=net.unet(xx,tt,sh.reshape(60,32));complete=net.unet(xx,tt,f.reshape(60,32))
   expected=(base+gg.reshape(60,1)*(complete-base)).reshape(2,30,20).permute(0,2,1)
   actual,_=net(x,t,context=(f,sh,gg));err=float(torch.max(torch.abs(actual-expected)))
   at0,_=net(x,t,context=(f,sh,torch.zeros_like(gg)));at1,_=net(x,t,context=(f,sh,torch.ones_like(gg)))
   e0=float(torch.max(torch.abs(at0-base.reshape(2,30,20).permute(0,2,1))));e1=float(torch.max(torch.abs(at1-complete.reshape(2,30,20).permute(0,2,1))))
   assert max(err,e0,e1)<1e-5
   core.append({'seed':seed,'checkpoint_sha256':sha(cp),'finite_weights':True,'unet_input_output_shape':[2,20,30],'temporal_resolutions':[20,10,20],'same_unet_shared_and_full':True,'macro_padding_zero_verified':True,'gate_formula':'2*sigmoid(linear(full_condition))','gate_range':[float(g.min()),float(g.max())],'gate_mean':float(g.mean()),'gate_standard_deviation':float(g.std()),'guidance_formula_max_error':err,'gate_zero_macro_only_max_error':e0,'gate_one_full_only_max_error':e1,'tolerance':1e-5,'new_fit':0,'new_forecast_origin':0})
 financial=[]
 for n in ['D','S']:
  for seed in SEEDS:
   tags={k:f'{n}_{seed}_{year}_{k}' for k in ['annual','cost0','matched']}
   if n=='S':tags['common_firststep_GOP']=f'S_GOP_{seed}_{year}_annual'
   values={k:read(H/'accounts'/tag/'summary.json') for k,tag in tags.items() if (H/'accounts'/tag/'sealed.json').exists()}
   if 'annual' not in values:continue
   native=values['annual'];rr=read(H/'accounts'/tags['annual']/'rounds.json');r1=[r for r in rr if r['round_id'].endswith('-r1')]
   v={'model':n,'seed':seed,'accounts':values,'annual_CR':native['CR'],'annual_fees':native['fees'],'round_average_turnover':native['turnover'],'r1_mean_gross_over_pre_nav':float(np.mean([r['gross']/r['pre_nav'] for r in r1])),'r1_target_days':sum(r['target_weights'] is not None for r in r1),'r1_HOLD_days':sum(r['target_weights'] is None for r in r1),'sum_gross':sum(r['gross'] for r in rr),'fee_gross_ratio':native['fees']/sum(r['gross'] for r in rr) if sum(r['gross'] for r in rr) else 0,'cash_exposure_note':'Native S daily BL equality simplex fully invests for positive posterior opportunities; negative opportunity cash branch is permitted. Intraday HOLD is actual shares.'}
   if 'cost0' in values:
    v['cost0_minus_native_CR_same_frozen_targets']=values['cost0']['CR']-native['CR']
    source=read(H/'accounts'/tags['annual']/'target_path.json');control=read(H/'accounts'/tags['cost0']/'target_path.json')
    assert set(source)==set(control)
    assert all((source[d] is None)==(control[d] is None) for d in source)
    md=max([float(np.max(np.abs(np.asarray(source[d])-np.asarray(control[d])))) for d in source if source[d] is not None]+[0.])
    assert md<=1.1e-10
    v['frozen_target_postvalidation_max_abs_difference']=md
    v['frozen_target_postvalidation_note']='Same saved target path supplied, same None/HOLD dates. Repeated decimal-floor validation can remove a 1e-12 quantum; disclosed numerical difference, no policy reoptimization.'
   if 'matched' in values:v['native_minus_exposure_matched_CR']=native['CR']-values['matched']['CR']
   financial.append(v)
 out={'utc':now().isoformat(),'year':year,'core_runtime_probes':core,'paper_scope':'Equation-based STABLE core, not author-checkpoint or exact author architecture reproduction. Original paper gives convolutional U-Net and shared/full MLG but omits layer dimensions, padding/injection, exact Kalman Q/R/init and schedule. 32/64 channels, 20->10->20, zero corporate padding, sigmoid bounded gate, random-walk filter Q1e-5/R.01/P0.1, linear T200/DDIM30 are registered choices. Original text MSE vs vector norm reduction ambiguity remains, not a confirmed bug.','Kalman_scope':'prepare_data.py recursive filter only, beta from contemporaneous log-close return and macro through prior completed day; no backward smoother. SPY/UUP/GLD proxies, VIX and lag45day monthly Goyal term spread replace paper inputs. Latest revised macro/FF vintages remain noncertified PIT; no unsupported availability certification.','joint_scope':'Per-stock conditional product noise with shared parameters/macros; synchronized scenario indices do not establish learned multivariate residual coupling. BL prior historical covariance supplies another correlation source.','financial':financial,'selected_diagnostic_hypothesis':'Quantify native daily S BL turnover/cost drag with fixed-target cost0 and target-exposure matched EW; use first-step common GOP as a distinct horizon/allocator control. These are already registered controls, not new tuning.','changes_chosen':'D one registered information-time variant already consumed; ordinary S 1.9e-11 constraint roundoff fix only, preserving prior sealed targets. No additional scientific variant chosen.','unselected_hypotheses':[{'candidate':'D unit/inverse-normalization/noise/DDIM change','reason':'Existing source/oracle/checkpoint diagnosis did not establish a specific arithmetic or unit bug; physical invalid outputs remain disclosed. D science variant cap1 consumed; no hidden clipping/date dropping.'},{'candidate':'S transaction penalty/rebalance threshold/guidance or L2 reduction change','reason':'Costless native Sharpe objective and daily adaptation can explain turnover, but poor 2024 financial outcome alone does not establish a core implementation bug or justify post-result coefficient search. Author reduction/schedule unspecified. Keep original registered science and mandatory final4 fits/2workers protected.'},{'candidate':'Re-tune on 2025','reason':'Forbidden; source/config frozen before 2025 execution.'}], 'ensemble_rule':'Fixed50/50 if adapter has usable valid target outputs; either unavailable target -> whole ensemble HOLD. No profitability gate; numerical generative validity is separate.'}
 write(f'verification/development_core_cost_review_{year}.json',out)
 Budget().duration('verification_time',__import__('time').monotonic()-started,f'development_core_cost_review_{year}')
 time_accounting();return out
