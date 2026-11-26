"""Complete remaining fifteen cost accounts using exact prior forecasts and one sealed account; no model loads/reruns."""
import hashlib,importlib.metadata,json,sys,shutil
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1];CYCLE='010_fincast_cost_completion';REG=ROOT/'immutable_preregistrations'/f'{CYCLE}.json';reg=json.loads(REG.read_text())
for n,h in reg['dependencies'].items():assert hashlib.sha256((PROJECT/n).read_bytes()).hexdigest()==h,n
for n,v in reg['package_versions'].items():assert importlib.metadata.version(n)==v,n
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v4_20261003'))
import corrected_comparison as cc
from fincast_predictor_v2 import sha,save
from v5_guard_v4 import Budget
def payload(r,d):
 if d['weights'] is None:return None
 return {'weights':{s:float(w) for s,w in zip(r.symbols,d['weights'])}}
def schema(r,d):
 p=payload(r,d)
 if p is None:return
 w=np.array(list(p['weights'].values()));assert len(w)==30 and np.isfinite(w).all() and (w>=0).all() and (w<=.3).all() and w.sum()<=1+1e-12
 sys.path.insert(0,str(PROJECT/'vendor/starter-kit'))
 from kit.contracts import validate_payload
 sched=json.loads((PROJECT/'vendor/starter-kit/schedule.json').read_text())['rounds'][0]
 ephemeral={'submission_type':'decision','team_id':'DEMO_LOCAL_MOCK','team_token':'DEMO_LOCAL_MOCK',
  'phase':sched['phase'],'round_id':sched['id'],**p}
 validate_payload(ephemeral,'decision.json',allow_placeholders=True,
  submitted_at=(pd.Timestamp(sched['deadline'])-pd.Timedelta(minutes=1)).isoformat())

def main():
 assert sha(Path(__file__))==reg['driver_sha256'];out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('existing recovery, no automatic replay')
 out.mkdir();g=Budget(CYCLE,reg['limits'])
 with g.compute():
  prior=PROJECT/reg['prior_cycle'];manifest=json.loads((PROJECT/reg['prior_manifest']).read_text());assert sha(PROJECT/reg['prior_manifest'])==reg['prior_manifest_sha256'];assert all(sha(prior/n)==h for n,h in manifest['files'].items());assert json.loads((prior/'annual_screen.json').read_text())['status']=='PASS'
  cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21;assert sha(PROJECT/cfg['data_relative'])==reg['data_sha256'];r=cc.DailyReplay(cfg);ind=cc.Independent(cfg);blocks={b:r.daily_block(info) for b,info in cfg['development_blocks'].items()};forecasts={'FINCAST':{},'C0FALSE':{}};recorded=[];reused=[]
  metas=[json.loads(p.read_text()) for p in (prior/'cache').glob('*.json')]
  for b,info in blocks.items():
   for i,j in zip(info['indices'],info['next_endpoints']):
    expected=r.mapping(i,j,140);_,_,h,reason=r.window(i,140);assert reason=='VALID';inputs=np.stack([r.values[h,t][:,[0,3]].T.copy() for t in range(30)]);inputsha=hashlib.sha256(inputs.tobytes()+r.labels[h].asi8.tobytes()).hexdigest()
    for name in forecasts:
     found=[m for m in metas if m['identity']['mapping']==expected and ((m['identity'].get('predictor_source_sha256')==reg['predictor_sha256']) if name=='FINCAST' else m['identity'].get('cross_learning') is False)]
     assert len(found)==1,(name,i);m=found[0];assert m['identity']['input_sha256']==inputsha
     if name=='FINCAST':assert m['identity']['weight_sha256']==reg['weight_sha256'];forecasts[name][i]={'prediction_return':m['return_center'],'identity':m['identity']}
     else:forecasts[name][i]=m['payload']
   for name in ['B0','B1']:
    p=PROJECT/reg['legacy_reference_root']/'runs'/f'{name}_{b}'/'attempt1';assert sha(p/'completion.json')==reg['legacy_reference_seals'][f'{name}_{b}'];seal=json.loads((p/'completion.json').read_text());assert all(sha(p/n)==h for n,h in seal['files'].items());ds=json.loads((p/'decisions.json').read_text());assert len(ds)==15
    for d,i,j in zip(ds,info['indices'],info['next_endpoints']):
     _,_,h,reason=r.window(i,140);assert reason=='VALID';assert d['input_sha256']==hashlib.sha256(r.values[h].tobytes()+r.labels[h].asi8.tobytes()).hexdigest();assert d['forecast_endpoint']==r.mapping(i,j,140)['endpoint_time'] and d['decision_at']==r.window(i,140)[0].isoformat()
    recorded.append(json.loads((p/'summary.json').read_text()));reused.append({'model_id':name,'block':b,'source':str(p.relative_to(PROJECT)),'new_account':False})
  save(out/'prior_result_reuse.json',{'manifest_sha256':reg['prior_manifest_sha256'],'forecast_reused':'all120windowforecast queries from318previouslychargedcalls; no model load/inference','orphan_account_reused':'FINCAST2024_01 prior peraccountseal+Independentverify+fixedpureallocatorassert, no simulationcall','failed_prior_reservation_not_refunded':True,'new_accounts':15,'B0_B1_reuse':reused})
  original_decision=cc.decision;source={}
  def policy(replay,i,name,shares,cash,mu=None,entered=False):
   if name not in ['B_VOL','B_MATCH']:
    d=original_decision(replay,i,name,shares,cash,mu,entered)
   else:
    d=original_decision(replay,i,'B0',shares,cash,None,entered);_,_,h,_=replay.window(i,140)
    if name=='B_VOL':
     closes=replay.values[h[-36:],:,3];vol=(closes[1:]/closes[:-1]-1).std(axis=0,ddof=1)
     inv=1/np.maximum(vol,1e-8);weights=np.floor(np.minimum(inv/inv.sum(),.3)*1e12)/1e12;d['control_rule']='inversevol35pastreturns dailyR1fullbudget,12decimalfloor'
    else:
     s=source[i];budget=float(sum(s['weights'])) if s['weights'] is not None else float(sum(s['current_weights']))
     weights=np.full(30,np.floor(budget/30*1e12)/1e12);d['source_ex_ante_budget']=budget;d['control_rule']='candidateplannedTARGETbudget orHOLDpastquoteexposure; ownaccount/fees; neverfutureNAV;12decimalfloor'
    d.update(action='TARGET_WEIGHTS',weights=weights.tolist(),estimated_cost=.001*float(abs(weights-np.array(d['current_weights'])).sum()))
   if d['action']=='TARGET':d['action']='TARGET_WEIGHTS'
   schema(replay,d);return d
  cc.decision=policy
  try:
   for b,info in blocks.items():
    for name in ['FINCAST','C0FALSE','B_VOL','B_MATCH']:
     run=out/'runs'/f'{name}_{b}'/'attempt1';recovered=(name=='FINCAST' and b=='2024_01')
     if recovered:
      previous=prior/'runs'/f'{name}_{b}'/'attempt1';sealed=json.loads((previous/'completion.json').read_text());assert all(sha(previous/n)==h for n,h in sealed['files'].items());run.mkdir(parents=True)
      for f in previous.iterdir():shutil.copyfile(f,run/f.name)
      # Pure deterministic verification of existing fills, not a new simulation/financial engine.
      cc.verify(r,ind,run,info);summary=json.loads((run/'summary.json').read_text());key=None
     else:key=g.reserve('account',f'account_{name}_{b}')
     try:
      if not recovered:summary=cc.simulate(r,ind,name,b,info,forecasts,run,g)
      ds=json.loads((run/'decisions.json').read_text())
      if name=='FINCAST':source={d['index']:d for d in ds}
      if name in forecasts:
       for dd in ds:
        expected=cc.allocation(forecasts[name][dd['index']]['prediction_return'],np.array(dd['current_weights'],dtype=float))
        assert dd['weights']==expected['weights'] and dd['estimated_benefit']==expected['estimated_benefit']
      if name=='B_MATCH':
       for dd in ds:assert abs(sum(dd['weights'])-dd['source_ex_ante_budget'])<=3.1e-11
      with (run/'numeric_targets.json').open('x') as f:json.dump([{'decision_at':x['decision_at'],'action':x['action'],**(payload(r,x) or {})} for x in ds],f,indent=2)
      save(run/'completion.json',{'status':'COMPLETED_VALIDATED','files':{p.name:sha(p) for p in run.iterdir() if p.is_file() and p.name!='completion.json'}})
      if key is not None:g.finish(key)
     except BaseException:
      if key is not None:g.finish(key,'FAILED')
      raise
     recorded.append(summary)
  finally:cc.decision=original_decision
  result=pd.DataFrame(recorded);result.to_csv(out/'model_comparison.csv',index=False)
  rank=result[['model_id','block']].copy()
  for metric,ascending in [('net_return',False),('sharpe',False),('mdd',True),('turnover',True)]:
   rank[metric+'_rank']=result.groupby('block')[metric].rank(method='average',ascending=ascending)
  rank['research_mean_four_metric_rank']=rank[[x+'_rank' for x in ['net_return','sharpe','mdd','turnover']]].mean(axis=1)
  rank.to_csv(out/'research_cohort_ranks_not_official.csv',index=False)
  result.assign(actual_fill_market_pnl_excluding_direct_fee_debits=result.final_nav-1e6+result.fee,
    direct_fee_debits=result.fee,net_pnl=result.final_nav-1e6,
    not_zero_fee_policy_counterfactual=True).to_csv(out/'cost_exposure_decomposition.csv',index=False)
  aggregated=result.groupby('model_id').agg(mean_net_return=('net_return','mean'),mean_sharpe=('sharpe','mean'),worst_mdd=('mdd','max'),mean_turnover=('turnover','mean'),mean_fee=('fee','mean'))
  aggregated.to_csv(out/'aggregate.csv');a=aggregated.loc['FINCAST'];m=aggregated.loc['B_MATCH'];c=aggregated.loc['C0FALSE']
  cand=result[result.model_id=='FINCAST'].set_index('block');control=result[result.model_id=='B_MATCH'].set_index('block');excess=cand.net_return-control.net_return
  checks={'mean_matched_exposure_excess_positive':float(excess.mean())>0,'improved_windows_3of4':int((excess>0).sum())>=3,
   'mean_sharpe_not_worse':a.mean_sharpe>=m.mean_sharpe-1e-10,'worst_mdd_excess_le0025':a.worst_mdd<=m.worst_mdd+.0025+1e-10,
   'turnover_not_worse_than_C0':a.mean_turnover<=c.mean_turnover+1e-10,'fee_not_worse_than_C0':a.mean_fee<=c.mean_fee+1e-8}
  daily_pairs=[]
  for b in blocks:
   pairs=[]
   for name in ['FINCAST','B_MATCH']:
    ds=json.loads((out/'runs'/f'{name}_{b}'/'attempt1/decisions.json').read_text())
    starts=np.array([d['nav_before'] for d in ds]);final=float(result[(result.model_id==name)&(result.block==b)].final_nav.iloc[0])
    pairs.append(np.r_[starts[1:],final]/starts-1)
   daily_pairs.append(np.stack(pairs,axis=1))
  rng=np.random.default_rng(20261004);boot=[]
  for _ in range(2000):
   values=[]
   for pairs in daily_pairs:
    ix=np.concatenate([(s+np.arange(3))%15 for s in rng.integers(0,15,5)])
    ret=np.prod(1+pairs[ix],axis=0)-1;values.append(ret[0]-ret[1])
   boot.append(float(np.mean(values)))
  save(out/'selection.json',{'checks':checks,'passed':all(checks.values()),'mean_matched_exposure_net_excess':float(excess.mean()),
   'improved_windows':int((excess>0).sum()),'paired_day_block3_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist(),
   'mean_of_four_reset_accounts_not_continuous_return':True,
   'candidate_promoted':False,'post_review_required':True,'next':'frozenconfirmation/policy onlyifpasses; otherwise STOP_FINCASTfamily; singleofficialarchitecturecorrection alreadyused; switchmethodology onlybynewreviewedpreregistration',
   'no2025_use':True,'hourly_proxy_not_official_execution':True})
  # Seal only after all per-account numeric targets and aggregate/selection have been written.
  save(out/'completion.json',{'status':'COMPLETED_VALIDATED_COST_COMPARISON','new_accounts':15,'recovered_previously_charged_accounts':1,'new_forecasts':0,'new_fits':0,
   'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})

if __name__=='__main__':main()
