"""One frozen model comparison; exact cached predictions reused across cost controls."""
import copy,hashlib,importlib.metadata,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
CYCLE='009_fincast_full2024_cost_comparison'
REG=ROOT/'immutable_preregistrations'/f'{CYCLE}.json'
reg=json.loads(REG.read_text())
for name,value in reg['dependencies'].items():assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==value,name
for name,value in reg['package_versions'].items():assert importlib.metadata.version(name)==value,name
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v4_20261003'))
import corrected_comparison as cc
from chronos_diagnostic_v4 import Adapter as ChronosAdapter,tasks_for,digest
from fincast_predictor_v2 import Predictor,sha as streamsha
from v5_guard_v4 import Budget,save,sha

class Adapter:
 def __init__(self,path,reg,budget,out):
  assert streamsha(PROJECT/reg['weight_relative'])==reg['weight_sha256']
  self.fc=Predictor(reg,budget,out);self.control=None;self.path=path;self.reg=reg;self.budget=budget;self.out=out
 @property
 def latencies(self):return self.fc.latencies
 def predict(self,r,i,j,cross,key,allow_cache=True):
  if not cross:
   if self.control is None:self.control=ChronosAdapter(self.path,self.reg,self.budget,self.out)
   return self.control.predict(r,i,j,False,key,allow_cache=allow_cache)
  mu,identity=self.fc.predict(r,i,j,key,cache=allow_cache)
  return {'prediction_return':mu.tolist(),'cache_key':digest(identity),'identity':identity}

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
 assert sha(Path(__file__))==reg['driver_sha256']
 review=json.loads((ROOT/'reviews'/f'{CYCLE}.json').read_text())
 assert review['approved'] and review['registration_sha256']==sha(REG)
 out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('existing cycle: reconcile; no replay')
 out.mkdir(parents=True)
 for n in ['cache','probes','raw']:(out/n).mkdir()
 g=Budget(CYCLE,reg['limits'])
 with g.compute():
  cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21
  assert sha(PROJECT/cfg['data_relative'])==reg['data_sha256']
  r=cc.DailyReplay(cfg);ind=cc.Independent(cfg)
  calendar=json.loads((ROOT/'xnys_public_schedule_2021_2025.json').read_text());expected=[pd.Timestamp(s['date']+' '+label).tz_localize(cfg['research_timezone']) for s in calendar['sessions'] for label in cfg['core_labels'] if pd.Timestamp(s['date']+' '+label).tz_localize(cfg['research_timezone'])<pd.Timestamp(s['close_et'])];assert list(r.labels)==expected
  assert sha(PROJECT/reg['checkpoint_manifest'])==reg['checkpoint_manifest_sha256']
  mf=json.loads((PROJECT/reg['checkpoint_manifest']).read_text());path=PROJECT/reg['checkpoint_path'];assert all(sha(path/n)==h for n,h in mf['files'].items())
  assert all(sha(PROJECT/n)==h for n,h in reg['reused_family_preflight'].items())
  model=Adapter(path,reg,g,out);tasks,excluded=tasks_for(r,'2024-01-01','2024-12-31');annual={};rows=[]
  for pos,(i,j) in enumerate(tasks):
   g.time();p=model.predict(r,i,j,True,f'full2024_{pos}');annual[i]=p;mu=np.array(p['prediction_return']);truth=r.target(i,j)
   selected=sorted(range(30),key=lambda t:(-mu[t],r.symbols[t]))[:10]
   rows.append({'date':r.days[i],'origin':r.labels[i].isoformat(),'quarter':pd.Timestamp(r.days[i]).quarter,
    'endpoint_kind':'final_close' if isinstance(j,tuple) else 'next_open',
    'rank_ic':float(spearmanr(mu,truth).statistic),'selected_minus_ew':float(truth[selected].mean()-truth.mean()),
    'bias':float((mu-truth).mean()),'mae':float(abs(mu-truth).mean()),'cache_key':p['cache_key']})
  assert np.quantile(model.latencies,.95)<=120,'annual p95 latency target failed'
  df=pd.DataFrame(rows);df.to_csv(out/'full2024_diagnostics.csv',index=False)
  daily=df[df.endpoint_kind=='next_open'];season=daily.groupby('quarter')[['rank_ic','selected_minus_ew']].mean()
  season.to_csv(out/'seasonal_diagnostics.csv');passed=bool(daily.rank_ic.mean()>0 and daily.selected_minus_ew.mean()>0 and (season.selected_minus_ew>0).sum()>=3)
  annualscreen={'status':'PASS' if passed else 'FAIL','all_valid_origins':len(tasks),'date_exclusions':excluded,
   'mean_nextopen_rank_ic':float(daily.rank_ic.mean()),'mean_nextopen_selected_minus_ew':float(daily.selected_minus_ew.mean()),
   'positive_selection_quarters':int((season.selected_minus_ew>0).sum()),'final_close_separate':df[df.endpoint_kind=='final_close'].to_dict('records'),
   'not_blind':True,'source_pretraining_overlap':'unknown'}
  save(out/'annual_screen.json',annualscreen)
  if not passed:
   save(out/'completion.json',{'status':'COMPLETED_DIAGNOSTIC_FAILED_NO_ACCOUNTS','account_attempts':0,
    'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
   print(json.dumps({'annual_screen_pass':False,'new_accounts':0}));return
  blocks={b:r.daily_block(info) for b,info in cfg['development_blocks'].items()}
  forecasts={'FINCAST':{},'C0FALSE':{}};recorded=[];reused=[]
  for b,info in blocks.items():
   for pos,(i,j) in enumerate(zip(info['indices'],info['next_endpoints'])):
    forecasts['FINCAST'][i]=model.predict(r,i,j,True,f'block_true_{b}_{pos}')
    forecasts['C0FALSE'][i]=model.predict(r,i,j,False,f'block_false_{b}_{pos}')
   for name in ['B0','B1']:
    p=PROJECT/reg['legacy_reference_root']/'runs'/f'{name}_{b}'/'attempt1'
    assert sha(p/'completion.json')==reg['legacy_reference_seals'][f'{name}_{b}']
    seal=json.loads((p/'completion.json').read_text());assert all(sha(p/n)==h for n,h in seal['files'].items())
    ds=json.loads((p/'decisions.json').read_text());assert len(ds)==15
    for d,i,j in zip(ds,info['indices'],info['next_endpoints']):
     _,_,h,reason=r.window(i,140);assert reason=='VALID'
     assert d['input_sha256']==hashlib.sha256(r.values[h].tobytes()+r.labels[h].asi8.tobytes()).hexdigest()
     assert d['forecast_endpoint']==r.mapping(i,j,140)['endpoint_time'] and d['decision_at']==r.window(i,140)[0].isoformat()
    recorded.append(json.loads((p/'summary.json').read_text()));reused.append({'block':b,'model_id':name,'path':str(p.relative_to(PROJECT)),'seal_sha256':sha(p/'completion.json')})
  save(out/'legacy_reference_reuse.json',{'new_reference_accounts':0,'validated_refs':reused})
  # Fresh whole prediction→allocator→numeric schema mutation, with original scheduled calendar fixed.
  i,j=next(iter(zip(blocks['2024_01']['indices'],blocks['2024_01']['next_endpoints'])))
  base=forecasts['FINCAST'][i];q=np.zeros(30);cash=1e6;d=cc.decision(r,i,'FINCAST',q,cash,np.array(base['prediction_return']));schema(r,d);proof=[]
  _,k,_,_=r.window(i,140)
  for mode in ['nan','extreme']:
   changed=copy.copy(r);changed.values=r.values.copy();changed.values[k:]=np.nan if mode=='nan' else 1e9
   other=model.predict(changed,i,j,True,f'fresh_json_probe_{mode}',allow_cache=False)
   dd=cc.decision(changed,i,'FINCAST',q,cash,np.array(other['prediction_return']));schema(changed,dd)
   assert other==base and dd==d and payload(changed,dd)==payload(r,d);proof.append({'mutation':mode,'status':'PASS'})
  save(out/'fresh_model_policy_numeric_schema_causality.json',{'probes':proof,'availability':'modeledresearchclock'})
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
     key=g.reserve('account',f'account_{name}_{b}');run=out/'runs'/f'{name}_{b}'/'attempt1'
     try:
      summary=cc.simulate(r,ind,name,b,info,forecasts,run,g)
      ds=json.loads((run/'decisions.json').read_text())
      if name=='FINCAST':source={d['index']:d for d in ds}
      if name in forecasts:
       for dd in ds:
        expected=cc.allocation(forecasts[name][dd['index']]['prediction_return'],dd['current_weights'])
        assert dd['weights']==expected['weights'] and dd['estimated_benefit']==expected['estimated_benefit']
      if name=='B_MATCH':
       for dd in ds:assert abs(sum(dd['weights'])-dd['source_ex_ante_budget'])<=3.1e-11
      with (run/'numeric_targets.json').open('x') as f:json.dump([{'decision_at':x['decision_at'],'action':x['action'],**(payload(r,x) or {})} for x in ds],f,indent=2)
      save(run/'completion.json',{'status':'COMPLETED_VALIDATED','files':{p.name:sha(p) for p in run.iterdir() if p.is_file() and p.name!='completion.json'}})
      g.finish(key)
     except BaseException:g.finish(key,'FAILED');raise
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
  save(out/'completion.json',{'status':'COMPLETED_VALIDATED_COST_COMPARISON','new_accounts':16,'new_fits':0,
   'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
 print(json.dumps({'annual_screen_pass':True,'new_accounts':16,'portfolio_gate_pass':all(checks.values())}))
if __name__=='__main__':
 try:main()
 except BaseException as error:
  out=ROOT/'cycles'/CYCLE
  if out.exists():save(out/'failure.json',{'status':'FAILED_NOT_VALIDATED','type':type(error).__name__,'reason':str(error),'no_auto_replay':True})
  raise
