from common import *
import argparse,math,csv,subprocess,traceback,signal,platform
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
import engine
import diffusion
SEEDS=[20261004,20261005]
def approved_code():
 review=read(HERE/'pre_review_approval.json')
 assert review['reviewers'] and all(x['decision']=='approve' and x['digest']==x['response_digest'] for x in review['reviewers']),'INDEPENDENT_REVIEW_NOT_APPROVED_OR_UNBOUND'
 for n,h in review['code'].items():assert sha(HERE/n)==h,'Reviewed code changed '+n
 return review
def calendar(d,year=2024):
 days=[str(x) for x in d.days if str(x).startswith(str(year))]
 return {f'{year}_annual':days,**{f'{year}_{m:02}':[x for x in days if x.startswith(f'{year}-{m:02}')][:15] for m in [1,4,7,10]}}
class PPOPolicy:
 forward_cost=1
 def __init__(self,model):self.model=model;self.trace=[]
 def target(self,obs,market_scaled):
  with torch.no_grad():a,_,_=self.model.policy(torch.tensor(obs).unsqueeze(0),deterministic=True)
  raw=engine.weights(a[0].numpy());target=diffusion.blend(obs[301:],raw)
  self.trace.append({'date':str(self.data.days[self.decision_j]) if hasattr(self,'data') else None,'raw_target':raw.tolist(),'past_account_weights':obs[301:].tolist(),'submitted_target':target.tolist()});return target
def ppo_model(arm,seed):
 folder=OLD/f'models/ppo_{seed}' if arm=='I0' else LOW/f'models/I1_{seed}'
 meta=read(folder/'metadata.json');assert sha(folder/'ppo.zip')==meta['checkpoint_sha256'];assert meta.get('lambda',.25)==.25
 return PPO.load(folder/'ppo.zip',device='cpu')
class ExposurePolicy:
 forward_cost=0
 def __init__(self,trace):self.targets={r['date']:sum(r['submitted_target']) for r in trace};self.trace=[]
 def target(self,obs,market_scaled):
  day=str(self.data.days[self.decision_j])
  if day not in self.targets:raise engine.PolicyHold('Parent optimizer HOLD')
  target=np.full(30,self.targets[day]/30);self.trace.append({'date':day,'submitted_target':target.tolist(),'exposure_source':'parent pre-execution target, not posttrade state'});return target
class EnsemblePolicy:
 forward_cost=1
 def __init__(self,ppo,dpolicy):self.ppo=ppo;self.dp=dpolicy;self.trace=[]
 def target(self,obs,market_scaled):
  self.dp.decision_j=self.decision_j
  self.dp.target(obs,market_scaled);draw=np.asarray(self.dp.trace[-1]['raw_target'])
  with torch.no_grad():a,_,_=self.ppo.policy(torch.tensor(obs).unsqueeze(0),deterministic=True)
  praw=engine.weights(a[0].numpy());raw=.5*(draw+praw);target=diffusion.blend(obs[301:],raw)
  self.trace.append({'date':str(self.data.days[self.decision_j]),'raw_target':raw.tolist(),'ppo_raw':praw.tolist(),'diffusion_raw':draw.tolist(),'past_account_weights':obs[301:].tolist(),'submitted_target':target.tolist()});return target
def account(d,arm,seed,period,days,policy,budget,name=None):
 name=name or f'{arm}_s{seed}_{period}';folder=HERE/'accounts'/name
 assert not folder.exists(),'No account blind replay '+name
 if policy is not None:policy.data=d
 summary=engine.run_account(d,name,policy,days,budget);assert summary['status']=='COMPLETE',summary
 summary.update(model=arm,seed=seed,period=period,fresh_account=True,cached_source=None)
 dump(folder/'summary.json',summary)
 if policy is not None and hasattr(policy,'trace'):dump(folder/'policy_trace.json',policy.trace)
 print('ACCOUNT',arm,seed,period,round(summary['net_cumulative_return']*100,5),flush=True);return summary
def cached_controls(d):
 assert sha(HERE/'engine.py')!=sha(OLD/'engine.py') # only causal context/HOLD bridge addition documented separately
 assert sha(LOW/'engine.py')==sha(OLD/'engine.py')
 proof=read(LOW/'verification.json');assert proof['status']=='PASS' and not proof['protected_source_changes']
 assert read(LOW/'state.json')['status']=='COMPLETE'
 expected=[]
 for arm,seeds in [('B0',[0]),('B1',[0]),('I0',SEEDS),('I1',SEEDS)]:
  base=OLD if arm in ['B0','B1'] else LOW
  for seed in seeds:
   for period,days in calendar(d).items():
    folder=base/f'accounts/{arm}_s{seed}_{period}';rows=read(folder/'rounds.json');s=read(folder/'summary.json')
    assert s['status']=='COMPLETE';assert [r['round_index'] for r in rows]==np.flatnonzero(np.isin(d.r.days,days)).tolist()
    assert all(r['llm'] is None for r in rows)
    if base==LOW:assert sha(folder/'rounds.json')==next(x['rounds_sha256'] for x in proof['account_proofs'] if x['account']==folder.name)
    s.update(model=arm,seed=seed,period=period,fresh_account=False,cached_source=str(folder),cached_ledger_sha256=sha(folder/'rounds.json'));expected.append(s)
 z=np.load(LOW/'prepared.npz')
 for key in ['features','lastclose','daily','days']:assert np.array_equal(getattr(d,key),z[key],equal_nan=key!='days'),'CACHED_INPUT '+key
 dump(HERE/'cache_reuse.json',{'status':'PASS','cached_accounts':len(expected),'I1_new_fits':0,'new_2025_baseline_accounts_required':True,'engine_bridge':'only policy.decision_j context and explicit PolicyHold; math, prices, clocks, metrics unchanged','source_contract_sha256':sha(LOW/'registration.json'),'old_engine_sha256':sha(OLD/'engine.py'),'new_engine_sha256':sha(HERE/'engine.py'),'checkpoints':{f'{arm}_{seed}':sha((OLD/f'models/ppo_{seed}' if arm=='I0' else LOW/f'models/I1_{seed}')/'ppo.zip') for arm in ['I0','I1'] for seed in SEEDS}})
 dump(HERE/'cached_controls.json',expected);return expected
def functional(d,budget,smoke=False):
 checks=[];original=d.r.values.copy();j=int(np.flatnonzero(d.valid & np.char.startswith(d.days,'2024'))[0]);q=np.ones(30)*5;cash=500000
 for seed in SEEDS:
  pred=diffusion.Predictor(d,seed,budget)
  for j in np.flatnonzero(d.valid & np.char.startswith(d.days,'2024'))[[0,100,200]]:
   j=int(j);base=pred.predict(j,cache=False);prior=diffusion.empirical(d,j,0);obs=d.obs(j,cash,q);raw,info=diffusion.allocate(base[:,0],prior,obs[301:]);assert raw is not None
   for mode in ['future_prices','future_all_nan']:
    d.r.values[:]=original;i=int(d.daily[j])
    if mode=='future_prices':d.r.values[i:,:,:4]*=7
    else:d.r.values[i:]=np.nan
    got=pred.predict(j,cache=False);past=diffusion.empirical(d,j,0);rebuilt=engine._build(d.r,d.daily[j:j+1]);pn=engine._nav(cash,q,rebuilt[2][0]);freshobs=np.r_[np.clip((rebuilt[0][0]-d.mean)/d.std,-10,10),cash/pn,q*rebuilt[2][0]/pn].astype('float32');gr,_=diffusion.allocate(got[:,0],past,freshobs[301:])
    assert np.array_equal(base,got) and np.array_equal(prior,past) and np.array_equal(obs,freshobs) and np.array_equal(raw,gr)
    checks.append({'seed':seed,'date':str(d.days[j]),'mode':mode,'reconstructed_input_and_prediction_equal':True});d.r.values[:]=original
 dump(HERE/'future_policy_tests.json',{'status':'PASS','checks':checks})
 if smoke:
  days=calendar(d)['2024_01'][:2];p=diffusion.Predictor(d,SEEDS[0],budget)
  account(d,'D0_SMOKE',SEEDS[0],'smoke',days,diffusion.DiffusionPolicy(d,p,days),budget)
  account(d,'EMP_SMOKE',0,'smoke',days,diffusion.DiffusionPolicy(d,None,days,True),budget)
def ranks(results,version='D0',year=2024,ensemble=False):
 rows=[];metrics={'net_cumulative_return':False,'sharpe_proxy':False,'maximum_drawdown_proxy':True,'average_turnover_proxy':True}
 for seed in SEEDS:
  periods=sorted(set(x['period'] for x in results if x['period'].startswith(str(year)) and 'smoke' not in x['period']))
  for period in periods:
   arms=['B0','B1','I0','I1',version]+(['ENSEMBLE'] if ensemble else [])
   panel=[]
   for arm in arms:
    hits=[x for x in results if x['model']==arm and x['period']==period and x['seed']==(0 if arm in ['B0','B1'] else seed)]
    if len(hits)!=1:break
    panel.append(hits[0])
   if len(panel)!=len(arms):continue
   frame=pd.DataFrame(panel)
   for key,asc in metrics.items():frame[key+'_rank']=frame[key].rank(method='average',ascending=asc)
   frame['OverallRankScore']=frame[[k+'_rank' for k in metrics]].mean(axis=1)
   frame['panel_seed']=seed;frame['panel']=f'{version}_'+('6_arm' if ensemble else '5_arm')
   frame=frame.sort_values(['OverallRankScore',*metrics],ascending=[True,*metrics.values()]);positions=[];previous=None
   for pos,(_,entry) in enumerate(frame.iterrows(),1):
    key=tuple(entry[k] for k in ['OverallRankScore',*metrics]);positions.append(positions[-1] if key==previous else pos);previous=key
   frame['final_sort_position']=positions;rows.extend(frame.to_dict('records'))
 return rows
def analyze(results):
 rr=ranks(results);pd.DataFrame(rr).to_csv(HERE/'rank_comparison.csv',index=False)
 short=[x for x in rr if x['period']!='2024_annual'];annual=[x for x in results if x['period']=='2024_annual'];arms=['B0','B1','I0','I1','D0'];aggregates={}
 for arm in arms:
  v=[x for x in short if x['model']==arm];a=[x for x in annual if x['model']==arm]
  aggregates[arm]={'mean_short_rank':float(np.mean([x['OverallRankScore'] for x in v])),'mean_short_CR':float(np.mean([x['net_cumulative_return'] for x in v])),'mean_short_Sharpe':float(np.mean([x['sharpe_proxy'] for x in v])),'mean_annual_CR':float(np.mean([x['net_cumulative_return'] for x in a])),'worst_short_CR':min(x['net_cumulative_return'] for x in v),'per_seed':{str(s):float(np.mean([x['OverallRankScore'] for x in v if x['panel_seed']==s])) for s in SEEDS}}
 def group(arm,period):return np.mean([x['OverallRankScore'] for x in short if x['model']==arm and x['period']==period])
 wins=sum(group('D0',p)<group('B1',p) for p in ['2024_01','2024_04','2024_07','2024_10'])
 rankgate=aggregates['D0']['mean_short_rank']<aggregates['B1']['mean_short_rank'] and aggregates['D0']['mean_short_rank']<aggregates['I1']['mean_short_rank'] and all(aggregates['D0']['per_seed'][str(s)]<aggregates['B1']['per_seed'][str(s)] for s in SEEDS) and wins>=3
 returngate=aggregates['D0']['mean_short_CR']>aggregates['B1']['mean_short_CR'] and aggregates['D0']['mean_annual_CR']>aggregates['B1']['mean_annual_CR']
 paired=[]
 for s in SEEDS:
  for p in calendar(engine.Data()).keys():
   get=lambda arm:next(x for x in results if x['model']==arm and x['seed']==s and x['period']==p)
   d=get('D0');ew=get('EW_D0');emp=get('EMP')
   paired.append({'seed':s,'period':p,'D_minus_EW_CR':d['net_cumulative_return']-ew['net_cumulative_return'],'D_minus_EMP_CR':d['net_cumulative_return']-emp['net_cumulative_return'],'D_fees':d['fees_usd'],'EW_fees':ew['fees_usd'],'EMP_fees':emp['fees_usd']})
 pd.DataFrame(paired).to_csv(HERE/'ablation.csv',index=False)
 functional=read(HERE/'future_policy_tests.json')['status']=='PASS' and read(HERE/'preflight_verification.json')['status']=='PASS' and read(HERE/'operations_verification.json')['status']=='PASS'
 incremental=bool(np.mean([x['D_minus_EMP_CR'] for x in paired if x['period']!='2024_annual'])>0 and np.mean([x['D_minus_EMP_CR'] for x in paired if x['period']=='2024_annual'])>0)
 decision={'aggregates':aggregates,'functional_provisional':bool(functional),'functional_final':'pending independent final calculator/review','rank_advantage':bool(rankgate),'cost_after_return_advantage':bool(returngate),'B1_better_windows_seed_mean':int(wins),'ensemble_eligible':bool(functional and (rankgate or returngate)),'qualified_2024_provisional':bool(functional and rankgate and returngate),'qualified_2024':False,'diffusion_incremental_return_vs_EMP':incremental,'D1_registration':'not triggered absent functional error or specific internal validation failure; no performance-driven threshold changes','2025_required_even_if_unqualified':True}
 dump(HERE/'development_decision.json',decision);return decision
def development(d,budget):
 results=read(HERE/'cached_controls.json')
 for seed in SEEDS:
  predictor=diffusion.Predictor(d,seed,budget)
  for period,days in calendar(d).items():
   dp=diffusion.DiffusionPolicy(d,predictor,days);r=account(d,'D0',seed,period,days,dp,budget);results.append(r)
   results.append(account(d,'EW_D0',seed,period,days,ExposurePolicy(dp.trace),budget))
   results.append(account(d,'EMP',seed,period,days,diffusion.DiffusionPolicy(d,None,days,True),budget))
  dump(HERE/f'prediction_usage_2024_{seed}.json',{'denoising_calls':predictor.denoising_calls,'generated_horizon_samples':predictor.generated_samples,'cache_reuse_across_annual_and_windows':True})
 dump(HERE/'results_2024.json',results);decision=analyze(results)
 if decision['ensemble_eligible']:
  for seed in SEEDS:
   pred=diffusion.Predictor(d,seed,budget);ppo=ppo_model('I1',seed)
   for period,days in calendar(d).items():results.append(account(d,'ENSEMBLE',seed,period,days,EnsemblePolicy(ppo,diffusion.DiffusionPolicy(d,pred,days)),budget))
  pd.DataFrame(ranks(results,ensemble=True)).to_csv(HERE/'ensemble_ranks.csv',index=False)
 else:dump(HERE/'ensemble_not_run.json',{'reason':'Neither preregistered rank advantage nor joint short/annual net return gate met','zero_ratio_search':True})
 dump(HERE/'results_2024.json',results)
 freeze={'utc':utc(),'candidate':'D0','both_seeds':SEEDS,'diagnostic_only':not decision['qualified_2024'],'code':{n:sha(HERE/n) for n in ['common.py','engine.py','diffusion.py','driver.py']},'models':{str(s):sha(HERE/f'models/D0_{s}/diffusion.pt') for s in SEEDS},'normalizer':sha(HERE/'prepared_diffusion.npz'),'sampling':'64 joint samples,20 DDIMsteps, deterministic seed/date','no_2025_retuning':True,'no_final_refit':True}
 dump(HERE/'freeze_2025.json',freeze)
 return results
def final(d,budget):
 freeze=read(HERE/'freeze_2025.json')
 for n,h in freeze['code'].items():assert sha(HERE/n)==h
 for seed,h in freeze['models'].items():assert sha(HERE/f'models/D0_{seed}/diffusion.pt')==h,'FROZEN_MODEL_CHANGED'
 assert sha(HERE/'prepared_diffusion.npz')==freeze['normalizer'],'FROZEN_NORMALIZER_CHANGED'
 period='2025_annual';days=calendar(d,2025)[period];results=[]
 for arm in ['B0','B1']:results.append(account(d,arm,0,period,days,None,budget))
 for seed in SEEDS:
  for arm in ['I0','I1']:results.append(account(d,arm,seed,period,days,PPOPolicy(ppo_model(arm,seed)),budget))
  pred=diffusion.Predictor(d,seed,budget);dp=diffusion.DiffusionPolicy(d,pred,days);results.append(account(d,'D0',seed,period,days,dp,budget))
  results.append(account(d,'EW_D0',seed,period,days,ExposurePolicy(dp.trace),budget));results.append(account(d,'EMP',seed,period,days,diffusion.DiffusionPolicy(d,None,days,True),budget))
  if read(HERE/'development_decision.json')['ensemble_eligible']:results.append(account(d,'ENSEMBLE',seed,period,days,EnsemblePolicy(ppo_model('I1',seed),diffusion.DiffusionPolicy(d,pred,days)),budget))
  dump(HERE/f'prediction_usage_2025_{seed}.json',{'denoising_calls':pred.denoising_calls,'generated_horizon_samples':pred.generated_samples})
 dump(HERE/'results_2025.json',results);pd.DataFrame(ranks(results,year=2025)).to_csv(HERE/'rank_comparison_2025.csv',index=False)
 if read(HERE/'development_decision.json')['ensemble_eligible']:pd.DataFrame(ranks(results,year=2025,ensemble=True)).to_csv(HERE/'ensemble_ranks_2025.csv',index=False)
def prepare(d):
 cached_controls(d);audit=engine.prepare_audit(d);assert audit['passed'];dump(HERE/'data_audit.json',audit)
 diffusion.prepare(d)
 dump(HERE/'environment.json',{'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'MPS_available':torch.backends.mps.is_available(),'CUDA_available':torch.cuda.is_available(),'selected_device':'cpu','threads':2,'isolated_code':True,'dependencies_reused':'existing model comparison venv + hash-preserved local prototype deps','data_source_sha256':sha(ROOT/'data/raw/hourly_market_data_2021_2026.parquet')})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage');args=ap.parse_args();stage=args.stage
 folder=HERE/'stages'/stage;assert not folder.exists(),'Completed or failed stage preserved: no replay';folder.mkdir(parents=True)
 start=time.monotonic();dump(folder/'start.json',{'utc':utc(),'stage':stage,'command':sys.argv})
 budget=Budget('final' if stage in ['final','verify'] else 'development');budget.sync()
 if stage!='prepare':approved_code()
 if stage.startswith('fit_') or stage=='development':
  assert read(HERE/'preflight_verification.json')['status']=='PASS','PREFLIGHT_GATE'
  assert read(HERE/'operations_verification.json')['status']=='PASS','OPERATIONS_GATE'
 if stage=='development':assert read(HERE/'future_policy_tests.json')['status']=='PASS','TRAINED_FUTURE_GATE'
 with (HERE/'heavy.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   def expired(*a):raise TimeoutError('Stage bounded timeout')
   signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,2700 if stage.startswith('fit') else 1800)
   d=engine.Data('2023-12-31')
   if stage=='prepare':prepare(d)
   elif stage.startswith('fit_'):diffusion.fit(int(stage.split('_')[-1]),budget)
   elif stage=='functional':
    assert read(HERE/'preflight_verification.json')['status']=='PASS'
    functional(d,budget,False)
   elif stage=='development':development(d,budget)
   elif stage=='final':final(d,budget)
   else:raise ValueError(stage)
   dump(folder/'completion.json',{'status':'COMPLETE','utc':utc(),'elapsed_seconds':time.monotonic()-start,'returncode':0})
  except BaseException as e:dump(folder/'failure.json',{'status':'FAILED_PRESERVED','utc':utc(),'elapsed_seconds':time.monotonic()-start,'error':repr(e),'traceback':traceback.format_exc()});raise
  finally:signal.setitimer(signal.ITIMER_REAL,0);budget.sync()
if __name__=='__main__':main()
