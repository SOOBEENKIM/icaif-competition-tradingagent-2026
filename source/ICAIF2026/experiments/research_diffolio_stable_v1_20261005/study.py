"""Reproducible sequential study, not an orchestrator replacement. Never silently reruns artifacts."""
import os,sys,time,json,subprocess,traceback,datetime,fcntl
from pathlib import Path
import numpy as np,pandas as pd
from common import H,R,write,sha,now,Budget
from predict import predict
from engine import account
from agent import constrained
SEEDS=[20261004,20261005]
FILES=['verification/agent_roundoff_cache_compatibility.json','rounding_recovery.py','features_factor_asof.npz','factor_availability_map.npz','build_factor_asof.py','study.py','analysis_results.py','finalize.py','audit_all.py','independent_verification.py','independent_verification_corrected.py','models.py','train.py','predict.py','prepare_data.py','agent.py','engine.py','allocators.py','common.py','training_config.json','data_contract.json','prediction_and_execution_contract.json','features.npz','labels.npz','quotes.npz','evaluation_windows.json']
def read(p):return json.loads(Path(p).read_text())
def state(phase,**kwargs):
 write('status.json',{'phase':phase,'updated_utc':now().isoformat(),'driver_pid':os.getpid(),'actual':read(H/'budget_ledger.json')['actual'],'comparison_complete':False,**kwargs})
def log_event(kind,**kwargs):
 with (H/'study_events.jsonl').open('a') as f:f.write(json.dumps({'utc':now().isoformat(),'kind':kind,**kwargs},ensure_ascii=False)+'\n')
def fail(kind,identity,exc):
 p=H/'study_failures.json';a=read(p) if p.exists() else [];a.append({'kind':kind,'identity':identity,'error':repr(exc),'utc':now().isoformat(),'trace':traceback.format_exc()});write('study_failures.json',a);log_event('failure',stage=kind,identity=identity,error=repr(exc))
def wait_heavy_released():
 while True:
  with (H/'heavy.lock').open('a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(f,fcntl.LOCK_UN);return
   except BlockingIOError:Budget().check_time();time.sleep(.2)
def fit_once(name,seed,year):
 tag=f'{name}_{seed}_train{year}';p=H/'fits'/tag
 if (p/'completed.json').exists():
  c=read(p/'completed.json');assert sha(p/'checkpoint.pt')==c['checkpoint_sha256'];log_event('exact_fit_cache',tag=tag);wait_heavy_released();return True
 if (p/'failure.json').exists():log_event('preserved_fit_failure',tag=tag);return False
 state('FIT',current_fit=tag);log_event('fit_wait_or_start',tag=tag)
 if p.exists():
  if not (p/'started.json').exists():raise RuntimeError('Partialfit has no supervised PID '+tag)
  old=read(p/'started.json');pid=old['pid']
  while True:
   if (p/'completed.json').exists():wait_heavy_released();return True
   if (p/'failure.json').exists():return False
   try:os.kill(pid,0)
   except ProcessLookupError:raise RuntimeError('Fit process ended without seal '+tag)
   cmd=subprocess.check_output(['ps','-p',str(pid),'-o','command='],text=True).strip();assert 'train.py '+name+' '+str(seed)+' '+str(year) in cmd,'PID reused; refusing wait/kill'
   elapsed=(now()-datetime.datetime.fromisoformat(old['utc'])).total_seconds()
   if elapsed>=7200:
    os.kill(pid,15);write(f'fits/{tag}/watchdog_failure.json',{'error':'HARD_7200_SECONDS','utc':now().isoformat()});raise TimeoutError('Existingfit7200sec '+tag)
   Budget().check_time()
   if int(elapsed)%60<2:state('FIT',current_fit=tag,pid=pid,elapsed_seconds=elapsed,latest_log=read(p/'training_log.json')[-1] if (p/'training_log.json').exists() else None)
   time.sleep(2)
 else:
  with (H/(tag+'_stdout.log')).open('x') as out:
   child=subprocess.Popen([sys.executable,str(H/'train.py'),name,str(seed),str(year)],stdout=out,stderr=subprocess.STDOUT,cwd=R)
   begin=time.monotonic()
   while child.poll() is None:
    elapsed=time.monotonic()-begin
    if elapsed>=7200:
     child.terminate();child.wait(timeout=10);write(f'fits/{tag}/watchdog_failure.json',{'error':'HARD_7200_SECONDS','utc':now().isoformat()});return False
    Budget().check_time(extra_seconds=elapsed)
    if int(elapsed)%60<2:state('FIT',current_fit=tag,pid=child.pid,elapsed_seconds=elapsed,latest_log=read(p/'training_log.json')[-1] if (p/'training_log.json').exists() else None)
    time.sleep(2)
   code=child.returncode
  log_event('fit_ended',tag=tag,returncode=code)
  return code==0 and (p/'completed.json').exists()
def run_account(tag,days,**kwargs):
 p=H/'accounts'/tag
 if (p/'sealed.json').exists():
  seal=read(p/'sealed.json');assert all(sha(p/n)==v for n,v in seal['artifact_hashes'].items());identity=seal['identity']
  for key,file in [('engine','engine.py'),('allocator','allocators.py'),('agent','agent.py'),('quotes','quotes.npz'),('features','features.npz')]:
   if identity[key]==sha(H/file):continue
   assert key=='agent','CACHE_CODE_OR_DATA_MISMATCH'
   compat=read(H/'verification/agent_roundoff_cache_compatibility.json')
   assert compat['passed'] and compat['old_agent_sha256']==identity[key] and compat['new_agent_sha256']==sha(H/file)
   assert compat['accounts'][tag]['seal_sha256']==sha(p/'sealed.json'),'EXACT_LEGACY_SEAL_REQUIRED'
   log_event('explicit_roundoff_compatible_account',tag=tag,compatibility_sha256=sha(H/'verification/agent_roundoff_cache_compatibility.json'))
  assert identity['fee_ledger']==sha(R/'experiments/model_comparison_v1_20261003/ledger.py')
  assert identity['days']==list(days) and identity['model']==kwargs.get('model') and identity['fee']==kwargs.get('fee',.001) and identity['control']==kwargs.get('control'),'CACHE_POLICY_OR_CLOCK_MISMATCH'
  for kind in ['weights','samples']:
   hh=__import__('hashlib').sha256();v=kwargs.get(kind)
   for d in days:
    hh.update(d.encode());a=None if v is None else v[d];hh.update(b'NONE' if a is None else np.ascontiguousarray(a).tobytes())
   assert identity[kind+'_hash']==hh.hexdigest(),'CACHE_INPUT_MISMATCH'
  log_event('exact_account_cache',tag=tag);return read(p/'summary.json')
 if p.exists():raise RuntimeError('Partial/failing account preserved, explicit diagnosis needed '+tag)
 state('ACCOUNT',current_account=tag)
 try:r=account(tag,days,**kwargs);log_event('account_completed',tag=tag,summary=r);return r
 except Exception as exc:fail('account',tag,exc);raise

def forecasts(name,seed,year):
 state('INFERENCE',current_model=name,seed=seed,year=year);return predict(name,seed,year-1,year)
def year_basic(year,win):
 for k,days in win.items():
  if k.startswith(str(year)):
   for b in ['B0','B1','B2']:run_account(b+'_'+k,days,model=b)

def native_accounts(name,seed,year,samples,win):
 for k,days in win.items():
  if k.startswith(str(year)):run_account(f'{name}_{seed}_'+k,days,model=name,samples=samples)
def final_time_reservation():
 pending=[x for x in json.loads((H/'budget_ledger.json').read_text())['reserved_ids']['fits'] if x.endswith('train2024')]
 estimate=sum(7000 if x.startswith('D') else 2200 for x in pending)*2+2500
 # double-charge estimatedfit duration consistentwith conservative budgetwall+stage accounting.
 remaining=Budget().check_time()
 if remaining<estimate:raise TimeoutError('PROTECT_FINAL_FITS_2025_TIME '+str(estimate))
 write('final_time_reservation.json',{'estimated_remaining_final_stage_seconds':estimate,'verification7200_alreadyreserved':True,'available_beforeverification_seconds':remaining})
def controls(year,win):
 if year==2024:final_time_reservation()
 for n in ['D','S']:
  for seed in SEEDS:
   source=H/'accounts'/f'{n}_{seed}_{year}_annual'
   if not (source/'sealed.json').exists():continue
   path=read(source/'target_path.json');days=win[f'{year}_annual']
   run_account(f'{n}_{seed}_{year}_cost0',days,model=n,weights=path,fee=0)
   run_account(f'{n}_{seed}_{year}_matched',days,model=n,weights=path,control='matched')
   if n=='S':
    c=H/'forecasts'/f'S_{seed}_train{year-1}'
    ss={d:np.expm1(np.load(c/(d+'.npz'))['samples'][:,0]) for d in days}
    run_account(f'S_GOP_{seed}_{year}_annual',days,model='D',samples=ss)
def ensemble(year,win,enabled):
 if not enabled:return
 if year==2024:final_time_reservation()
 for seed in SEEDS:
  for k,days in win.items():
   if not k.startswith(str(year)):continue
   dp=read(H/'accounts'/f'D_{seed}_{k}/target_path.json');sp=read(H/'accounts'/f'S_{seed}_{k}/target_path.json')
   w={d:None if dp[d] is None or sp[d] is None else constrained(.5*np.asarray(dp[d])+.5*np.asarray(sp[d])).tolist() for d in days}
   run_account(f'E_{seed}_'+k,days,model='E',weights=w)

def function_valid():
 reasons=[]
 for n in ['D','S']:
  for seed in SEEDS:
   p=H/'fits'/f'{n}_{seed}_train2023/completed.json';a=H/'accounts'/f'{n}_{seed}_2024_annual/summary.json'
   if not p.exists() or not a.exists():reasons.append(f'{n}/{seed}: missing fit/account');continue
   fit=read(p);acc=read(a)
   if fit['parameter_change_l2']<=0 or acc['optimizer_fallback_days']>=252:reasons.append(f'{n}/{seed}: allfallback or zero parameterchange')
 return {'enabled':not reasons,'reasons':reasons,'profitability_gate':False,'weights':[.5,.5]}
def freeze(ensemble_choice):
 p=H/'freeze_manifest.json'
 hashes={n:sha(H/n) for n in FILES}
 if p.exists():assert read(p)['hashes']==hashes;return
 results={x.parent.name:sha(x) for x in (H/'accounts').glob('*2024*/summary.json')}
 write('freeze_manifest.json',{'utc':now().isoformat(),'hashes':hashes,'development_results_sha256':results,'selection':'Keep registered core/settings with oneD factoravailabilitycorrection selectedbefore2024 model performance, no additionalvariants. Comparison completion does not require profitability.','seeds':SEEDS,'target_year':2025,'final_training_labels':'2021–2024 fullycontained with1/20daypurge','ensemble':ensemble_choice,'prior2025research_exposure':True,'2025_not_unseen_holdout':True})

def operations(win,enabled):
 days=win['2024_annual'][:2];ops={}
 for name in ['D','S']+(['E'] if enabled else []):
  src=H/'accounts'/f'{name}_{SEEDS[0]}_2024_annual'
  if not (src/'sealed.json').exists():ops[name]={'status':'UNEXECUTED_MISSING_NATIVE_ACCOUNT'};continue
  path=read(src/'target_path.json');w={d:path[d] for d in days};tag='OPS_'+name+'_14round_restart';p=H/'accounts'/tag
  if not p.exists():
   first=account(tag,days,model=name,weights=w,stop_after=7);assert first['status']=='PARTIAL'
  if not (p/'sealed.json').exists():second=account(tag,days,model=name,weights=w,resume=True)
  rows=read(p/'rounds.json');assert len(rows)==14 and all(r['gross']==0 for r in rows if not r['round_id'].endswith('r1'))
  try:account(tag,days,model=name,weights=w)
  except FileExistsError:duplicate_rejected=True
  else:raise AssertionError('duplicate accepted')
  ref=read(src/'rounds.json')[:14]
  # Finalday endpoint differs by contract: compare transaction state, not annual nextdayendpoint.
  maxdiff=max(abs(float(a['cash'])-float(b['cash'])) for a,b in zip(rows,ref));qd=max(np.max(np.abs(np.asarray(a['shares'])-np.asarray(b['shares']))) for a,b in zip(rows,ref));assert maxdiff<1e-6 and qd<1e-6
  ops[name]={'rounds':14,'restart_at':7,'actual_account_attempts':2,'duplicate_rejected_before_new_attempt':duplicate_rejected,'max_cash_difference_vs_uninterrupted_native':maxdiff,'max_share_difference':float(qd),'schema_decisions':len(list((p/'decisions').glob('*.json'))),'fake_credentials_only':True,'actual_server_hold_unverified':True}
 write('operations_verification.json',ops)

def main():
 lock=(H/'study.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 win=read(H/'evaluation_windows.json')
 # Explicitly registered operation-only2daywindow; no alteration of financialwindows.
 if 'operations_2024_two_days' not in win:win['operations_2024_two_days']=win['2024_annual'][:2];write('evaluation_windows.json',win)
 write('execution_plan.json',{'mandatory_fits':8,'basic_accounts':70,'ensemble_accounts':20,'annual_cost_and_exposure_controls':16,'common_GOP_S_accounts':4,'restart_accounts_attempts':6,'estimated_total_accounts':122,'controlled_missing_price_fixture_accounts':3,'archived_baseline_account_attempts':3,'remaining_workers_for_final':2,'scientific_variants':{'D':1,'S':0},'failed_pre_correction_fit_attempts':1,'unsealed_interrupted_fit_attempts':1,'failed_roundoff_account_attempts':1,'totalplannedaccountattempts_including_roundoff_failure':123,'totalplannedfitattempts':10,'time_policy':'Finaltraining4+2025eval+verification reserved; no optional fits. Conservative wallplusstages charging. Eachfit supervised7200sec.', 'native_sequence':'D2seeds→S2seeds→2024controls/ensemble→freeze→4finalfits2025→verification→2finalreviews'})
 valid=[]
 try:
  for n in ['D','S']:
   for seed in SEEDS:
    if fit_once(n,seed,2023):
     ss=forecasts(n,seed,2024)
     if not valid:year_basic(2024,win)
     native_accounts(n,seed,2024,ss,win);valid.append((n,seed))
  choice=function_valid();write('ensemble_registration.json',choice)
  controls(2024,win);ensemble(2024,win,choice['enabled']);operations(win,choice['enabled'])
  from analysis_results import diagnostics,causality,summary_tables,plots
  diagnostics(2024);causality(2024);summary_tables();freeze(choice)
  year_basic(2025,win)
  for n in ['D','S']:
   for seed in SEEDS:
    assert all(sha(H/k)==v for k,v in read(H/'freeze_manifest.json')['hashes'].items()),'FROZEN_SOURCE_CHANGED'
    if fit_once(n,seed,2024):native_accounts(n,seed,2025,forecasts(n,seed,2025),win)
  controls(2025,win);ensemble(2025,win,choice['enabled']);diagnostics(2025);summary_tables();plots()
  from finalize import final_checks_and_reviews
  final_checks_and_reviews()
 except BaseException as exc:
  fail('study','driver',exc);state('PARTIAL_OR_BLOCKED',blocker=repr(exc),next='Inspect failure and preserved artifacts; do not restart completed/currentfits/accounts')
  raise
if __name__=='__main__':main()
