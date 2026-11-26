from pathlib import Path
import json,sys,shutil,importlib.util,datetime
import numpy as np
H=Path('/Users/soobeenkim/Projects/ICAIF2026/experiments/research_diffolio_stable_v1_20261005')
sys.path.insert(0,str(H))
from common import write,sha,now,Budget
archive=H/'versions/pre_weight_sum_roundoff';archive.mkdir(exist_ok=True)
for n in ['agent.py','study.py','finalize.py']:
 assert not (archive/n).exists();shutil.copy2(H/n,archive/n)
oldhash=sha(H/'agent.py')
s=(H/'agent.py').read_text();old=' return np.floor(np.clip(w,0,.3)*1e12)/1e12'
new=''' out=np.floor(np.clip(w,0,.3)*1e12)/1e12
 # Remove only the already accepted SLSQP roundoff excess, in decimal ticks.
 # This leaves every previously schema-valid target unchanged; material errors
 # still fail above. It never clips model samples or changes a financial gate.
 total=sum(out.tolist())
 if total>1+1e-14:
  k=int(np.argmax(out));ticks=int(np.ceil((total-1)*1e12))+1
  assert ticks<=102, 'Materialweightrepairforbidden'
  out[k]=max(0.,out[k]-ticks/1e12)
 assert sum(out.tolist())<=1+1e-14
 return out'''
assert s.count(old)==1
(H/'agent.py').write_text(s.replace(old,new))
def load(n,p):
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
oldagent=load('old_rounding_agent',archive/'agent.py');newagent=load('new_rounding_agent',H/'agent.py')
records={};checked=0
for p in sorted((H/'accounts').glob('*/sealed.json')):
 seal=json.loads(p.read_text());assert seal['identity']['agent']==oldhash
 assert all(sha(p.parent/n)==v for n,v in seal['artifact_hashes'].items())
 for w in json.loads((p.parent/'target_path.json').read_text()).values():
  if w is None:continue
  assert sum(w)<=1+1e-14
  assert np.array_equal(oldagent.constrained(w),newagent.constrained(w));checked+=1
 records[p.parent.name]={'seal_sha256':sha(p),'artifact_hashes_verified':True,'old_vs_new_constraint_equal_for_all_sealed_targets':True}
write('verification/agent_roundoff_cache_compatibility.json',{'passed':True,'old_agent_sha256':oldhash,'new_agent_sha256':sha(H/'agent.py'),'old_source':'versions/pre_weight_sum_roundoff/agent.py','targets_checked':checked,'accounts':records,'scope':'Only these exact pre-amendment seals. Original identities/seals unchanged. New targets use new agent hash. No forecast/fit compatibility exception.'})
# Register exact legacy seals rather than silently changing their identities.
p=H/'study.py';s=p.read_text();old="  for key,file in [('engine','engine.py'),('allocator','allocators.py'),('agent','agent.py'),('quotes','quotes.npz'),('features','features.npz')]:assert identity[key]==sha(H/file),'CACHE_CODE_OR_DATA_MISMATCH'"
new="""  for key,file in [('engine','engine.py'),('allocator','allocators.py'),('agent','agent.py'),('quotes','quotes.npz'),('features','features.npz')]:
   if identity[key]==sha(H/file):continue
   assert key=='agent','CACHE_CODE_OR_DATA_MISMATCH'
   compat=read(H/'verification/agent_roundoff_cache_compatibility.json')
   assert compat['passed'] and compat['old_agent_sha256']==identity[key] and compat['new_agent_sha256']==sha(H/file)
   assert compat['accounts'][tag]['seal_sha256']==sha(p/'sealed.json'),'EXACT_LEGACY_SEAL_REQUIRED'
   log_event('explicit_roundoff_compatible_account',tag=tag,compatibility_sha256=sha(H/'verification/agent_roundoff_cache_compatibility.json'))"""
assert s.count(old)==1;s=s.replace(old,new)
s=s.replace("'totalplannedfitattempts':10,","'failed_roundoff_account_attempts':1,'totalplannedaccountattempts_including_roundoff_failure':123,'totalplannedfitattempts':10,")
s=s.replace("FILES=['features_factor_asof.npz'","FILES=['verification/agent_roundoff_cache_compatibility.json','rounding_recovery.py','features_factor_asof.npz'")
p.write_text(s)
# Diagnose the single failed date with the existing forecast, no new origin.
from allocators import bl
z=np.load(H/'features.npz');d='2024-02-05';j=list(z['days']).index(d)
sample=np.load(H/'forecasts/S_20261004_train2023'/f'{d}.npz')['samples']
# allocators imported the amended agent; reproduce old function on raw solver
# output by temporarily substituting its validator.
import allocators
allocators.validate=oldagent.constrained
w,detail=allocators.bl(sample,z['history'][j]);oldw=oldagent.constrained(oldagent.constrained(w));fixed=newagent.constrained(w)
assert sum(oldw.tolist())>1+1e-14
assert sum(fixed.tolist())<=1+1e-14 and np.max(np.abs(fixed-w))<=1.02e-10
assert fixed.min()>=0 and fixed.max()<=.3
# Meaningful edge fixtures, no portfolio engine and no fit/origin counters.
for bad in [np.full(30,.1),np.r_[.30001,np.zeros(29)],np.r_[-.00001,np.zeros(29)],np.full(30,np.nan)]:
 try:newagent.constrained(bad)
 except ValueError:pass
 else:raise AssertionError('Materialinvalidaccepted')
for good in [np.zeros(30),np.full(30,1/30),np.r_[.3,.3,.3,.1,np.zeros(26)]]:
 assert np.array_equal(oldagent.constrained(good),newagent.constrained(good))
failed=H/'accounts/S_20261004_2024_annual';dest=archive/'failed_accounts/S_20261004_2024_annual_attempt1';dest.parent.mkdir(exist_ok=True)
assert failed.exists() and not (failed/'sealed.json').exists() and not dest.exists()
snapshot={str(p.relative_to(failed)):sha(p) for p in failed.rglob('*') if p.is_file()}
events=[json.loads(x) for x in (H/'study_events.jsonl').read_text().splitlines()]
start=next(e['utc'] for e in reversed(events) if e['kind']=='account_completed' and e['tag']=='D_20261005_2024_10')
# Exact account start is in status transitions only; use last preceding completed
# event through failure as a conservative upper bound including S fit/inference.
end=json.loads((H/'study_failures.json').read_text())[0]['utc']
seconds=(datetime.datetime.fromisoformat(end)-datetime.datetime.fromisoformat(start)).total_seconds()
Budget().duration('failed_account_time',seconds,'S_20261004_2024_annual_attempt1 conservative preceding completed account -> failure (includes alreadycharged S fit/inference)')
shutil.move(str(failed),str(dest));assert snapshot=={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()}
write('verification/S_weight_roundoff_recovery.json',{'utc':now().isoformat(),'failed_date':d,'raw_accepted_weight_sum':sum(w.tolist()),'failed_decision_sum':sum(oldw.tolist()),'fixed_weight_sum':sum(fixed.tolist()),'maximum_weight_change':float(np.max(np.abs(fixed-w))),'reason':'SLSQP equality excess 1.9e-11 survives decimal floor; input tolerance1e-10 differed from final1e-14 assertion','fix':'only accepted roundoff excess subtract from largest component in 1e-12 ticks; original material rejection retained','scientific_variant':False,'model_samples_loss_parameters_unchanged':True,'cached_forecast_sha256':sha(H/'forecasts/S_20261004_train2023'/f'{d}.npz'),'existing_sealed_targets_checked':checked,'existing_sealed_accounts':len(records),'old_failed_account':str(dest.relative_to(H)),'old_failed_artifact_hashes':snapshot,'failed_time_conservative_charged_seconds':seconds,'failed_attempt_refunded':False,'new_account_retry_will_count':True,'fit_and_forecast_rerun':False,'final_workers_remaining':2,'verification':'material violation fixtures reject; previously valid targets byte-equal; exact legacy seals whitelisted; independent final account audit and reviewer still required'})
shutil.copy2('/tmp/ds_rounding_recovery.py',H/'rounding_recovery.py')
# Ensure final independent packet includes actual old and amended sources.
p=H/'finalize.py';s=p.read_text();s=s.replace("'versions/pre_S_durability/train.py','finalize.py'","'versions/pre_S_durability/train.py','versions/pre_weight_sum_roundoff/agent.py','rounding_recovery.py','finalize.py'")
s=s.replace("'independent_account_audit':read(H/'independent_verification_report.json')","'weight_roundoff_recovery':read(H/'verification/S_weight_roundoff_recovery.json'),'agent_roundoff_legacy_compatibility':read(H/'verification/agent_roundoff_cache_compatibility.json'),'independent_account_audit':read(H/'independent_verification_report.json')")
p.write_text(s)
for n in ['agent.py','study.py','finalize.py','rounding_recovery.py']:compile((H/n).read_text(),str(H/n),'exec')
print(json.dumps({'diagnosis':'SLSQP floating equality excess','old_sum':sum(oldw.tolist()),'fixed_sum':sum(fixed.tolist()),'max_change':float(np.max(np.abs(fixed-w))),'exact_prior_seals':len(records),'targets_checked':checked,'failed_attempt_preserved':True,'budget_actual':json.loads((H/'budget_ledger.json').read_text())['actual']},ensure_ascii=False))
