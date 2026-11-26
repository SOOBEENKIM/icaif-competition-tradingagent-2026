"""Three-cutoff registered resource/shape/causality preflight, no alpha selection."""
import copy,hashlib,json,sys,time,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1];CYCLE='007_fincast_threecutoff_preflight_v3'
reg=json.loads((ROOT/'immutable_preregistrations'/f'{CYCLE}.json').read_text())
for n,h in reg['dependencies'].items():
 assert hashlib.sha256((PROJECT/n).read_bytes()).hexdigest()==h,n
for n,v in reg['package_versions'].items():assert importlib.metadata.version(n)==v,n
actual_target={d.metadata['Name']:d.version for d in importlib.metadata.distributions(path=[str(PROJECT/reg['dependencies_target'])])}
assert actual_target==reg['target_package_versions']
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v4_20261003'))
import numpy as np
import pandas as pd
from corrected_comparison import DailyReplay
from chronos_diagnostic_v4 import tasks_for
from fincast_predictor_v2 import Predictor,sha,save
from v5_guard_v4 import Budget

def main():
 assert sha(Path(__file__))==reg['driver_sha256'];out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('existing preflight, no automatic rerun')
 out.mkdir();[(out/n).mkdir() for n in ['cache','raw','probes']];g=Budget(CYCLE,reg['limits'])
 with g.compute():
  assert sha(PROJECT/reg['weight_relative'])==reg['weight_sha256'];cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21;assert sha(PROJECT/cfg['data_relative'])==reg['data_sha256'];r=DailyReplay(cfg)
  calendar=json.loads((ROOT/'xnys_public_schedule_2021_2025.json').read_text());expected=[pd.Timestamp(s['date']+' '+label).tz_localize(cfg['research_timezone']) for s in calendar['sessions'] for label in cfg['core_labels'] if pd.Timestamp(s['date']+' '+label).tz_localize(cfg['research_timezone'])<pd.Timestamp(s['close_et'])];assert list(r.labels)==expected
  tasks,excluded=tasks_for(r,'2023-07-01','2023-12-31');assert len(tasks)==126;probes=[tasks[0],tasks[len(tasks)//2],tasks[-1]];model=Predictor(reg,g,out);append=DailyReplay({**cfg,'data_relative':reg['future_append_fixture']});rows=[]
  for num,(i,j) in enumerate(probes):
   g.time();base,identity=model.predict(r,i,j,f'base_{num}');_,k,_,_=r.window(i,140);rows.append({'date':r.days[i],'endpoint_kind':'final_close' if isinstance(j,tuple) else 'next_open','mapping':identity['mapping'],'base_latency':model.latencies[-1]})
   for mode in ['nan','extreme','append']:
    modified=copy.copy(r);modified.values=r.values.copy()
    if mode=='append':modified=append
    else:modified.values[k:]=np.nan if mode=='nan' else 1e9
    other,ii=model.predict(modified,i,j,f'probe_{num}_{mode}',cache=False);assert ii==identity and np.array_equal(base,other);rows[-1][mode]='PASS'
  i,j=probes[0];base,_=model.predict(r,i,j,'permutation_cached_base');perm=np.arange(29,-1,-1);modified=copy.copy(r);modified.values=r.values[:,perm].copy();modified.symbols=[r.symbols[k] for k in perm];other,_=model.predict(modified,i,j,'fresh_permutation',cache=False);assert np.array_equal(base,other[perm])
  p95=float(np.quantile(model.latencies,.95));status='PASS' if p95<=120 else 'DEFERRED_LATENCY';save(out/'preflight.json',{'status':status,'threecutoff':rows,'fresh_calls':len(model.latencies),'price_shape':[30,2,10,16],'p95_seconds':p95,'worst_seconds':max(model.latencies),'permutation':'PASS canonicalalignedexact','no_performance_screen_or_promotion':True,'new_fit':0,'new_account':0,'new_trading_API':0,'future_full_diagnostic_registration_required':True,'excluded_origins':excluded,'calendar_secondary_publicschedule_only':True})
  seal={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='execution_ledger.json'};save(out/'completion.json',{'status':'COMPLETED_PREFLIGHT_ONLY','files':seal})
if __name__=='__main__':main()
