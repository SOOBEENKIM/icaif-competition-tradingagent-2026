"""Frozen FinCast complete diagnostic after three-cutoff preflight; no training/accounts."""
import json,hashlib,sys,shutil,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1];CYCLE='008_fincast_full2023_diagnostic'
reg=json.loads((ROOT/'immutable_preregistrations'/f'{CYCLE}.json').read_text())
for n,h in reg['dependencies'].items():assert hashlib.sha256((PROJECT/n).read_bytes()).hexdigest()==h,n
for n,v in reg['package_versions'].items():assert importlib.metadata.version(n)==v,n
actual_target={d.metadata['Name']:d.version for d in importlib.metadata.distributions(path=[str(PROJECT/reg['dependencies_target'])])};assert actual_target==reg['target_package_versions']
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v4_20261003'))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from corrected_comparison import DailyReplay
from chronos_diagnostic_v4 import tasks_for
from fincast_predictor_v2 import Predictor,sha,save
from v5_guard_v4 import Budget

def main():
 assert sha(Path(__file__))==reg['driver_sha256'];out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('existing cycle; no automatic replay')
 out.mkdir();[(out/n).mkdir() for n in ['cache','raw','probes']];g=Budget(CYCLE,reg['limits'])
 with g.compute():
  assert sha(PROJECT/reg['weight_relative'])==reg['weight_sha256'];prior=PROJECT/reg['preflight_cycle'];seal=json.loads((prior/'completion.json').read_text());assert sha(prior/'completion.json')==reg['preflight_seal_sha256'];assert all(sha(prior/n)==h for n,h in seal['files'].items());assert json.loads((prior/'preflight.json').read_text())['status']=='PASS'
  oldreg=json.loads((PROJECT/reg['preflight_registration']).read_text());assert sha(PROJECT/reg['preflight_registration'])==reg['preflight_registration_sha256']
  for name in ['predictor_sha256','weight_sha256','weight_revision','symbols','context','backend_context','horizon','batch_size','seed','device','dtype','num_experts','gating_top_n','target_package_versions']:assert oldreg[name]==reg[name],name
  for folder in ['cache','raw']:
   for p in (prior/folder).iterdir():shutil.copyfile(p,out/folder/p.name)
  cfg=json.loads((PROJECT/'experiments/continuous_research_v2_20261003/base_config.json').read_text());cfg['cutoff_before_open_minutes']=21;assert sha(PROJECT/cfg['data_relative'])==reg['data_sha256'];r=DailyReplay(cfg);calendar=json.loads((ROOT/'xnys_public_schedule_2021_2025.json').read_text());expected=[pd.Timestamp(s['date']+' '+label).tz_localize(cfg['research_timezone']) for s in calendar['sessions'] for label in cfg['core_labels'] if pd.Timestamp(s['date']+' '+label).tz_localize(cfg['research_timezone'])<pd.Timestamp(s['close_et'])];assert list(r.labels)==expected
  tasks,excluded=tasks_for(r,'2023-07-01','2023-12-31');assert len(tasks)==126;model=Predictor(reg,g,out);rows=[]
  for num,(i,j) in enumerate(tasks):
   g.time();mu,identity=model.predict(r,i,j,f'diagnostic_{num}');truth=r.target(i,j);pick=sorted(range(30),key=lambda k:(-mu[k],r.symbols[k]))[:10]
   rows.append({'date':r.days[i],'endpoint_kind':'final_close' if isinstance(j,tuple) else 'next_open','rank_ic':float(spearmanr(mu,truth).statistic),'selected_minus_ew':float(truth[pick].mean()-truth.mean()),'bias':float((mu-truth).mean()),'mae':float(abs(mu-truth).mean())})
  df=pd.DataFrame(rows);df.to_csv(out/'diagnostics.csv',index=False);d=df[df.endpoint_kind=='next_open'];reference=pd.read_csv(PROJECT/reg['C0_diagnostics']);reference=reference[reference.cross_learning==False][['date','endpoint_kind','rank_ic','selected_minus_ew']];comparison=df.merge(reference,on=['date','endpoint_kind'],suffixes=('_FinCast','_C0'),validate='one_to_one');assert len(comparison)==126;comparison.to_csv(out/'C0_comparison.csv',index=False)
  p=comparison[comparison.endpoint_kind=='next_open'];values=np.stack([p.rank_ic_FinCast,p.selected_minus_ew_FinCast,p.rank_ic_FinCast-p.rank_ic_C0,p.selected_minus_ew_FinCast-p.selected_minus_ew_C0],axis=1);rng=np.random.default_rng(20261004);boot=[]
  for _ in range(2000):
   starts=rng.integers(0,len(p),int(np.ceil(len(p)/3)));ix=np.concatenate([(s+np.arange(3))%len(p) for s in starts])[:len(p)];boot.append(values[ix].mean(0))
  labels=['IC','selection','IC_minus_C0','selection_minus_C0'];ci=dict(zip(labels,np.quantile(boot,[.025,.975],axis=0).T.tolist()));alpha=bool(d.rank_ic.mean()>0 and d.selected_minus_ew.mean()>0);better=bool((p.rank_ic_FinCast-p.rank_ic_C0).mean()>0 and (p.selected_minus_ew_FinCast-p.selected_minus_ew_C0).mean()>0)
  save(out/'screen.json',{'screen':'PASS' if alpha and better else 'FAIL','means':d.mean(numeric_only=True).to_dict(),'better_than_C0_both':better,'reference':'original ChronosFalse sealed126origins, no rerun','block3_day_CI95_2000':ci,'finalclose_separate':df[df.endpoint_kind=='final_close'].to_dict('records'),'excluded':excluded,'new_fresh_forecasts':len(model.latencies),'preflight_origins_reused':126-len(model.latencies),'p95_new_calls_seconds':float(np.quantile(model.latencies,.95)),'promoted':False,'not_blind':True,'no_further_family_tuning_if_failed':True,'next_if_pass':'postreview plusseparatefrozen full2024annual seasonalregistration beforecostaccounts'})
  assert np.quantile(model.latencies,.95)<=120
  save(out/'completion.json',{'status':'COMPLETED_DIAGNOSTIC_ONLY','files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='execution_ledger.json'}})
if __name__=='__main__':main()
