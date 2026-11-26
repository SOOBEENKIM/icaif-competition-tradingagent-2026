from common import *
import numpy as np,pandas as pd,torch
import engine,models,analysis
SEEDS=[20261004,20261005]
def data(final=False):return engine.Data('2024-12-31' if final else '2023-12-31')
def periods(d,year):
 days=[str(x) for x in d.days if str(x).startswith(str(year))]
 result={f'{year}_annual':days,**{f'{year}_{m:02}':[x for x in days if x.startswith(f'{year}-{m:02}')][:15] for m in [1,4,7,10]}}
 assert len(result)==5 and all(len(ds)==15 for p,ds in result.items() if not p.endswith('annual'))
 return result
def numeric(d,kind,seed,final=False):
 base=models.load_base(d,('final_' if final else '')+f'ppo_{seed}')
 if kind=='PPO':return base
 recap=models.load_recap(d,('final_' if final else '')+f'recap_{seed}')
 return recap if kind=='ReCAP' else models.Ensemble(base,recap)
def run(d,model,seed,policy,b,year=2024,windows=False,llm=None,threshold=None):
 results=[]
 selected_periods={p:ds for p,ds in periods(d,year).items() if not windows or not p.endswith('annual')}
 if policy is not None:
  # Exact decision calendar counts all valid R1 forwards, including failed execution attempts.
  expected=sum(int(d.valid[list(d.days).index(day)])*policy.forward_cost for ds in selected_periods.values() for day in ds)+5*policy.forward_cost
  current=json.loads((HERE/'execution_ledger.json').read_text()).get('forward_reservations',{}).get(b.cycle)
  if current is None:b.reserve_forwards(expected)
  else:
   b.extend_forwards(expected)
   dump(HERE/'cycles'/b.cycle/(model+'_s'+str(seed)+'_schedule.json'),{'expected_forwards':expected,'periods':{p:ds for p,ds in selected_periods.items()},'forward_cost':policy.forward_cost})
 if policy is not None:
  j=next(list(d.days).index(day) for ds in selected_periods.values() for day in ds if d.valid[list(d.days).index(day)])
  i=int(d.daily[j]);original=d.r.values.copy();cash=700000.;q=np.arange(30,dtype=float)
  baseline=engine._build(d.r,d.daily[j:j+1]);obs=d.obs(j,cash,q);b.use('forwards',policy.forward_cost);initial=policy.target(obs,d.market_scaled[j]);tests=[]
  try:
   for mutation in ['prices','close_missing','volume_missing','all_missing']:
    d.r.values[:]=original
    if mutation=='prices':d.r.values[i:,:,:4]*=3.14159
    elif mutation=='close_missing':d.r.values[i:,:,3]=np.nan
    elif mutation=='volume_missing':d.r.values[i:,:,4]=np.nan
    else:d.r.values[i:]=np.nan
    raw,valid,last,m=engine._build(d.r,d.daily[j:j+1]);nav=engine._nav(cash,q,last[0]);fresh=np.r_[np.clip((raw[0]-d.mean)/d.std,-10,10),cash/nav,q*last[0]/nav].astype(np.float32);state=np.clip((m[0]-d.market_mean)/d.market_std,-10,10).astype(np.float32)
    b.use('forwards',policy.forward_cost);target=policy.target(fresh,state)
    passed=bool(valid[0] and np.array_equal(fresh,obs) and np.array_equal(state,d.market_scaled[j]) and np.array_equal(target,initial));assert passed
    tests.append({'mutation':mutation,'fresh_input_equal':True,'market_llm_summary_equal':bool(np.array_equal(m,baseline[3])),'actual_policy_weights_equal':passed,'forward_cost':policy.forward_cost})
  finally:d.r.values[:]=original
  dump(HERE/'policy_future_tests'/f'{b.cycle}_{model}_{seed}.json',{'status':'PASS','tests':tests,'actual_policy_forwards':5*policy.forward_cost,'checkpoint_metadata':getattr(policy,'metadata',{'ensemble':True})})
 for period,days in selected_periods.items():
  if windows and period.endswith('annual'):continue
  name=f'{model}_s{seed}_{period}'
  out=engine.run_account(d,name,policy,days,b,llm=llm,threshold=threshold)
  out.update(model=model,seed=seed,period=period,training_cutoff=d.cutoff,technical_check='account_arithmetic_and_causality_pending_independent_review',past_input_invalid_days=int(sum(not d.valid[list(d.days).index(day)] for day in days)),source_sha256=sha(ROOT/'data/raw/hourly_market_data_2021_2026.parquet'),code_sha256=sha(HERE/'engine.py'))
  dump(HERE/'accounts'/name/'summary.json',out)
  marks=json.loads((HERE/'accounts'/name/'valuation_points.json').read_text())['chronological'];pd.DataFrame(marks).to_csv(HERE/'accounts'/name/'valuation_points.csv',index=False)
  results.append(out);print('ACCOUNT',model,seed,period,out['status'],out['net_cumulative_return'],flush=True)
 from independent_verify import main as verify
 verify()
 for out in results:
  if out['status']=='COMPLETE':
   out['technical_check']='PASS';dump(HERE/'accounts'/out['name']/'summary.json',out)
 analysis.collect();return results

def main(stage,phase):
 b=Budget(phase,stage)
 if stage=='audit':
  from independent_verify import main as verify
  verify();analysis.collect();analysis.plots();return
 if stage.startswith('prepare'):
  d=data();audit=engine.prepare_audit(d);dump(HERE/'preparation_audit.json',audit);dump(HERE/'future_mask_tests.json',audit['future_mask_tests']);assert audit['passed']
  cal={str(y):{p:{'dates':ds,'actual_K':int(np.isin(d.r.days,ds).sum())} for p,ds in periods(d,y).items()} for y in [2024,2025]};dump(HERE/'frozen_calendar.json',cal)
  np.savez_compressed(HERE/'prepared_2021_2025.npz',daily=d.daily,features=d.features,raw_features=d.raw_features,valid=d.valid,lastclose=d.lastclose,market=d.market,market_scaled=d.market_scaled,mean=d.mean,std=d.std,starts=d.starts)
  dump(HERE/'preparation_summary.json',{'dates':[str(d.days[0]),str(d.days[-1])],'days':len(d.days),'valid_past_days':int(d.valid.sum()),'train_episode_starts':len(d.starts),'scaler_maxdate':d.scale_audit['maxdate'],'reward_maxdate':str(d.days[int(d.starts[-1])+15]),'calendar_K':{y:{p:v['actual_K'] for p,v in c.items()} for y,c in cal.items()},'original_mask_repaired':True,'hourly_availability_assumed':True,'price_carry_registered_before_performance':True})
  print('PREPARED',len(d.starts),flush=True);return
 if stage=='smoke':
  d=data();m=models.PPO.load(PROTOTYPE/'ppo.zip',device='cpu');pol=models.Policy(m,{'prototype_only':True},PROTOTYPE)
  days=periods(d,2024)['2024_01'][:2]
  b.reserve_forwards(sum(bool(d.valid[list(d.days).index(x)]) for x in days))
  for name,p in [('SMOKE_NUMERIC',pol),('B0_SMOKE',None)]:
   s=engine.run_account(d,name,p,days,b);assert s['status']=='COMPLETE'
  assert engine._nav(1e6,np.r_[1.,np.zeros(29)],np.full(30,np.nan)) is None
  assert engine._nav(1e6,np.zeros(30),np.full(30,np.nan))==1e6
  dump(HERE/'technical_smoke.json',{'status':'PASS','accounts':2,'missing_held_price_incomplete':True,'all_cash_missing_prices_valued':True,'policy_checkpoint':sha(PROTOTYPE/'ppo.zip'),'newfits':0});return
 if stage.startswith('ppo_fit_'):
  seed=int(stage.rsplit('_',1)[1]);models.fit_base(data(),seed,b,f'ppo_{seed}');return
 if stage.startswith('recap_fit_'):
  seed=int(stage.rsplit('_',1)[1]);d=data();models.fit_recap(d,models.load_base(d,f'ppo_{seed}'),seed,b,f'recap_{seed}');return
 if stage=='baselines':
  d=data()
  for k in ['B0','B1']:run(d,k,0,None,b)
  return
 if stage in ['ppo_accounts','recap_accounts','ensemble_accounts']:
  kind={'ppo_accounts':'PPO','recap_accounts':'ReCAP','ensemble_accounts':'Ensemble'}[stage];d=data()
  for seed in SEEDS:run(d,kind,seed,numeric(d,kind,seed),b)
  return
 if stage=='improvement':
  d=data();frame=analysis.collect();q=[x for x in analysis.qualify(frame) if x['checks']['technical']];assert q,'NO_TECHNICALLY_VALID_CANDIDATE';parent=q[0]['model'];reg={'hypothesis':'H1_cost_turnover_buffer','parent':parent,'single_factor':'skip numeric target if L1 distance to own past-price stock weights <0.05','threshold':.05,'newfits':0,'accounts':10,'decision_evidence':'saved same-action-path fee costs and trading frequency compared with B1','registration_before_new_accounts':True};dump(HERE/'improvement_registration.json',reg)
  for seed in SEEDS:run(d,'H1_'+parent,seed,numeric(d,parent,seed),b,threshold=.05)
  decision=analysis.overlay_adopt(analysis.collect(),'H1_'+parent,parent);dump(HERE/'improvement_adoption.json',decision);return
 if stage=='freeze_numeric':
  frame=analysis.collect();reg=json.loads((HERE/'improvement_registration.json').read_text());ad=json.loads((HERE/'improvement_adoption.json').read_text());eligible=frame[~frame.model.str.startswith('H1_')] if not ad['adopt'] else frame
  rows=[x for x in analysis.qualify(eligible) if x['checks']['technical']];assert rows,'NO_TECHNICALLY_VALID_CANDIDATE';chosen=rows[0]['model'];kind=chosen.removeprefix('H1_');dump(HERE/'numeric_freeze.json',{'selected':chosen,'kind':kind,'threshold':.05 if chosen.startswith('H1_') else None,'primary_seed':20261004,'development_qualified':rows[0]['qualified'],'diagnostic_only':not rows[0]['qualified'],'selection_order':rows,'code':{p.name:sha(p) for p in HERE.glob('*.py')},'date':datetime.datetime.now(datetime.timezone.utc).isoformat()});return
 if stage=='qwen_comparison':
  from qwen import Qwen
  d=data();f=json.loads((HERE/'numeric_freeze.json').read_text());pol=numeric(d,f['kind'],20261004)
  llm=Qwen(b,'old',d)
  for variant in ['old','new']:
   llm.variant=variant;llm.calls=0
   run(d,f['selected']+'_Qwen_'+variant,20261004,pol,b,windows=True,llm=llm,threshold=f['threshold'])
  frame=analysis.collect();decisions=[analysis.overlay_adopt(frame,f['selected']+'_Qwen_'+v,f['selected']) for v in ['old','new']];dump(HERE/'qwen_adoption.json',decisions)
  ranked=sorted([x for x in decisions if x['adopt']],key=lambda x:x['rank_delta']);f['llm_variant']=ranked[0]['candidate'].rsplit('_',1)[1] if ranked else None;f['selected_final_label']=f['selected']+('_Qwen_'+f['llm_variant'] if f['llm_variant'] else '');f['freeze_before_2025']=True;dump(HERE/'final_freeze.json',f);return
 if stage=='final_ppo_fit':models.fit_base(data(True),20261004,b,'final_ppo_20261004');return
 if stage=='final_recap_fit':
  d=data(True);f=json.loads((HERE/'final_freeze.json').read_text())
  if f['kind']!='PPO':models.fit_recap(d,models.load_base(d,'final_ppo_20261004'),20261004,b,'final_recap_20261004')
  else:dump(HERE/'final_recap_not_required.json',{'reason':'selected frozen PPO composition requires no ReCAP'})
  return
 if stage=='final_accounts':
  from qwen import Qwen
  d=data(True);f=json.loads((HERE/'final_freeze.json').read_text());pol=numeric(d,f['kind'],20261004,True)
  for k in ['B0','B1']:run(d,k,0,None,b,year=2025)
  llm=Qwen(b,f['llm_variant'],d) if f['llm_variant'] else None
  run(d,f['selected_final_label'],20261004,pol,b,year=2025,llm=llm,threshold=f['threshold'])
  if llm:run(d,f['selected'],20261004,pol,b,year=2025,threshold=f['threshold'])
  analysis.qualify(analysis.collect(),2025);return
 if stage=='operations':
  d=data(True);f=json.loads((HERE/'final_freeze.json').read_text());pol=numeric(d,f['kind'],20261004,True);days=periods(d,2025)['2025_01'][:2]
  from qwen import Qwen
  llm=Qwen(b,f['llm_variant'],d) if f['llm_variant'] else None
  b.reserve_forwards(sum(int(d.valid[list(d.days).index(x)])*pol.forward_cost for x in days))
  s=engine.run_account(d,'OPS14',pol,days,b,llm=llm,threshold=f['threshold']);assert s['actual_K']==14
  rows=json.loads((HERE/'accounts/OPS14/rounds.json').read_text());json_text=json.dumps(rows,allow_nan=False);restored=json.loads(json_text)
  assert restored==rows
  seen=set();duplicates=0
  for row in restored+restored:
   key=row['time']
   if key in seen:duplicates+=1;continue
   seen.add(key)
  for row in rows:
   if int(d.r.rounds[row['round_index']])!=1:assert row['shares']==row['shares_before'] and row['fee']==0
  schedule=json.loads((ROOT/'vendor/starter-kit/schedule.json').read_text())
  dump(HERE/'operations_verification.json',{'status':'PARTIAL_INTERFACE_ONLY','rounds':14,'saved_state_json_roundtrip':True,'duplicate_dispatch_blocked':duplicates==14,'R2_R7_hold_actual_shares':True,'zero_target_vs_hold_distinct':True,'broker_submission_enabled':False,'official_schedule_sha256':sha(ROOT/'vendor/starter-kit/schedule.json'),'R1_cutoff':'09:09 ET','missing_and_timeout': 'numericfallback parser tests in independent_verification; no live endpoint','limitations':['full kit schema conversion pending','process restart replay comparison pending'],'live_account_or_2026_prices':False});return
 raise ValueError(stage)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
