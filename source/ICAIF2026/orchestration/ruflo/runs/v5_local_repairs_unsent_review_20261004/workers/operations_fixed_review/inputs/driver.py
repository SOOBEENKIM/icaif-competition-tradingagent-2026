"""Registered two-engine accounting/restart fixture; not a live dry run or alpha test."""
import copy,hashlib,importlib.metadata,json,sys,time,math
from datetime import datetime,timedelta,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1];CYCLE='005_operations_14round_replay_v2'
REG=ROOT/'immutable_preregistrations'/f'{CYCLE}.json';reg=json.loads(REG.read_text())
for n,h in reg['dependencies'].items():assert hashlib.sha256((PROJECT/n).read_bytes()).hexdigest()==h,n
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(PROJECT/'experiments/continuous_research_v2_20261003'));sys.path.insert(0,str(PROJECT/'vendor/starter-kit'))
from v5_guard_v4 import Budget,save,sha
from operations_gate_v2 import Journal
import agent_v3 as agent
from ledger import rebalance
from kit.contracts import validate_payload
from jsonschema import Draft202012Validator

def fixture_snapshot(round,cash,q):
 asof=datetime.fromisoformat(round['deadline'])-timedelta(minutes=1);symbols=reg['symbols']
 # Fully synthetic prices/availability; no 2026 public feed claim.
 times=[];day=asof.astimezone(ZoneInfo('America/New_York')).date()-timedelta(days=1)
 while len(times)<140:
  if day.weekday()<5:
   times.extend(datetime(day.year,day.month,day.day,h,0,tzinfo=ZoneInfo('America/New_York')) for h in [16,15,14,13,12,11,10])
  day-=timedelta(days=1)
 times=sorted(times[:140]);bars=[]
 for k,t in enumerate(times):bars.append({'completed_at':t.isoformat(),'available_at':(t+timedelta(seconds=1)).isoformat(),'ticker_order':symbols,'close':[100+j+.02*k for j in range(30)]})
 s={'input_valid':True,'account_valid':True,'round_number':round['number'],'as_of':asof.isoformat(),'last_completed_at':bars[-1]['completed_at'],'last_available_at':bars[-1]['available_at'],'account_asof':(asof-timedelta(seconds=1)).isoformat(),'account_available_at':asof.isoformat(),'max_account_age_seconds':60.,'max_bar_age_seconds':345600.,'cash':float(cash),'shares':q.tolist(),'ticker_order':symbols,'bars':bars,'numeric_policy_sha256':agent.sha({'fixture':'fixedEWfloor12fullbudget_NotPerformanceCandidate'})}
 s['input_sha256']=agent.sha({'as_of':s['as_of'],'ticker_order':symbols,'bars':bars});assert agent.snapshot_valid(s);return s

def main():
 assert sha(Path(__file__))==reg['driver_sha256'];out=ROOT/'cycles'/CYCLE
 if out.exists():raise RuntimeError('existing cycle no replay')
 out.mkdir();g=Budget(CYCLE,reg['limits'])
 with g.compute():
  schema_json=json.loads((PROJECT/'vendor/starter-kit/schemas/decision.schema.json').read_text());Draft202012Validator.check_schema(schema_json);schema_validator=Draft202012Validator(schema_json)
  schedule=json.loads((PROJECT/'vendor/starter-kit/schedule.json').read_text());rounds=[x for x in schedule['rounds'] if x['phase']=='validation'];assert len(rounds)==14
  journal=Journal(out/'round_journal.json');cash=1e6;q=np.zeros(30);accountkey=g.reserve('account','fixture_engine_initial');rows=[];targets=[];gross_all=0.;fee_all=0.;resume_equal=False
  for index,round in enumerate(rounds):
   g.time()
   if index==7:
    save(out/'account_checkpoint.json',{'cash':cash,'shares':q.tolist(),'last_round':rounds[index-1]['id'],'gross':gross_all,'fees':fee_all})
    prior=copy.deepcopy(journal.data);before_restore={'cash':cash,'shares':q.tolist(),'last_round':rounds[index-1]['id'],'gross':gross_all,'fees':fee_all};g.finish(accountkey);accountkey=g.reserve('account','fixture_engine_restored_new_instance')
    loaded=json.loads((out/'account_checkpoint.json').read_text());assert loaded==before_restore,'cash/shares/gross/fees/last round restart mismatch';cash=loaded['cash'];q=np.array(loaded['shares']);journal=Journal(out/'round_journal.json');resume_equal=journal.data==prior
    assert resume_equal
   s=fixture_snapshot(round,cash,q);weights=[math.floor(1/30*1e12)/1e12]*30;record=journal.prepare(round,s,weights,True,s['as_of'],provider_error=True)
   prices=np.array([100+j+.1*index for j in range(30)],dtype=float);before=cash+float(q@prices);oldcash=cash;oldq=q.copy();gross=fee=0.
   if record['action']=='TARGET_WEIGHTS':
    payload={'submission_type':'decision','team_id':'DEMO_LOCAL_MOCK','team_token':'DEMO_LOCAL_MOCK','phase':round['phase'],'round_id':round['id'],'weights':dict(zip(reg['symbols'],record['weights']))}
    schema_validator.validate(payload)
    validate_payload(payload,'decision.json',allow_placeholders=True,submitted_at=s['as_of'])
    targets.append({'round_id':round['id'],'weights':payload['weights'],'not_upload_ready':True})
    cash,q,delta,gross,fee=rebalance(cash,q,prices,np.array(record['weights']),.001)
    independent_fee=.001*float(abs((q-oldq)*prices).sum());independent_cash=oldcash-float((q-oldq)@prices)-independent_fee
    assert abs(fee-independent_fee)<1e-7 and abs(cash-independent_cash)<1e-7
   else:assert q.tolist()==oldq.tolist() and cash==oldcash
   after=cash+float(q@prices);assert abs(after-before+fee)<1e-7 and cash>=-1e-6 and (q>=0).all()
   rows.append({'round_id':round['id'],'number':round['number'],'deadline':round['deadline'],'execution_at':round['execution_time'],'action':record['action'],'gross_notional':gross,'fee':fee,'cash':cash,'shares':q.tolist(),'nav_before':before,'nav_after':after,'no_network':True});gross_all+=gross;fee_all+=fee
  g.finish(accountkey);save(out/'numeric_targets_not_upload_ready.json',targets);save(out/'trades_cash_nav.json',rows)
  assert len(targets)==2 and all(x['gross_notional']==0 for x in rows if x['number']!=1)
  faults=[];round=rounds[0];s=fixture_snapshot(round,1e6,np.zeros(30));w=[.02]*30
  def check(name,ok):
   assert ok,name;faults.append({'case':name,'status':'PASS'})
  for name,change in [('account_stale',lambda t:t.update(account_asof=(datetime.fromisoformat(t['as_of'])-timedelta(days=1)).isoformat())),('missing_bar',lambda t:t['bars'].pop()),('duplicate_bar',lambda t:t['bars'].__setitem__(0,copy.deepcopy(t['bars'][1]))),('input_unconfirmed',lambda t:t.update(input_valid=False)),('future_available',lambda t:t['bars'][-1].update(available_at=(datetime.fromisoformat(t['as_of'])+timedelta(hours=1)).isoformat()))]:
   t=copy.deepcopy(s);change(t);check(name,agent.action(t,w,True)['action']=='HOLD_SHARES')
  check('model_error_HOLD',agent.action(s,w,False)['action']=='HOLD_SHARES');check('schema_invalid_HOLD',agent.action(s,[.5]*30,True)['action']=='HOLD_SHARES');check('LLM_timeout_numeric_fallback',agent.action(s,w,True,provider_error=True)==agent.action(s,w,True))
  check('HOLD_not_zero_TARGET',agent.action(s,None,True)['weights'] is None and agent.action(s,[0.]*30,True)['action']=='TARGET_WEIGHTS')
  # New journal instances are not account engines; faults test persistence only.
  for status in ['UNKNOWN','ACKNOWLEDGED_FIXTURE','REJECTED_FIXTURE']:
   j=Journal(out/f'fault_{status}.json');first=j.prepare(round,s,w,True,s['as_of']);j.receipt(round['id'],status);reload=Journal(j.path);blocked=reload.prepare(round,s,[0.]*30,True,s['as_of']);check('restart_no_replace_'+status,blocked['status']=='EXISTING_ATTEMPT_NO_REPLACEMENT')
  check('exactdeadline_HOLD',Journal(out/'fault_exactdeadline.json').prepare(round,s,w,True,round['deadline'])['action']=='HOLD_SHARES')
  rejected=Journal(out/'fault_earliest_invalid.json');rejected.fixture_earliest_rejection(round,[.5]*30);check('earliest_invalid_cannot_replace',Journal(rejected.path).prepare(round,s,w,True,s['as_of'])['status']=='EXISTING_ATTEMPT_NO_REPLACEMENT')
  shadow=agent.shadow_record(s,w,True,raw_response='{"risk_mode":"normal","reason_codes":["BASELINE"]}');check('shadow_cache_exact',agent.replay_shadow(shadow,s,w,True)==shadow['body']['action'])
  bad=copy.deepcopy(shadow);bad['body']['raw_response']='{}'
  try:agent.replay_shadow(bad,s,w,True)
  except ValueError:check('shadow_cache_tampered_rejected',True)
  else:raise AssertionError('tampered shadow cache accepted')
  check('postdeadline_HOLD',Journal(out/'fault_deadline.json').prepare(round,s,w,True,(datetime.fromisoformat(round['deadline'])+timedelta(seconds=1)).isoformat())['action']=='HOLD_SHARES')
  et=ZoneInfo('America/New_York');kst=ZoneInfo('Asia/Seoul');spring=datetime(2026,3,9,9,30,tzinfo=et);fall=datetime(2026,11,2,9,30,tzinfo=et)
  check('DST_offsets',spring.astimezone(timezone.utc).hour==13 and fall.astimezone(timezone.utc).hour==14)
  check('validation_KST_deadline',datetime.fromisoformat(rounds[0]['deadline']).astimezone(kst).strftime('%Y-%m-%d %H:%M')=='2026-10-08 22:10')
  early=datetime(2026,11,27,13,0,tzinfo=et);check('early_close_conversion',early.astimezone(kst).strftime('%Y-%m-%d %H:%M')=='2026-11-28 03:00')
  referencekey=g.reserve('account','fixture_uninterrupted_reference_engine');refcash=1e6;refq=np.zeros(30);reference=[]
  for index,round in enumerate(rounds):
   prices=np.array([100+j+.1*index for j in range(30)],dtype=float);gross=fee=0.
   if round['number']==1:refcash,refq,delta,gross,fee=rebalance(refcash,refq,prices,np.full(30,math.floor(1/30*1e12)/1e12),.001)
   expected=rows[index];assert abs(refcash-expected['cash'])<1e-8 and np.allclose(refq,expected['shares'],atol=1e-10,rtol=0) and abs(gross-expected['gross_notional'])<1e-8 and abs(fee-expected['fee'])<1e-8
   reference.append({'round':round['id'],'cash':refcash,'shares':refq.tolist(),'gross':gross,'fee':fee})
  g.finish(referencekey);save(out/'uninterrupted_reference.json',reference)
  save(out/'faults.json',faults);save(out/'summary.json',{'status':'OFFLINE_FIXTURE_PASS','rounds':14,'numeric_R1_targets':2,'R2_R7_intentional_HOLD':12,'account_engines_created':3,'restart_state_equal':resume_equal,'account_state_and_uninterrupted_engine_equal':True,'JSON_Schema_Draft202012_and_semantic_checks':True,'fault_cases':len(faults),'fee':fee_all,'gross':gross_all,'no_LLM_API':True,'no_model_inference':True,'no_live_input':True,'no_submission_or_auth':True,'synthetic_bars_prices':'weekday fixture notofficialcalendar/provideravailability','early_close_scope':'clockconversiononly; noactualearlyclosefeed','live_readiness':False,'alpha_or_portfolio_performance_test':False})
  save(out/'completion.json',{'status':'COMPLETED_VALIDATED_OFFLINE_OPERATIONS_FIXTURE','files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})
 print(json.dumps({'offline_operations':'PASS','rounds':14,'accounts':3,'live_ready':False}))
if __name__=='__main__':main()
