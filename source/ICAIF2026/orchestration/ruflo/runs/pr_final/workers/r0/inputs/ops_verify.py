"""Local saved-decision rehearsal. Never invokes a broker, network or authentication."""
from common import *
import subprocess,numpy as np,pandas as pd
import engine

def step_chunk(rows,state,durable_path=None,crash_pending=False):
 cash=float(state['cash']);q=np.array(state['shares']);seen=set(state['seen']);attempts=dict(state.get('attempts',{}));events=[]
 for row in rows:
  key=row['time']
  if key in seen:events.append({'time':key,'status':'DUPLICATE_BLOCKED'});continue
  # Durable earliest attempt, even if execution or validation later fails.
  seen.add(key);attempts[key]='PENDING'
  if durable_path:
   dump(durable_path,{'cash':cash,'shares':q.tolist(),'seen':sorted(seen),'attempts':attempts,'events':events})
  if crash_pending:os._exit(17)
  target=row['target_weights'] if row['status']=='REBALANCED' else None
  if target is not None:
   prices=np.asarray(row['prices_raw'],dtype=float)
   cash,q,delta,gross,fee=engine._rebalance(cash,q,prices,np.asarray(target))
  attempts[key]='ACKED_LOCAL_ONLY';events.append({'time':key,'cash':cash,'shares':q.tolist(),'status':attempts[key]})
  if durable_path:dump(durable_path,{'cash':cash,'shares':q.tolist(),'seen':sorted(seen),'attempts':attempts,'events':events})
 return {'cash':cash,'shares':q.tolist(),'seen':sorted(seen),'attempts':attempts,'events':events}

def main():
 b=Budget('final','operations_independent')
 try:
  b.use('accounts') # one new local synthetic restart/fault fixture account
  folder=HERE/'operations_restart';folder.mkdir(exist_ok=False)
  rows=json.loads((HERE/'accounts/OPS14/rounds.json').read_text());assert len(rows)==14
  initial={'cash':1e6,'shares':[0.]*30,'seen':[]};direct=step_chunk(rows,initial)
  dump(folder/'initial.json',initial);dump(folder/'first_rows.json',rows[:7]);dump(folder/'last_rows.json',rows[7:]);dump(folder/'all_rows.json',rows)
  # Separate interpreter exits after first7; second interpreter restores durable state.
  subprocess.run([sys.executable,__file__,'chunk',str(folder/'first_rows.json'),str(folder/'initial.json'),str(folder/'restart_state.json')],check=True)
  subprocess.run([sys.executable,__file__,'chunk',str(folder/'last_rows.json'),str(folder/'restart_state.json'),str(folder/'restarted_final.json')],check=True)
  resumed=json.loads((folder/'restarted_final.json').read_text());assert abs(resumed['cash']-direct['cash'])<1e-7 and np.array_equal(resumed['shares'],direct['shares'])
  assert np.array_equal(resumed['shares'],rows[-1]['shares']) and abs(resumed['cash']-rows[-1]['cash'])<1e-7
  duplicate=step_chunk(rows,resumed);assert duplicate['cash']==resumed['cash'] and duplicate['shares']==resumed['shares'] and all(e['status']=='DUPLICATE_BLOCKED' for e in duplicate['events'])
  dump(folder/'one_row.json',rows[:1])
  crashed=subprocess.run([sys.executable,__file__,'crash',str(folder/'one_row.json'),str(folder/'initial.json'),str(folder/'pending_crash.json')]);assert crashed.returncode==17
  pending=json.loads((folder/'pending_crash.json').read_text());assert pending['attempts'][rows[0]['time']]=='PENDING'
  assert step_chunk(rows[:1],pending)['shares']==initial['shares']
  # Unknown/rejected earlier attempts cannot be replaced by a later submission.
  fault=dict(initial,seen=[rows[0]['time']],attempts={rows[0]['time']:'UNKNOWN'});out=step_chunk(rows[:1],fault);assert out['shares']==initial['shares']
  sys.path.insert(0,str(ROOT/'vendor/starter-kit'));from kit.contracts import validate_payload,SubmissionError
  from jsonschema import Draft202012Validator
  schema=json.loads((ROOT/'vendor/starter-kit/schemas/decision.schema.json').read_text());schedule=json.loads((ROOT/'vendor/starter-kit/schedule.json').read_text());official=[x for x in schedule['rounds'] if x['phase']=='validation'][:14]
  symbols=engine.Data('2024-12-31').r.symbols;validated=0;hold=[]
  for j,row in enumerate(rows):
   target=row['target_weights']
   if target is None:hold.append({'local_round':j+1,'action':'NO_SUBMISSION_HOLD_SHARES','live_semantics_verified':False});continue
   mapping=official[j];deadline=pd.Timestamp(mapping['deadline']);at=deadline-pd.Timedelta(seconds=1)
   if j%7==0:
    asof=pd.Timestamp(mapping['day']+' 09:09').tz_localize('America/New_York');assert asof<deadline
   payload={'submission_type':'decision','team_id':'LOCAL_EXAMPLE_ONLY','team_token':'PLACEHOLDER_NOT_AUTHENTICATION','phase':'validation','round_id':mapping['id'],'weights':dict(zip(symbols,target))}
   Draft202012Validator(schema).validate(payload);validate_payload(payload,'decision.json',allow_placeholders=True,submitted_at=at.isoformat(),schedule_path=ROOT/'vendor/starter-kit/schedule.json');validated+=1
   try:validate_payload(payload,'decision.json',allow_placeholders=True,submitted_at=deadline.isoformat(),schedule_path=ROOT/'vendor/starter-kit/schedule.json')
   except SubmissionError:pass
   else:raise AssertionError('deadline equality accepted')
  # No futureprice accountweight resubmission for HOLD; full liquidation is distinct.
  sample=next(x for x in rows if any(x['shares']));q=np.asarray(sample['shares']);px=np.asarray(sample['prices_used']);cash=sample['cash'];c1,q1,_,_,f1=engine._rebalance(cash,q,px,np.zeros(30));assert np.count_nonzero(q1)==0 and not np.array_equal(q,q1) and f1>0
  fixture=engine.Data('2024-12-31');j=next(j for j,v in enumerate(fixture.valid) if v);i=int(fixture.daily[j]);h=engine._past(fixture.r,i);fixture.r.values[h[-1],0,3]=np.nan;assert not engine._build(fixture.r,fixture.daily[j:j+1])[1][0]
  from qwen import parse
  try:parse('timeout')
  except ValueError:pass
  else:raise AssertionError('invalid timeout reply accepted')
  result={'status':'PASS','scope':'14-round selected-policy historical account plus one saved-decision synthetic restart/fault account','separate_process_restart_matches_continuous':True,'duplicate_all14_blocked':True,'unknown_earliest_attempt_not_replaced':True,'schema_and_kit_target_payloads':validated,'hold_rounds_without_fake_target':len(hold),'deadline_equality_rejected':True,'R1_cutoff_09_09_before_official_deadline':True,'past_missing_input_detected':True,'missing_held_mark_incomplete_verified_in_technical_smoke':True,'malformed_reply_rejected':True,'real_generation_timeout_not_observed':True,'injected_generation_error_test_separate':True,'durable_pending_before_execution_and_crash_duplicate_blocked':True,'zero_cash_target_vs_hold_distinct':True,'proxy_execution_is_not_official_xx30':True,'transmission_enabled':False,'actual_live_authentication':False,'actual_2026_market_input':False,'rehearsal_account_hash':sha(HERE/'accounts/OPS14/rounds.json'),'code_sha256':sha(__file__)}
  dump(HERE/'operations_verification.json',result);dump(folder/'hold_contract.json',hold);print(json.dumps(result),flush=True)
 finally:pass  # run_verification.py reserves and settles complete child compute.
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1] in ['chunk','crash']:
  result=step_chunk(json.loads(Path(sys.argv[2]).read_text()),json.loads(Path(sys.argv[3]).read_text()),durable_path=Path(sys.argv[4]),crash_pending=sys.argv[1]=='crash');dump(sys.argv[4],result)
 else:main()
