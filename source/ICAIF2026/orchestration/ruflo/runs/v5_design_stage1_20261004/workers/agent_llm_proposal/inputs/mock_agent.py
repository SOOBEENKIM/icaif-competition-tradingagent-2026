"""Offline provider/agent/receipt/restart pipeline. No network or submission client."""
import json,hashlib
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from corrected_comparison import EXP,V2,DailyReplay,decision,rebalance,save,sha,Guard
import sys
sys.path.insert(0,str(EXP.parents[1]/'vendor/starter-kit'))
from kit.contracts import validate_payload,SubmissionError

@dataclass
class MarketPacket:
 historical_source_time:str
 decision_at:str
 available_at:str
 input_sha256:str
 historical_fixture:bool=True
@dataclass
class AccountSnapshot:
 asof:str
 available_at:str
 cash:float
 shares:list

class Agent:
 """Single state writer; persisted processed round and attempted receipt before retry."""
 def __init__(self,path):
  self.path=path;self.state=json.loads(path.read_text()) if path.exists() else dict(cash=1e6,shares=[0.]*30,processed=[],attempted=[],receipts=[])
 def reconcile(self,round_id,price,target):
  if round_id in self.state['processed']:return 'DUPLICATE_NO_EXECUTION'
  cash=self.state['cash'];q=np.array(self.state['shares']);before=float(cash+q@price);gross=fee=0.
  if target is not None:cash,q,delta,gross,fee=rebalance(cash,q,price,np.array(target),.001)
  after=float(cash+q@price);assert abs(after-before+fee)<1e-6 and cash>=-1e-6 and (q>=0).all();receipt=dict(round_id=round_id,execution='LOCAL_MOCK',gross_notional=gross,fee=fee,cash=cash,shares=q.tolist(),nav=after);self.state.update(cash=cash,shares=q.tolist());self.state['processed'].append(round_id);self.state['receipts'].append(receipt);save(self.path,self.state);return receipt

def attempt(state,payload,at,schedule):
 row=next(x for x in schedule['rounds'] if x['id']==payload['round_id']);inside=pd.Timestamp(row['opens_at'])<=pd.Timestamp(at)<pd.Timestamp(row['deadline'])
 if payload['round_id'] in state:return 'DUPLICATE_CONSUMED'
 if not inside:return 'OUTSIDE_WINDOW_NO_CONSUMPTION'
 state.add(payload['round_id'])
 try:validate_payload(payload,'decision.json',allow_placeholders=True,submitted_at=at,schedule_path=str(SCHEDULE));return 'VALID_MOCK_ONLY'
 except SubmissionError:return 'INVALID_CONSUMED_NO_RETRY'

ROOT=EXP.parents[1];SCHEDULE=ROOT/'vendor/starter-kit/schedule.json'
def payload(roundrow,weights):
 # Explicit public placeholder, never real team credentials.
 return dict(submission_type='decision',team_id='DEMO_LOCAL_MOCK',team_token='DEMO_LOCAL_MOCK',phase=roundrow['phase'],round_id=roundrow['id'],weights=weights)

def main():
 f=EXP/'cycles/40_mock_operations';f.mkdir(parents=True,exist_ok=True)
 if (f/'completion.json').exists():print('already completed');return
 reg=dict(hypothesis='Verify offline daily agent, numeric JSON, deadline/invalid-consumption/restart/reconcile; historical prices and futuretiming mock are separate',limits=dict(candidate=2,reference=0,retry=0,fit=0,elapsed_seconds=10800),actual_account_cap=2,new_settings=['historical14','historical105'],real_submit=False,new_forecast_origins=0,code_sha256=sha(__file__),kit_schedule_sha256=sha(SCHEDULE))
 if (f/'hypothesis.json').exists():assert json.loads((f/'hypothesis.json').read_text())==reg
 else:save(f/'hypothesis.json',reg)
 guard=Guard(f,reg);cfg=json.loads((V2/'base_config.json').read_text());cfg['cutoff_before_open_minutes']=21;r=DailyReplay(cfg);schedule=json.loads(SCHEDULE.read_text());future=[x for x in schedule['rounds'] if x['phase'] in ['validation','official'] and x['status']!='CANCELLED'];groups={phase:[x for x in future if x['phase']==phase] for phase in ['validation','official']};assert len(groups['validation'])==14 and len(groups['official'])==105;futurelog=[]
 for phase,rounds in groups.items():
  seen=set()
  for row in rounds:
   deadline=pd.Timestamp(row['deadline']);buffer=deadline-pd.Timedelta(minutes=1);et=buffer.tz_convert('America/New_York');kst=buffer.tz_convert('Asia/Seoul');assert et.strftime('%H:%M')==('09:09' if row['number']==1 else f'{8+row["number"]:02}:24');weights={s:float(.25/30) for s in r.symbols};p=payload(row,weights);assert attempt(seen,p,buffer.isoformat(),schedule)=='VALID_MOCK_ONLY';assert attempt(seen,p,buffer.isoformat(),schedule)=='DUPLICATE_CONSUMED';futurelog.append(dict(round_id=row['id'],deadline=row['deadline'],decision_at=buffer.isoformat(),decision_et=et.isoformat(),decision_kst=kst.isoformat(),round_number=row['number'],mode='FUTURE_SCHEDULE_TIMING_MOCK_ONLY_NO_FUTURE_MARKET_DATA',schema_pass=True));
   if row==rounds[0]:save(f/'decision.json',p)
 pd.DataFrame(futurelog).to_csv(f/'future_schedule_mock_119.csv',index=False)
 # Invalid first in-window consumes; late/missing/stale/model-error must not retry.
 row=future[0];at=(pd.Timestamp(row['deadline'])-pd.Timedelta(minutes=1)).isoformat();bad=payload(row,{s:'0' for s in r.symbols});seen=set();assert attempt(seen,bad,at,schedule)=='INVALID_CONSUMED_NO_RETRY';assert attempt(seen,payload(row,{s:0. for s in r.symbols}),at,schedule)=='DUPLICATE_CONSUMED';assert attempt(set(),bad,row['deadline'],schedule)=='OUTSIDE_WINDOW_NO_CONSUMPTION'
 faults=dict(invalid_consumes=True,duplicate_no_retransmit=True,deadline_equal_rejected=True,missing_packet='HOLD_SHARES_AND_INTENTIONAL_NONSUBMIT',stale_packet='HOLD_SHARES_AND_INTENTIONAL_NONSUBMIT',model_failure='HOLD_SHARES_AND_INTENTIONAL_NONSUBMIT',HOLD_not_allzero=True)
 summaries=[]
 for count,b in [(14,'2024_01'),(105,'2024_04')]:
  key=f'historical_{count}';guard.reserve('candidate',key);folder=f/key;folder.mkdir(exist_ok=True);agent=Agent(folder/'restart_checkpoint.json');info=r.daily_block(cfg['development_blocks'][b]);ix=info['valuation_indices'][:count];assert len(ix)==count;source={x['index']:x for x in json.loads((EXP/'cycles/29_corrected_six_candidate/runs'/f'MG_{b}'/'attempt1/decisions.json').read_text())};logs=[];receipts=[];q0=np.array(agent.state['shares']);cash0=agent.state['cash'];fee_total=0.
  for index in ix:
   i=int(index);t=r.labels[i];first=t.strftime('%H:%M')=='09:30';cut=t-pd.Timedelta(minutes=21 if first else 6);available=cut-pd.Timedelta(seconds=1);snap=AccountSnapshot(cut.isoformat(),available.isoformat(),agent.state['cash'],agent.state['shares']);assert pd.Timestamp(snap.available_at)<=cut;packet=MarketPacket(t.isoformat(),cut.isoformat(),available.isoformat(),source[i]['input_sha256'] if first else 'NO_MODEL_CALL_FOR_NONSUBMIT');target=None;act='INTENTIONAL_NONSUBMIT_OTHER_SIX_ROUNDS'
   if first:
    pp=json.loads((EXP/'cycles/29_corrected_six_candidate/predictions'/f'MG_{i}.json').read_text());d=decision(r,i,'MG',np.array(snap.shares),snap.cash,np.array(pp['prediction_return']),True);assert d['input_sha256']==packet.input_sha256;target=d['weights'];act=d['action'];
   rid='historical-'+t.isoformat();beforeq=np.array(agent.state['shares']);beforecash=agent.state['cash'];rec=agent.reconcile(rid,r.values[i,:,0],target);assert isinstance(rec,dict);fee_total+=rec['fee'];assert agent.reconcile(rid,r.values[i,:,0],target)=='DUPLICATE_NO_EXECUTION';agent=Agent(folder/'restart_checkpoint.json');assert agent.reconcile(rid,r.values[i,:,0],target)=='DUPLICATE_NO_EXECUTION'
   # Independent receipt check directly from raw source prices and share differences.
   delta=np.array(rec['shares'])-beforeq;px=r.values[i,:,0];gross=float(abs(delta*px).sum());assert abs(gross-rec['gross_notional'])<1e-5 and abs(beforecash-float(delta@px)-.001*gross-rec['cash'])<1e-5
   if target is None:assert np.array_equal(beforeq,rec['shares']) and beforecash==rec['cash']
   else:assert np.allclose(np.array(rec['shares'])*px/rec['nav'],target,atol=1e-12)
   logs.append(dict(historical_source_time=t.isoformat(),decision_at=cut.isoformat(),account_available_at=snap.available_at,action=act,file_generated=bool(target is not None),local_receipt_only=True,round_id=rid,nav=rec['nav'],fee=rec['fee']));receipts.append(rec)
  pd.DataFrame(logs).to_csv(folder/'replay.csv',index=False);save(folder/'receipts.json',receipts);save(folder/'completion.json',dict(status='PASS',historical_rounds=count,all_numeric_weights=True,independent_reconciliation=True,restart_idempotent=True,intentional_nonsubmit_other6=True,actual_historical_dates=info['dates'][:2 if count==14 else 15],not_actual2026_market=True));guard.finish(key);summaries.append(dict(rounds=count,fees=fee_total,mode='HISTORICAL_CALENDAR_REPLAY'))
 save(f/'fault_checks.json',faults);save(f/'completion.json',dict(status='PASS',actual_account_replays=2,new_fits=0,new_forecast_origins=0,historical_rounds=[14,105],future_schedule_timing_mock_rounds=119,real_submission_count=0,summaries=summaries,known_missing='real provider availability/auth/submission and actual minuteexecution not validated',overall_goal_met=False));print('PASS historical14/105, futuretiming119, faults/restart, actualaccountreplays2, realsubmit0')
if __name__=='__main__':main()
