from pathlib import Path
import sys,json,numpy as np,pandas as pd,torch,datetime as dt,tempfile
H=Path(__file__).resolve().parent;B=H/'submission_prototype';sys.path.insert(0,str(B))
from policy import Agent,SYMBOLS
from context import enrich
from kit.evaluation import evaluate
from live import run_once,AutomationError
base=H/'mock/accounts';errors=[];counts=0;featurechecks=0;maxledger=0.;maxweight=0.;maxfeature=0.;accounts=[]
for scenario in ('complete_11_sessions','15_sessions_one_round_cancelled'):
 p=base/scenario/'selected_deeparies_hybrid';ledger=json.loads((p/'ledger.json').read_text());agent=Agent();cash=1e6;q=np.zeros(30);returns=[];turn=[]
 for row in ledger:
  obs=json.loads((p/'agent_trace'/f"{row['round_id']}.json").read_text())['observation'];pred=agent.decide(obs);stored=row['agent'];assert pred['action']==stored['action']
  if pred['weights'] is not None:
   diff=max(abs(pred['weights'][s]-stored['weights'][s]) for s in SYMBOLS);maxweight=max(maxweight,diff);assert diff<1e-10
  # Reconstruct source feature input from timestamp-limited runtime context.
  if row['round_number'] in (1,7):
   reconstructed=enrich(obs,B/'context')
   for key in ('deep_X','joint_metadata','hourly_intraday'):
    diff=float(np.max(abs(np.array(reconstructed[key])-np.array(obs[key]))));maxfeature=max(maxfeature,diff);assert diff<1e-7,(key,diff,row['round_id'])
   featurechecks+=1
  px=np.array(row['execution_prices']);ep=np.array(row['endpoint_prices']);nq=np.array(row['shares']);gross=float(abs((nq-q)*px).sum());pre=float(cash+q@px);end=float(row['cash']+nq@ep);err=max(abs(pre-row['nav_before']),abs(end-row['nav_after_period']),abs(gross-row['traded_notional']),abs(row['fee']-.001*gross),abs(cash-(nq-q)@px-row['fee']-row['cash']));maxledger=max(maxledger,err);assert err<1e-6
  if pred['action']=='HOLD':assert np.array_equal(q,nq) and cash==row['cash'] and row['fee']==0
  else:
   w=np.array([pred['weights'][s] for s in SYMBOLS]);assert min(w)>=0 and max(w)<=.3 and sum(w)<=1+1e-14
  assert obs['daily_last_session']<obs['session_date'];assert all(pd.Timestamp(t)<pd.Timestamp(obs['decision_cutoff_utc_exclusive']) for t in obs['known_bar_ends_utc']);assert not set(obs)&{'execution_prices','endpoint_prices','target_y','future_session_close'}
  returns.append(end/pre-1);turn.append(gross/pre);cash=row['cash'];q=nq;counts+=1
 data=json.loads((p/'metrics_input.json').read_text());metrics=evaluate(data);assert metrics==json.loads((p/'metrics_official_kit.json').read_text());vals=np.array([v['nav'] for v in data['valuation_points']]);ind=dict(cumulative_return=vals[-1]/1e6-1,sharpe_ratio=42*np.mean(returns)/np.std(returns,ddof=1),maximum_drawdown=float((1-vals/np.maximum.accumulate(vals)).max()),turnover=float(np.mean(turn)))
 for k,v in ind.items():assert abs(v-float(metrics['metrics'][k]))<1e-10
 accounts.append(dict(scenario=scenario,independent_metrics=ind,periods=len(ledger)))
# State/slot/deadline fixtures do not use actual HTTP or organizer credentials.
first=json.loads((base/'complete_11_sessions/selected_deeparies_hybrid/agent_trace/mock-2026-09-23-r1.json').read_text())['observation'];NOW=pd.Timestamp(first['as_of']).to_pydatetime();deadline=first['decision_cutoff_utc_exclusive'];row=dict(id=first['round_id'],phase='validation',status='SCHEDULED',number=1,opens_at=(pd.Timestamp(deadline)-pd.Timedelta(minutes=10)).isoformat(),deadline=deadline,execution_time=(pd.Timestamp(deadline)+pd.Timedelta(minutes=5)).isoformat())
class Session:
 def __init__(self):self.state={'operations':{}};self.uploads=0;self.occupied=False;self.now=NOW
 def schedule(self):return dict(rounds=[row])
 def _now(self,s):return self.now
 def round(self,r):return {}
 def _occupied(self,r):return self.occupied
 def portfolio(self,p):return dict(cash=1e6,positions={s:0 for s in SYMBOLS})
 def _team(self):return dict(team_id='LOCAL_FIXTURE',team_token='LOCAL_FIXTURE')
 def _validated(self,*a):pass
 def _decision(self,*a):self.uploads+=1;return {'fixture':True}
class Feed:
 def __init__(self):self.calls=0
 def snapshot(self,r,f):self.calls+=1;return dict(first,actual_received_at_utc=[first['as_of']]*30)
folder=H/'live_fixture';folder.mkdir(exist_ok=True);s=Session();f=Feed();a=Agent();state=dict(phase='validation',rounds={});x=run_once(s,a,f,state,folder,False);assert x['status']=='DRY_RUN_TARGET_VALIDATED' and s.uploads==0;x=run_once(s,a,f,state,folder,True);assert x['reused'] and s.uploads==1 and f.calls==1
s=Session();s.occupied=True;f=Feed();assert run_once(s,Agent(),f,dict(phase='validation',rounds={}),folder,True)['status']=='SLOT_CONSUMED' and f.calls==0
s=Session();s.now=pd.Timestamp(deadline).to_pydatetime();f=Feed();assert run_once(s,Agent(),f,dict(phase='validation',rounds={}),folder,True)['status']=='WAITING_FOR_ROUND' and f.calls==0
class Hold:
 peak=1e6;first=False;next_clock=-1
 def decide(self,o):return dict(action='HOLD',weights=None)
s=Session();f=Feed();st=dict(phase='validation',rounds={});x=run_once(s,Hold(),f,st,folder,True);assert x['status']=='HOLD_NO_UPLOAD' and s.uploads==0;x=run_once(s,Hold(),f,st,folder,True);assert x['reused'] and f.calls==1 and s.uploads==0
report=dict(accounts=accounts,decisions_reexecuted=counts,max_weight_difference=maxweight,runtime_input_reconstructions=featurechecks,max_runtime_feature_difference=maxfeature,max_account_error_usd=maxledger,chronology_passed=True,actual_native_API_calls=0,actual_source_HTTP_calls=0,real_uploads=0,live_fixtures=dict(dry_run=True,prepared_target_reuse=True,HOLD_restart=True,occupied_slot=True,exclusive_deadline=True),limitation='Offline end-to-end validation; authenticated real HTTP and executed nonzero organizer holdings remain untested')
(H/'runtime_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
