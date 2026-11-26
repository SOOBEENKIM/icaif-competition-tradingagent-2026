from pathlib import Path
import json,sys,numpy as np,pandas as pd,torch,datetime as dt
R=Path.cwd();O=R/'outputs/ICAIF2026_모의대회';sys.path.insert(0,str(O/'agent'))
from kit.evaluation import evaluate
from policy import SYMBOLS,Agent
from live import run_once
from kit.original_client import AutomationError
checks=[];maxerror=0.;n=0
for p in (O/'accounts').glob('*/*/ledger.json'):
 ledger=json.loads(p.read_text());cash=1e6;q=np.zeros(30);returns=[];ratios=[]
 for row in ledger:
  px=np.array(row['execution_prices']);ep=np.array(row['endpoint_prices']);nq=np.array(row['shares']);notional=abs((nq-q)*px).sum();pre=cash+q@px;end=row['cash']+nq@ep
  err=max(abs(pre-row['nav_before']),abs(end-row['nav_after_period']),abs(notional-row['traded_notional']),abs(row['fee']-.001*notional),abs(cash-(nq-q)@px-row['fee']-row['cash']))
  maxerror=max(maxerror,err);assert err<1e-6
  if row['agent']['action']=='HOLD':assert np.array_equal(q,nq) and cash==row['cash'] and row['fee']==0
  else:
   w=np.array(list(row['agent']['weights'].values()));assert w.min()>=0 and w.max()<=.3 and sum(w)<=1+1e-14
  returns.append(end/pre-1);ratios.append(notional/pre);cash=row['cash'];q=nq;n+=1
 data=json.loads(p.with_name('metrics_input.json').read_text());actual=evaluate(data);stored=json.loads(p.with_name('metrics_official_kit.json').read_text());assert actual==stored
 sh=42*np.mean(returns)/np.std(returns,ddof=1) if np.std(returns)>0 else 0.
 vals=np.array([x['nav'] for x in data['valuation_points']]);dd=(1-vals/np.maximum.accumulate(vals)).max();ind=dict(cumulative_return=vals[-1]/1e6-1,sharpe_ratio=sh,maximum_drawdown=dd,turnover=np.mean(ratios))
 for k,v in ind.items():assert abs(v-float(actual['metrics'][k]))<1e-10,(k,p)
 checks.append(dict(account=str(p.parent.relative_to(O)),metric_recomputation=True,independent_numpy_metric_match=True))
for p in (O/'observations').glob('*.json'):
 obs=json.loads(p.read_text());cut=pd.Timestamp(obs['decision_cutoff_utc_exclusive']);assert all(pd.Timestamp(t)<cut for t in obs['known_bar_ends_utc']);assert obs['daily_last_session']<obs['session_date']
 assert not any(k in obs for k in ['execution_prices','endpoint_prices','session_close','target_y'])
# Native-watch control-flow regression without any network or secrets.
import live
NOW=dt.datetime(2026,10,8,13,5,tzinfo=dt.timezone.utc)
row=dict(id='validation-2026-10-08-r1',phase='validation',status='SCHEDULED',number=1,opens_at='2026-10-07T19:40:00+00:00',deadline='2026-10-08T13:10:00+00:00',execution_time='2026-10-08T13:30:00+00:00',close_time='2026-10-08T20:00:00+00:00')
class Session:
 def __init__(self):self.state={'operations':{}};self.uploads=0;self.occupied=False;self.now=NOW
 def schedule(self):return dict(rounds=[row])
 def _now(self,s):return self.now
 def round(self,r):return dict(decisions=[])
 def _occupied(self,r):return self.occupied
 def portfolio(self,phase):return dict(cash=1000000.,positions={s:0. for s in SYMBOLS})
 def _team(self):return dict(team_id='FIXTURE_NOT_TEAM',team_token='FIXTURE_NOT_TOKEN')
 def _validated(self,*a):pass
 def _decision(self,*a):self.uploads+=1;return dict(status='fixture_uploaded')
class Feed:
 def __init__(self):self.calls=0
 def snapshot(self,r,f):self.calls+=1;return dict(session_date='2026-10-08',round_number=1,known_prices=[100.]*30,as_of=NOW.isoformat(),actual_received_at_utc=[NOW.isoformat()]*30)
fixture=R/'work/twelve_mock/live_fixtures';fixture.mkdir(exist_ok=True)
torch.set_num_threads(4)
s=Session();f=Feed();a=Agent('cash');state=dict(phase='validation',rounds={});res=run_once(s,a,f,state,fixture,True);assert res['status']=='HOLD_NO_UPLOAD' and s.uploads==0
res=run_once(s,a,f,state,fixture,True);assert res['reused'] and f.calls==1 and s.uploads==0
s=Session();s.occupied=True;f=Feed();assert run_once(s,a,f,dict(phase='validation',rounds={}),fixture,True)['status']=='SLOT_CONSUMED' and f.calls==0
s=Session();s.now=dt.datetime(2026,10,8,13,10,tzinfo=dt.timezone.utc);f=Feed();assert run_once(s,a,f,dict(phase='validation',rounds={}),fixture,True)['status']=='WAITING_FOR_ROUND' and f.calls==0
s=Session();f=Feed();a=Agent('training_prior_risk_1_budget95');state=dict(phase='validation',rounds={});res=run_once(s,a,f,state,fixture,False);assert res['status']=='DRY_RUN_TARGET_VALIDATED' and s.uploads==0
res=run_once(s,a,f,state,fixture,True);assert res['reused'] and s.uploads==1 and f.calls==1
report=dict(accounts=len(checks),periods_checked=n,maximum_ledger_error_usd=maxerror,checks=checks,chronology_checks_passed=True,input_does_not_contain_future_fill_or_end_prices=True,
 official_kit_and_independent_metric_match=True,live_watch_offline_fixtures=dict(HOLD_skips_upload=True,HOLD_restart_idempotent=True,consumed_slot_skips_input=True,exclusive_deadline_blocks_input=True,dry_run_never_uploads=True,prepared_weights_reused=True),
 actual_Twelve_Data_live_requests=0,actual_native_API_requests=0,real_uploads=0,limits='Live provider HTTP and authenticated nonempty account execution not yet tested; these are offline fixtures, not proof of production execution.')
(O/'검증.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='checks'},ensure_ascii=False))
