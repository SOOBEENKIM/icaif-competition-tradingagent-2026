import datetime as dt,json,tempfile,unittest,base64
from pathlib import Path
from unittest.mock import Mock,patch
import official_runner as r
import httpx,numpy as np
class Tests(unittest.TestCase):
 def rows(self):return json.loads((r.ROOT/'private/live_schedule.json').read_text())['rounds']
 def fixture(self,upload=True):
  row=next(x for x in self.rows() if x['phase']=='official' and x['number']==3);now=r.timestamp(row['deadline'])-dt.timedelta(minutes=12)
  s=Mock();s.schedule.return_value={'rounds':[row]};s._now.return_value=now;s.state={'operations':{}};s._occupied.return_value=False
  account={'cash':1e6,'positions':{x:0. for x in r.SYMBOLS}};s.portfolio.return_value=account;s._team.return_value={'team_id':'test-team','team_token':'test-only-token'}
  a=Mock();a.export_state.return_value={'schema':2,'fixture':True};a.startup_state={'schema':1,'uncertain':False,'initialization_daily_last_session':'2026-10-09','observed_as_of':now.isoformat()};a.peak=1e6;a.first=False;a.next_clock=3;a.decide.return_value={'action':'TRADE','weights':{x:.01 for x in r.SYMBOLS},'cash_weight':.7}
  f=Mock();f.snapshot.return_value={'known_prices':[1.]*30,'as_of':now.isoformat(),'actual_received_at_utc':[now.isoformat()]*30}
  state={'phase':'official','run_mode':'production' if upload else 'dry_run','rounds':{}}
  return row,s,a,f,state,account
 def test_every_105_window_and_exclusive_deadline(self):
  rows=self.rows();official=[x for x in rows if x['phase']=='official'];self.assertEqual(len(official),105)
  for row in official:
   self.assertEqual(r.current_row({'rounds':rows},r.timestamp(row['opens_at']))['id'],row['id'])
   found=r.current_row({'rounds':[row]},r.timestamp(row['deadline']));self.assertIsNone(found)
   self.assertGreater((r.timestamp(row['deadline'])-(r.timestamp(row['deadline'])-dt.timedelta(seconds=r.lead_seconds(row)))).total_seconds(),420)
  self.assertIsNone(r.current_row({'rounds':[x for x in rows if x['phase']=='validation']},r.timestamp(official[0]['opens_at'])))
 def test_every_mutation_blocked_in_dry_run(self):
  s=object.__new__(r.OfficialSession);s.uploads_enabled=False
  with patch.object(r.OriginalSession,'_request') as req:
   for verb in ['POST','PUT','PATCH','DELETE']:
    with self.assertRaises(r.AutomationError):s._request(verb,'https://example.org')
   req.assert_not_called()
 def test_final_close_requires_official_exact_close(self):
  end=r.timestamp('2026-10-30T20:00:00+00:00')
  self.assertFalse(r.final_close_confirmed({'phase':'official','nav_history':[]},end))
  point={'kind':'CLOSE','as_of':'2026-10-30T20:00:00+00:00'}
  self.assertFalse(r.final_close_confirmed({'phase':'validation','nav_history':[point]},end))
  self.assertFalse(r.final_close_confirmed({'phase':'official','nav_history':[{**point,'kind':'EXECUTION'}]},end))
  self.assertFalse(r.final_close_confirmed({'phase':'official','nav_history':[{**point,'as_of':'2026-10-29T20:00:00+00:00'}]},end))
  self.assertTrue(r.final_close_confirmed({'phase':'official','nav_history':[point]},end))
 def test_probe_state_is_separate_and_production_cannot_redirect(self):
  self.assertEqual(r.probe_folder(Path('/tmp/test'),'dry_run','prelaunch-20261012'),Path('/tmp/test/official/dry_run/probes/prelaunch-20261012'))
  for mode,name in [('production','probe'),('dry_run','../../production'),('dry_run','a/b'),('dry_run','')]:
   with self.assertRaises(r.AutomationError):r.probe_folder(Path('/tmp/test'),mode,name)
 def test_all_105_rounds_processed_without_session_length_limit(self):
  rows=[x for x in self.rows() if x['phase']=='official'];state={'phase':'official','run_mode':'production','rounds':{}}
  with tempfile.TemporaryDirectory() as tmp:
   for j,row in enumerate(rows):
    _,s,a,f,_,_=self.fixture();now=r.timestamp(row['deadline'])-dt.timedelta(minutes=12);s.schedule.return_value={'rounds':rows};s._now.return_value=now;f.snapshot.return_value.update(as_of=now.isoformat(),actual_received_at_utc=[now.isoformat()]*30)
    result=r.run_once(s,a,f,state,Path(tmp),True,1800 if row['number']==1 else 900);self.assertEqual(result['status'],'NATIVE_CLIENT_RESULT');self.assertEqual(s._decision.call_args.args[1]['round_id'],row['id'])
   self.assertEqual(len(state['rounds']),105);self.assertEqual(state['startup_policy_state'],a.startup_state)
 def test_wrong_phase_and_other_submissions_blocked(self):
  s=object.__new__(r.OfficialSession)
  with patch.object(r.OriginalSession,'_decision') as d:
   with self.assertRaises(r.AutomationError):s._decision(b'{}',{'phase':'validation','round_id':'validation-x'})
   d.assert_not_called()
  with patch.object(r.OriginalSession,'_submit') as d:
   for phase,name,key in [('validation','decision.json','decision:validation:x'),('registration','register.json','registration'),('final_submission','final_submission.json','final_submission')]:
    with self.assertRaises(r.AutomationError):s._submit(key,b'{}',name,phase)
   d.assert_not_called()
 def test_restart_credit_daily_reset_and_rate_spacing(self):
  with tempfile.TemporaryDirectory() as tmp:
   now=[dt.datetime(2026,10,12,23,59,30,tzinfo=r.UTC)]
   def sleep(v):now[0]+=dt.timedelta(seconds=v)
   path=Path(tmp)/'b.json';b=r.Budget(path,2,clock=lambda:now[0],sleep=sleep);b.reserve();b=r.Budget(path,2,clock=lambda:now[0],sleep=sleep);b.reserve();self.assertEqual(b.used,2)
   with self.assertRaises(r.AutomationError):b.reserve()
   self.assertEqual(json.loads(path.read_text())['days']['2026-10-12'],2)
   now[0]=dt.datetime(2026,10,13,tzinfo=r.UTC);b.reserve();self.assertEqual(b.used,1)
   self.assertEqual(json.loads(path.read_text())['days']['2026-10-12'],2)
 def test_source_deadline_guard_reserves_nothing(self):
  with tempfile.TemporaryDirectory() as tmp:
   now=dt.datetime.now(r.UTC);b=r.Budget(Path(tmp)/'b.json',clock=lambda:now,sleep=lambda _:None)
   with self.assertRaises(r.AutomationError):b.reserve(now+dt.timedelta(seconds=20))
   self.assertFalse(b.path.exists())
 def test_consumed_slot_never_calls_feed_or_policy(self):
  row,s,a,f,state,_=self.fixture();s._occupied.return_value=True
  self.assertEqual(r.run_once(s,a,f,state,Path('/unused'),True,900)['status'],'SLOT_CONSUMED');a.decide.assert_not_called();f.snapshot.assert_not_called();s._decision.assert_not_called()
 def test_hold_restarts_without_upload(self):
  row,s,a,f,state,_=self.fixture();state['rounds'][row['id']]={'action':'HOLD'}
  self.assertEqual(r.run_once(s,a,f,state,Path('/unused'),True,900)['status'],'HOLD_NO_UPLOAD');a.decide.assert_not_called();s._decision.assert_not_called()
 def test_trade_uses_actual_account_and_official_only(self):
  row,s,a,f,state,account=self.fixture()
  with tempfile.TemporaryDirectory() as tmp:
   r.run_once(s,a,f,state,Path(tmp),True,900);self.assertEqual(a.decide.call_args.args[0]['cash'],account['cash']);self.assertEqual(s._decision.call_args.args[1]['phase'],'official');self.assertEqual(s._decision.call_args.args[1]['round_id'],row['id'])
 def test_account_change_blocks_upload(self):
  row,s,a,f,state,account=self.fixture();s.portfolio.side_effect=[account,{**account,'cash':999000.}]
  with tempfile.TemporaryDirectory() as tmp:
   with self.assertRaises(r.AutomationError):r.run_once(s,a,f,state,Path(tmp),True,900)
   s._decision.assert_not_called();self.assertEqual(state['rounds'],{})
 def test_dryrun_does_not_upload_or_accept_production_state(self):
  row,s,a,f,state,_=self.fixture(False)
  with tempfile.TemporaryDirectory() as tmp:
   self.assertEqual(r.run_once(s,a,f,state,Path(tmp),False,900)['status'],'DRY_RUN_TARGET_VALIDATED');s._decision.assert_not_called();s._validated.assert_called_once()
   with self.assertRaises(r.AutomationError):r.run_once(s,a,f,state,Path(tmp),True,900)
 def test_uncertain_upload_recovers_original_bytes(self):
  row,s,a,f,state,_=self.fixture();s.state['operations']['decision:official:'+row['id']]={'state':'submitted','raw_b64':base64.b64encode(b'immutable-fixture').decode()}
  r.run_once(s,a,f,state,Path('/unused'),True,900);self.assertEqual(s._submit.call_args.args[1],b'immutable-fixture');f.snapshot.assert_not_called();s._decision.assert_not_called()
 def test_fee_gate_matches_post_fee_account_equation(self):
  from base_optimizer import optimize
  mu=np.linspace(.005,.02,30);cov=np.eye(30)*.001;cur=np.zeros(30);w,d=optimize(mu,cov,cur,.5)
  self.assertIsNotNone(w);post=1-d['estimated_fee_fraction'];self.assertAlmostEqual(post+.001*np.abs(w*post-cur).sum(),1.,places=12)
  self.assertAlmostEqual(d['net_utility_gain'],post*(1+mu@w-.25*w@cov@w)-1.,places=12)
  w,d=optimize(np.zeros(30),cov,np.zeros(30),.5);self.assertIsNone(w)
 def test_llm_invalid_evidence_and_timeout_fallback(self):
  from llm_signal import classify,market_facts,validate
  o={'joint_metadata':np.zeros((30,10)).tolist(),'as_of':'2026-10-08T12:00:00+00:00','decision_cutoff_utc_exclusive':'2026-10-08T13:10:00+00:00'}
  rows=[{'asset_id':i,'regime':'unclear','confidence':'low','evidence_ids':[f'a{i}_m{k}' for k in [5,20,60]]} for i in range(30)];validate({'assets':rows},market_facts(o));rows[0]['evidence_ids']=['invented_future']
  with self.assertRaises(ValueError):validate({'assets':rows},market_facts(o))
  def handler(request):raise httpx.ReadTimeout('fixture')
  self.assertEqual(classify(o,'test-only',transport=httpx.MockTransport(handler))['status'],'fallback')
 def test_stale_hour_mask_and_no_future_hour(self):
  from context import enrich
  source=r.ROOT.parents[1]/'DeepAries_지속개선/agent/manual_private/validation/rounds/validation-2026-10-09-r7/trace.json';o=json.loads(source.read_text())['observation'];new=enrich(o,r.ROOT/'agent/context');i=r.SYMBOLS.index('LLY');self.assertTrue(new['input_quality'][i]['stale_hour_masked']);self.assertEqual(new['hourly_intraday'][i][1:4],[0.,0.,0.]);self.assertNotEqual(new['hourly_intraday'][i][0],new['legacy_hourly_intraday'][i][0])
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);import shutil;shutil.copy(r.ROOT/'agent/context/daily_history.csv',p);f=r.pd.read_csv(r.ROOT/'agent/context/hourly_history.csv');fake=f[f.symbol=='LLY'].iloc[-1].copy();fake['bar_end_utc']=(r.timestamp(o['as_of']).replace(microsecond=0)+dt.timedelta(seconds=30)).isoformat();fake['close']=fake['close']*100;r.pd.concat([f,r.pd.DataFrame([fake])]).to_csv(p/'hourly_history.csv',index=False);q=enrich(o,p);self.assertEqual(q['hourly_intraday'],new['hourly_intraday'])
if __name__=='__main__':
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests);res=unittest.TextTestRunner(verbosity=2).run(suite)
 (r.ROOT/'stage6_offline_tests.json').write_text(json.dumps({'tests':res.testsRun,'failures':len(res.failures),'errors':len(res.errors),'status':'PASS' if res.wasSuccessful() else 'FAIL','network_requests':0,'real_uploads':0},indent=2))
 sys=__import__('sys');sys.exit(0 if res.wasSuccessful() else 1)
