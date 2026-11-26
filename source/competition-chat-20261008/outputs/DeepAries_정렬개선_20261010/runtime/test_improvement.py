from pathlib import Path
import sys,json,hashlib,unittest,copy,itertools,tempfile,shutil
import numpy as np,pandas as pd,httpx
from unittest.mock import Mock,patch
ROOT=Path(__file__).resolve().parent;NEW=ROOT.parent;PREP=NEW.parent/'DeepAries_본대회준비_20261010';WS=NEW.parents[1]
sys.path.insert(0,str(ROOT/'agent'))
from policy import Agent,trend_gate,SYMBOLS
from llm_signal import PROMPT,market_facts,validate,classify
from context import enrich
import official_runner

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  snapshots=json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text());raw=next(v for v in snapshots.values() if v['session_date']=='2026-09-23' and v['round_number']==1);cls.raw=dict(raw,cash=1e6,shares=[0.]*30);cls.o=enrich(cls.raw,PREP/'agent/context')
 def signal(self,o):
  facts=market_facts(o);rows=[]
  for i,f in enumerate(facts):
   p=f['facts'][f'a{i}_sign_pattern'];reg={'PPP':'stable_trend','NNN':'stable_trend','NPP':'reversal','PNN':'reversal'}.get(p,'unclear');conf='low' if 'Z' in p else 'high' if reg!='unclear' else 'medium';rows.append(dict(asset_id=i,regime=reg,confidence=conf,evidence_ids=[f'a{i}_m{k}' for k in [5,20,60]]))
  return dict(status='ok',assets=rows,as_of=o['as_of'],input_sha256=hashlib.sha256(json.dumps(facts,separators=(',',':')).encode()).hexdigest(),prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
 def test_all27_sign_patterns_and_no_buy_interpretation(self):
  patterns=list(itertools.product([-1,0,1],repeat=3));m=np.zeros((30,10));m[:27,:3]=patterns;o=dict(self.o,joint_metadata=m.tolist());s=self.signal(o);gate,d=trend_gate(dict(o,llm_signal=s));self.assertEqual(d['llm_status'],'validated');self.assertEqual(int(gate.sum()),2)
  self.assertEqual(sum(v['regime']=='reversal' for v in s['assets']),2);self.assertTrue(gate[patterns.index((-1,-1,-1))])
 def test_confidence_and_cross_asset_evidence_rejected(self):
  signal=self.signal(self.o);signal['assets'][0]['confidence']='invalid'
  with self.assertRaises(ValueError):validate(signal,market_facts(self.o))
  signal=self.signal(self.o);signal['assets'][0]['evidence_ids']=['a1_m5','a1_m20','a1_m60']
  with self.assertRaises(ValueError):validate(signal,market_facts(self.o))
 def test_invalid_future_prompt_and_fact_change_fall_back_identically(self):
  expected,_=trend_gate(self.o)
  variants=[];s=self.signal(self.o);s['as_of']=(pd.Timestamp(self.o['as_of'])+pd.Timedelta(days=1)).isoformat();variants.append(s)
  s=self.signal(self.o);s['input_sha256']='wrong';variants.append(s)
  s=self.signal(self.o);s['prompt_sha256']='wrong';variants.append(s)
  s=self.signal(self.o);s['assets'][0]['regime']='wrong';variants.append(s)
  for signal in variants:
   actual,d=trend_gate(dict(self.o,llm_signal=signal));np.testing.assert_array_equal(actual,expected);self.assertEqual(d['llm_status'],'deterministic_fallback')
 def test_invalid_prior_and_future_prior_fail_before_allocation(self):
  for o in [dict(self.o,recent_prior_log_mean20=[0.]),dict(self.o,recent_prior_last_session=self.o['session_date']),dict(self.o,recent_prior_window=59)]:
   with self.assertRaises(ValueError):Agent().decide(o)
 def test_prior_and_covariance_are_completed_history_only(self):
  df=pd.read_csv(PREP/'agent/context/daily_history.csv');df=df[df.session_date<self.o['session_date']];c=df.pivot(index='session_date',columns='symbol',values='close').reindex(columns=SYMBOLS).to_numpy();np.testing.assert_allclose(self.o['recent_prior_log_mean20'],np.log(c[20:]/c[:-20])[-60:].mean(0),rtol=0,atol=0);np.testing.assert_allclose(self.o['recent_daily_returns'],np.diff(np.log(c),axis=0)[-126:],rtol=0,atol=0)
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);shutil.copy(PREP/'agent/context/hourly_history.csv',p);df=pd.read_csv(PREP/'agent/context/daily_history.csv');future=df[df.session_date>=self.o['session_date']].copy();future['close']*=100;future['volume']*=100;pd.concat([df[df.session_date<self.o['session_date']],future]).to_csv(p/'daily_history.csv',index=False);new=enrich(self.raw,p);self.assertEqual(new['recent_prior_log_mean20'],self.o['recent_prior_log_mean20']);self.assertEqual(new['recent_daily_returns'],self.o['recent_daily_returns'])
 def test_logspace_posterior_units_and_exact_fee_gate(self):
  a=Agent();orig=a.original_prior.copy();answer=a.decide(self.o);gate,_=trend_gate(self.o);b=.25*gate;expected=np.expm1((1-b)*np.log1p(orig)+b*np.array(self.o['recent_prior_log_mean20']));np.testing.assert_allclose(answer['detail']['posterior_statistical_prior'],expected,rtol=0,atol=0)
  if answer['action']=='TRADE':
   w=np.array(list(answer['weights'].values()));self.assertLessEqual(w.max(),.3);self.assertLessEqual(w.sum(),.95+1e-10);self.assertGreater(answer['detail']['net_utility_gain'],1e-9);post=1-answer['detail']['estimated_fee_fraction'];self.assertAlmostEqual(post+.001*abs(w*post).sum(),1.,places=12)
 def test_llm_valid_invalid_and_timeout_do_not_change_policy(self):
  plain=Agent().decide(self.o);valid=Agent().decide(dict(self.o,llm_signal=self.signal(self.o)));invalid=self.signal(self.o);invalid['assets'][0]['evidence_ids']=['invented_future'];bad=Agent().decide(dict(self.o,llm_signal=invalid));self.assertEqual(plain['weights'],valid['weights']);self.assertEqual(plain['weights'],bad['weights'])
  def timeout(request):raise httpx.ReadTimeout('test')
  self.assertEqual(classify(self.o,'test-only',base_url='https://api.camel-hub.com/v1',model='gemini-2.5-flash',transport=httpx.MockTransport(timeout))['status'],'fallback')
 def test_read_only_probe_cannot_call_llm(self):
  a=Mock();a.config={'llm_enabled':True};r=official_runner.RuntimeAgent(a,{},Path('/unused'),llm_requests_enabled=False)
  with patch('llm_signal.classify') as call:r.decide(self.o);call.assert_not_called()
  self.assertEqual(a.decide.call_args.args[0]['llm_signal']['reason'],'read_only_LLM_request_disabled')
 def test_original_checkpoint_preserved(self):
  h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();self.assertEqual(h(ROOT/'agent/model.pt'),h(PREP/'agent/model.pt'))
 def test_changed_runtime_stops_before_feed_or_upload(self):
  from live import run_once
  s=Mock();a=Mock();f=Mock()
  with self.assertRaises(official_runner.AutomationError):run_once(s,a,f,{'model_identity':'changed'},Path('/unused'),True)
  s.schedule.assert_not_called();s._decision.assert_not_called();f.snapshot.assert_not_called()
 def test_daily_llm_request_reserved_before_call_and_not_retried(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'production';p.mkdir();a=Mock();a.config={'llm_enabled':True};cfg={'OPENAI_API_KEY':'test-only','LLM_BASE_URL':'https://api.camel-hub.com/v1','LLM_MODEL':'gemini-2.5-flash'};r=official_runner.RuntimeAgent(a,cfg,p);o=dict(self.o,session_date='2026-10-12',decision_cutoff_utc_exclusive=(pd.Timestamp.now(tz='UTC')+pd.Timedelta(hours=1)).isoformat())
   def reply(*args,**kwargs):
    self.assertIn('2026-10-12',json.loads((p.parent/'llm_daily_calls.json').read_text())['days']);return dict(status='fallback',reason='test')
   with patch('llm_signal.classify',side_effect=reply) as call:
    r.decide(o);(p/'llm_cache/2026-10-12.json').unlink();r.decide(o);call.assert_called_once()
   self.assertEqual(a.decide.call_args.args[0]['llm_signal']['reason'],'daily_LLM_call_already_reserved')
 def test_llm_remaining15_call_limit_and_approved_provider(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'production';p.mkdir();a=Mock();a.config={'llm_enabled':True};cfg={'OPENAI_API_KEY':'test-only','LLM_BASE_URL':'https://api.camel-hub.com/v1','LLM_MODEL':'gemini-2.5-flash'};r=official_runner.RuntimeAgent(a,cfg,p);o=dict(self.o,session_date='2026-10-30',decision_cutoff_utc_exclusive=(pd.Timestamp.now(tz='UTC')+pd.Timedelta(hours=1)).isoformat());(p.parent/'llm_daily_calls.json').write_text(json.dumps({'days':{f'example-{i}':{} for i in range(15)}}))
   with patch('llm_signal.classify') as call:r.decide(o);call.assert_not_called()
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'production';p.mkdir();r=official_runner.RuntimeAgent(a,{**cfg,'LLM_BASE_URL':'https://example.invalid'},p)
   with patch('llm_signal.classify') as call:
    with self.assertRaises(official_runner.AutomationError):r.decide(o)
    call.assert_not_called()
 def test_all_fixed_period_decisions_match_selected_research_candidate(self):
  for scenario in ['complete_11_sessions','15_sessions_one_round_cancelled','actual_validation_dates_replay']:
   files=[NEW/'experiments'/scenario/v/'ledger.json' for v in ['riskmatchedtree_h35_b25_matched','runtime_selected_deterministic','runtime_selected_llm']];rows=[json.loads(p.read_text()) for p in files];self.assertEqual(len(rows[0]),len(rows[1]));self.assertEqual(len(rows[1]),len(rows[2]))
   for original,runtime,llm in zip(*rows):
    self.assertEqual(original['round_id'],runtime['round_id']);self.assertEqual(original['action'],runtime['action']);self.assertEqual(runtime['action'],llm['action'])
    if 'weights' in original and original['weights'] is not None:
     np.testing.assert_allclose(list(original['weights'].values()),list(runtime['weights'].values()),rtol=0,atol=1e-10);self.assertEqual(runtime['weights'],llm['weights'])
    if 'shares' in original:np.testing.assert_allclose(original['shares'],runtime['shares'],rtol=0,atol=1e-7);np.testing.assert_allclose(runtime['shares'],llm['shares'],rtol=0,atol=0)
   for label in ['summary','metrics']:
    ds=[json.loads((p.parent/(label+'.json')).read_text()) for p in files]
    if label=='summary':
     for k in ['cumulative_return','sharpe_ratio','maximum_drawdown','turnover']:self.assertAlmostEqual(ds[0][k],ds[1][k],places=10);self.assertEqual(ds[1][k],ds[2][k])

if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));(NEW/'improvement_tests.json').write_text(json.dumps(dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful(),network_requests=0,real_uploads=0),indent=2)+'\n');sys.exit(0 if result.wasSuccessful() else 1)
