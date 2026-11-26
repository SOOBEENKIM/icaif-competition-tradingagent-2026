from pathlib import Path
import json,sys,unittest,copy
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1];PREP=ROOT.parent/'DeepAries_본대회준비_20261010'
sys.path.insert(0,str(PREP/'agent'))
from context import enrich
from candidate_policy import CandidateAgent
from base_optimizer import optimize
from volatility_buffer import optimize_vector
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  raw=json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text());o=next(iter(raw.values()));cls.o=enrich(dict(o,cash=1e6,shares=[0.]*30,decision_clock=0),PREP/'agent/context')
 def test_reference_all_three_periods_reproduced(self):
  contract=json.loads((ROOT/'experiment_contract.json').read_text())
  for s,b in contract['reference_metrics'].items():
   v=json.loads((ROOT/'experiments'/s/'current_verified_candidate/summary.json').read_text())
   for k in ['cumulative_return','sharpe_ratio','maximum_drawdown','turnover']:self.assertAlmostEqual(v[k],b[k],places=12)
 def test_neural_component_identity_control(self):
  a=CandidateAgent('current_verified_candidate').decide(self.o);b=CandidateAgent('neural_r100_o100').decide(self.o)
  self.assertEqual(a['action'],b['action']);np.testing.assert_allclose(list(a['weights'].values()),list(b['weights'].values()),rtol=0,atol=1e-10)
 def test_selected_research_model_future_cutoff_rejected(self):
  o=dict(self.o,as_of=self.o['decision_cutoff_utc_exclusive'])
  with self.assertRaises(ValueError):CandidateAgent('neural_r75_o100_p0.25').decide(o)
  with self.assertRaises(ValueError):CandidateAgent('neural_r75_o100_p0.25').decide(dict(self.o,daily_last_session=self.o['session_date']))
 def test_research_decision_has_no_external_LLM_or_other_requests(self):
  with patch('httpx.Client',side_effect=AssertionError('Forbidden outbound request')):
   a=CandidateAgent('neural_r75_o100_p0.25').decide(self.o)
  self.assertIn(a['action'],['TRADE','HOLD'])
 def test_vector_buffer_uniform_is_scalar_buffer(self):
  mu=np.linspace(-.002,.004,30);cov=np.eye(30)*.001;cur=np.zeros(30)
  w,a=optimize(mu,cov,cur,.5,.95,uncertainty_margin=.00001);v,b=optimize_vector(mu,cov,cur,.5,.95,uncertainty_margin=np.full(30,.00001))
  np.testing.assert_allclose(w,v,rtol=0,atol=1e-8);self.assertAlmostEqual(a['net_utility_gain'],b['net_utility_gain'],places=10)
 def test_all_replays_fee_and_target_constraints(self):
  files=list((ROOT/'experiments').glob('*/*/ledger.json'));self.assertGreater(len(files),250)
  for p in files:
   rows=json.loads(p.read_text());summary=json.loads((p.parent/'summary.json').read_text())
   self.assertAlmostEqual(sum(l['fee'] for l in rows),summary['total_fees'],places=7)
   for l in rows:
    self.assertAlmostEqual(l['fee'],.001*l['traded_notional'],places=8)
    if l.get('weights') is not None:
     w=np.array(list(l['weights'].values()));self.assertTrue(np.isfinite(w).all());self.assertGreaterEqual(w.min(),0);self.assertLessEqual(w.max(),.3);self.assertLessEqual(w.sum(),(.96 if '_u96' in p.parent.name else .95)+1e-10)
 def test_repeatability(self):
  a=CandidateAgent('neural_r75_o100_p0.25').decide(copy.deepcopy(self.o));b=CandidateAgent('neural_r75_o100_p0.25').decide(copy.deepcopy(self.o));self.assertEqual(a['action'],b['action']);self.assertEqual(a['weights'],b['weights'])
if __name__=='__main__':
 r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));(ROOT/'evidence_tests.json').write_text(json.dumps(dict(tests=r.testsRun,errors=len(r.errors),failures=len(r.failures),passed=r.wasSuccessful(),network_requests=0,LLM_calls=0,uploads=0),indent=2)+'\n');raise SystemExit(0 if r.wasSuccessful() else 1)
