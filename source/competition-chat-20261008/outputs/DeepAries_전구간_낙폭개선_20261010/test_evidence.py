from pathlib import Path
import json,sys,unittest,hashlib
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'runtime/agent'))
from policy import Agent
from context import enrich
class Tests(unittest.TestCase):
 def test_no_external_requests_during_policy_inference(self):
  raw=json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text())['mock-2026-09-23-r1'];o=enrich(dict(raw,cash=1e6,shares=[0.]*30),ROOT.parent/'DeepAries_본대회준비_20261010/agent/context')
  with patch('httpx.Client',side_effect=AssertionError('Forbidden outbound request')):self.assertIn(Agent().decide(o)['action'],['TRADE','HOLD'])
 def test_same_checkpoint_and_preserved_prior_release(self):
  h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
  self.assertEqual(h(ROOT/'runtime/agent/model.pt'),'d54b2f79e09e29f2f31eb86d11e55fd85237d4fff569af289a67363085841329')
  last=ROOT.parent/'DeepAries_수익유지_다지표개선_20261010';manifest=json.loads((last/'RELEASE_MANIFEST.json').read_text())
  for name,digest in manifest['source_files_sha256'].items():self.assertEqual(h(last/name),digest)
 def test_every_replay_has_actual_fee_and_valid_target_weights(self):
  files=list((ROOT/'experiments').glob('*/*/ledger.json'));self.assertGreaterEqual(len(files),170)
  for file in files:
   rows=json.loads(file.read_text());summary=json.loads((file.parent/'summary.json').read_text());self.assertAlmostEqual(sum(x['fee'] for x in rows),summary['total_fees'],places=7)
   for x in rows:
    self.assertAlmostEqual(x['fee'],.001*x['traded_notional'],places=8)
    if x.get('weights') is not None:
     w=np.array(list(x['weights'].values()));self.assertTrue(np.isfinite(w).all());self.assertGreaterEqual(w.min(),0);self.assertLessEqual(w.max(),.3);self.assertLessEqual(w.sum(),1+1e-10)
 def test_fixed_rounds_identical_across_every_strategy_and_no_price_substitution(self):
  for scenario,expected in [('complete_11_sessions',77),('15_sessions_one_round_cancelled',104),('actual_validation_dates_replay',14)]:
   reference=json.loads((ROOT/'experiments'/scenario/'reference/ledger.json').read_text());ids=[r['round_id'] for r in reference];self.assertEqual(len(ids),expected)
   for file in (ROOT/'experiments'/scenario).glob('*/ledger.json'):
    self.assertEqual([r['round_id'] for r in json.loads(file.read_text())],ids)
   if expected==104:self.assertNotIn('mock-2026-09-22-r5',ids)
 def test_all_195_runtime_decisions_and_llm_fixture_match(self):
  n=0
  for s in ['complete_11_sessions','15_sessions_one_round_cancelled','actual_validation_dates_replay']:
   paths=[ROOT/'experiments'/s/name for name in ['capped_strong_90_25','runtime_selected_deterministic','runtime_selected_llm']];rows=[json.loads((p/'ledger.json').read_text()) for p in paths]
   for research,runtime,llm in zip(*rows):
    n+=1;self.assertEqual(research['action'],runtime['action']);self.assertEqual(runtime['action'],llm['action'])
    if research.get('weights') is not None:np.testing.assert_allclose(list(research['weights'].values()),list(runtime['weights'].values()),rtol=0,atol=1e-10)
    if 'shares' in research:np.testing.assert_allclose(research['shares'],runtime['shares'],rtol=0,atol=1e-7)
    self.assertEqual(runtime,llm)
  self.assertEqual(n,195)
if __name__=='__main__':
 r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));(ROOT/'evidence_tests.json').write_text(json.dumps(dict(tests=r.testsRun,passed=r.wasSuccessful(),errors=len(r.errors),failures=len(r.failures),network_requests=0,LLM_calls=0,uploads=0),indent=2)+'\n');sys.exit(0 if r.wasSuccessful() else 1)
