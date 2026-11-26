"""State recovery, uncertainty activation and all-period promotion gates."""
from pathlib import Path
import sys,json,copy,unittest,tempfile
import numpy as np
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent;NEW=ROOT.parent;WS=NEW.parents[1]
PREP=NEW.parent/'DeepAries_본대회준비_20261010'
sys.path.insert(0,str(ROOT/'agent'))
from policy import Agent,SYMBOLS
from context import enrich
from startup_allocation import optimize_proximal
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.raw=json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text())
 def obs(self,rid,cash=1e6,shares=None):
  return enrich(dict(self.raw[rid],cash=cash,shares=shares or [0.]*30,decision_clock=int(rid[-1])),PREP/'agent/context')
 def test_actual_initialization_and_recovered_next_decision_match(self):
  a=Agent();o=self.obs('mock-2026-09-23-r1');answer=a.decide(o);state=json.loads(json.dumps(a.startup_state))
  self.assertTrue(state['uncertain']);self.assertLess(state['consensus_proposed_mass'],state['initial_proposed_mass']*2/3)
  weights=np.array([answer['weights'][s] for s in SYMBOLS]);self.assertLessEqual(weights.max(),.25);self.assertLessEqual(weights.sum(),.9)
  post=1e6/(1+.001*weights.sum());q=(weights*post/np.array(o['known_prices'])).tolist();cash=post*(1-weights.sum())
  second=self.obs('mock-2026-09-23-r2',cash,q);b=Agent();b.startup_state=state;b.peak=a.peak;b.first=a.first;b.next_clock=a.next_clock
  x=a.decide(second);y=b.decide(second);self.assertEqual(x['action'],y['action']);self.assertEqual(x['weights'],y['weights']);self.assertEqual(a.startup_state,b.startup_state)
 def test_residual_confirmation_expires_only_on_completed_daily_update(self):
  a=Agent();first=a.decide(self.obs('mock-2026-09-23-r1'));nextday=a.decide(self.obs('mock-2026-09-24-r1'))
  self.assertTrue(first['detail']['startup_forecast_adjustment']);self.assertFalse(nextday['detail']['startup_forecast_adjustment']);self.assertEqual(nextday['detail']['actual_asset_cap'],.25)
 def test_low_initial_concentration_retains_original_policy_budget(self):
  a=Agent();answer=a.decide(self.obs('mock-2026-09-17-r1'));self.assertFalse(a.startup_state['uncertain']);self.assertEqual(answer['detail']['actual_stock_budget_limit'],.949);self.assertEqual(answer['detail']['actual_asset_cap'],.3)
 def test_agreeing_forecast_allocations_do_not_trigger_uncertain_mode(self):
  w=np.zeros(30);w[:3]=.3
  with patch('policy.optimize_proximal',return_value=(w,{'net_utility_gain':.001})):
   a=Agent();a.decide(self.obs('mock-2026-09-23-r1'));self.assertFalse(a.startup_state['uncertain'])
 def test_invested_account_without_state_is_rejected(self):
  o=self.obs('mock-2026-09-23-r1',900000.,[1.]*30)
  with self.assertRaisesRegex(ValueError,'restore the checkpoint'):Agent().decide(o)
 def test_future_and_invalid_recovery_state_is_rejected(self):
  o=self.obs('mock-2026-09-23-r1')
  for state in [dict(schema=2,uncertain=True,initialization_daily_last_session='2026-09-22',observed_as_of=o['as_of']),dict(schema=1,uncertain='true',initialization_daily_last_session='2026-09-22',observed_as_of=o['as_of']),dict(schema=1,uncertain=True,initialization_daily_last_session='2026-10-01',observed_as_of=o['as_of']),dict(schema=1,uncertain=True,initialization_daily_last_session='2026-09-22',observed_as_of='2027-01-01T00:00:00Z')]:
   a=Agent();a.startup_state=state
   with self.assertRaises(ValueError):a.decide(o)
 def test_lower_cap_solver_validates_limits_and_stationarity(self):
  mu=np.linspace(.0001,.004,30);cov=np.eye(30)*.0004
  for cap in [.2,.25,.3]:
   w,d=optimize_proximal(mu,cov,np.zeros(30),.5,.9,asset_cap=cap);self.assertLessEqual(w.max(),cap);self.assertLessEqual(w.sum(),.9+1e-12);self.assertLess(d['proximal_stationarity_residual'],1e-10)
  for cap in [-1,0,.31]:
   with self.assertRaises(ValueError):optimize_proximal(mu,cov,np.zeros(30),.5,.9,asset_cap=cap)
 def test_promotion_floors_in_every_fixed_period_and_old_drawdown_target(self):
  periods=json.loads((NEW.parent/'DeepAries_수익유지_다지표개선_20261010/BEFORE_AFTER.json').read_text())['periods']
  for row in periods:
   selected=json.loads((NEW/'experiments'/row['scenario']/'runtime_selected_deterministic/summary.json').read_text());reference=row['selected']
   for k in ['cumulative_return','sharpe_ratio']:self.assertGreaterEqual(selected[k]+1e-10,reference[k])
   for k in ['maximum_drawdown','turnover']:self.assertLessEqual(selected[k],reference[k]+1e-10)
  s=json.loads((NEW/'experiments/complete_11_sessions/runtime_selected_deterministic/summary.json').read_text());self.assertLess(s['maximum_drawdown'],.012910083905728698)
  s=json.loads((NEW/'experiments/15_sessions_one_round_cancelled/runtime_selected_deterministic/summary.json').read_text());self.assertGreaterEqual(s['average_stock_exposure']+1e-12,.8244279937888718)
if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));(NEW/'startup_tests.json').write_text(json.dumps(dict(tests=result.testsRun,passed=result.wasSuccessful(),failures=len(result.failures),errors=len(result.errors),network_requests=0,uploads=0),indent=2)+'\n');sys.exit(0 if result.wasSuccessful() else 1)
