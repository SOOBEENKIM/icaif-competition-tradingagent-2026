"""Independent missing-input, attention and constrained allocation checks."""
from pathlib import Path
import sys,json,unittest,copy
import numpy as np,pandas as pd,torch
from scipy.optimize import minimize,Bounds,LinearConstraint
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime/agent'))
from partial_source import build_partial,SYMBOLS
from aligned_source import build_feature_bars
from partial_graph import PartialGraph,masked_features
from masked_allocation import optimize_proximal

class Tests(unittest.TestCase):
    def fixture(self):
        o=dict(as_of='2026-09-23T14:11:00+00:00',decision_cutoff_utc_exclusive='2026-09-23T14:25:00+00:00',round_number=2,aligned_expected_previous_session='2026-09-22')
        rows=[dict(bar_start_utc=t.isoformat(),open=100.,high=101.,low=99.,close=100.5,volume=10.) for t in pd.date_range('2026-09-23T13:30:00+00:00',periods=30,freq='min')]
        return o,{s:copy.deepcopy(rows) for s in SYMBOLS}
    def test_full_node_contract_equals_original(self):
        o,b=self.fixture();a=build_partial(o,b,np.ones(30)*100);v=build_feature_bars(o,b,np.ones(30)*100,np.ones(30))
        self.assertEqual(a['partial_status'],'ok');np.testing.assert_array_equal(np.asarray(a['partial_intraday'])[:30],np.asarray(v['aligned_intraday'])[:30])
    def test_missing_duplicate_invalid_and_future(self):
        o,b=self.fixture();good=build_partial(o,b,np.ones(30)*100)
        mutations=[lambda rows:rows.pop(10),lambda rows:rows.append(copy.deepcopy(rows[1])),lambda rows:rows[3].update(low=102.),lambda rows:rows[3].update(volume=-1.)]
        for mutate in mutations:
            bad=copy.deepcopy(b);mutate(bad['GS']);a=build_partial(o,bad,np.ones(30)*100)
            self.assertEqual(a['partial_valid_mask'].count(False),1);self.assertFalse(a['partial_valid_mask'][7]);self.assertFalse(a['partial_prices_imputed'])
            for i in range(30):
                if i!=7:self.assertEqual(a['partial_intraday'][i],good['partial_intraday'][i])
        b['AAPL'].append(dict(bar_start_utc='2026-09-23T14:30:00+00:00',open=1e9,high=1e9,low=1e9,close=1e9,volume=1e9))
        self.assertEqual(build_partial(o,b,np.ones(30)*100),good)
    def test_all_missing_is_explicit(self):
        o,_=self.fixture();a=build_partial(o,{},np.ones(30));self.assertEqual(a['partial_status'],'unavailable');self.assertEqual(sum(a['partial_valid_mask']),0)
        with self.assertRaises(ValueError):masked_features(a['partial_intraday'],np.zeros((30,10)),np.zeros((31,20,6)),a['partial_valid_mask'])
    def test_masked_node_poison_and_permutation(self):
        torch.manual_seed(7);m=PartialGraph().eval();x=torch.randn(2,30,65);codes=torch.arange(30)//5;mask=torch.ones((2,30),dtype=torch.bool);mask[:,7]=False;permutation=torch.randperm(30)
        with torch.inference_mode():
            a=m(x,codes,mask);z=x.clone();z[:,7]=1e6;b=m(z,codes,mask);p=m(x[:,permutation],codes[permutation],mask[:,permutation])
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6);torch.testing.assert_close(a[:,permutation],p,rtol=1e-5,atol=1e-6)
        self.assertEqual(float(a[:,7].abs().max()),0.)
    def test_variable_caps_against_independent_solver(self):
        rng=np.random.default_rng(8)
        for _ in range(16):
            raw=rng.normal(size=(30,30));cov=raw@raw.T*.00002+np.eye(30)*.00005;mu=rng.uniform(-.001,.008,30);cur=np.zeros(30);caps=rng.choice([0.,.1,.3],30);budget=.9;risk=4.
            w,d=optimize_proximal(mu,cov,cur,risk,budget,0.,caps)
            fit=minimize(lambda z:-mu@z+.5*risk*z@cov@z+.001*z.sum(),np.zeros(30),jac=lambda z:-mu+risk*cov@z+.001,method='SLSQP',bounds=Bounds(np.zeros(30),caps),constraints=[LinearConstraint(np.ones((1,30)),-np.inf,budget)],options=dict(ftol=1e-13,maxiter=1000))
            self.assertTrue(fit.success);self.assertIsNotNone(w);self.assertLessEqual(float(np.max(w-caps)),1e-10)
            self.assertLessEqual(abs((-mu@w+.5*risk*w@cov@w+.001*w.sum())-fit.fun),1e-9)
            post=1-d['estimated_fee_fraction'];self.assertAlmostEqual(post+.001*np.abs(w*post-cur).sum(),1.,places=12)

if __name__=='__main__':
    torch.set_num_threads(4);r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    (ROOT/'PARTIAL_PIPELINE_VERIFICATION.json').write_text(json.dumps(dict(status='PASS' if r.wasSuccessful() else 'FAIL',tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),real_uploads=0,network_requests=0),indent=2)+'\n');raise SystemExit(not r.wasSuccessful())
