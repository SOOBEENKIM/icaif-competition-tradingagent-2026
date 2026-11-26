from pathlib import Path
import copy,hashlib,json,tempfile,unittest
from unittest.mock import Mock,patch
import numpy as np,pandas as pd
import official_runner as runner
from policy import Agent,SYMBOLS
from forecast_features import build_feature_bars,from_runtime_sources
from forecast_summary_features import features
from base_optimizer import optimize
from sklearn.covariance import LedoitWolf
import live

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=runner.ROOT.parent;ws=root.parents[1]
        from context import enrich
        from replay_fixture import enrich_fixture
        raw=json.loads((ws/'work/deeparies_joint_v2/mock/snapshots.json').read_text())
        raw=next(o for o in raw.values() if o['session_date']=='2026-09-23' and o['round_number']==1)
        cls.o=enrich_fixture(enrich(dict(raw,cash=1e6,shares=[0.]*30,decision_clock=0),runner.ROOT/'agent/context'))
        assert cls.o['aligned_status']=='ok'
    def test_tree_units_and_same_current_account_exposure_reference(self):
        a=Agent();o=copy.deepcopy(self.o);base=super(Agent,a).decide(o)
        a=Agent();answer=a.decide(o)
        f=features(o['aligned_intraday'],o['joint_metadata'],o['deep_X']);spec=a.expert
        p=spec['model'].predict(f)*spec['target_scale']*spec['calibration_beta']/5.;alpha=p-p.mean()
        mu=np.expm1(np.log1p(base['detail']['predicted_returns'])+.25*alpha)
        np.testing.assert_allclose(answer['detail']['predicted_returns'],mu,rtol=0,atol=0)
        cov=.75*a.original_covariance/20+.25*LedoitWolf().fit(np.asarray(o['recent_daily_returns'])[-126:]).covariance_
        reference,_=optimize(np.array(base['detail']['predicted_returns']),cov,np.zeros(30),4.,.95)
        self.assertEqual(answer['action'],'TRADE')
        self.assertAlmostEqual(sum(answer['weights'].values()),reference.sum(),places=9)
        self.assertLessEqual(max(answer['weights'].values()),.3+1e-10)
    def test_missing_aligned_data_falls_back_to_same_risk_core(self):
        config=Agent().config;core=Agent(config={**config,'forecast_kind':'none','forecast_blend':0.,'allocation_mode':'free'})
        o={k:v for k,v in self.o.items() if not k.startswith('aligned_')};new=Agent().decide(o);base=core.decide(o)
        self.assertEqual(new['action'],base['action']);self.assertEqual(new['weights'],base['weights'])
        self.assertEqual(new['detail']['aligned_status'],'fallback')
    def test_raw_sources_are_bound_by_runtime_and_late_receipt_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);agent=Mock();wrapped=runner.RuntimeAgent(agent,{},p,llm_requests_enabled=False)
            self.assertEqual(agent.source_folder,p/'source');self.assertEqual(agent.context_folder,p/'context')
            (p/'source').mkdir();o=self.o
            (p/'source'/(o['round_id']+'_AAPL.json')).write_text(json.dumps(dict(symbol='AAPL',received_at_utc=(pd.Timestamp(o['as_of'])+pd.Timedelta(seconds=1)).isoformat(),bars=[])))
            q=from_runtime_sources(o,p/'source',p/'context');self.assertEqual(q['aligned_reason'],'late_source_receipt')
    def test_bad_and_future_aligned_fixtures_cannot_be_used(self):
        for update in [{'aligned_source_ends_utc':[self.o['decision_cutoff_utc_exclusive']]*30},{'aligned_intraday':[[float('nan')]*6]*31},{'aligned_volume_contract':'old daily denominator'}]:
            with self.assertRaises(ValueError):Agent().decide({**self.o,**update})
    def test_volume_formula_and_duplicate_missing_and_invalid_rejection(self):
        o=dict(round_number=2,as_of='2026-09-17T14:17:00Z',decision_cutoff_utc_exclusive='2026-09-17T14:25:00Z')
        rows=[dict(bar_start_utc=t.isoformat(),open=100.,high=101.,low=99.,close=100.2,volume=10.) for t in pd.date_range('2026-09-17T13:30:00Z',periods=30,freq='min')];bars={s:copy.deepcopy(rows) for s in SYMBOLS}
        a=build_feature_bars(o,bars,np.full(30,100.),np.zeros(30));b=build_feature_bars(o,bars,np.full(30,100.),np.full(30,1e20));self.assertEqual(a,b);self.assertAlmostEqual(a['aligned_intraday'][0][3],np.log1p(300)/20,places=7)
        for kind in ['duplicate','missing','invalid']:
            bad=copy.deepcopy(bars)
            if kind=='duplicate':bad['AAPL'].append(copy.deepcopy(rows[0]))
            elif kind=='missing':bad['AAPL'].pop()
            else:bad['AAPL'][0]['low']=102.
            self.assertEqual(build_feature_bars(o,bad,np.full(30,100.),np.zeros(30))['aligned_status'],'fallback')
    def test_new_expert_bytes_are_in_immutable_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'model.pt').write_bytes(b'model-fixture');(p/'model_config.json').write_text('{}');(p/'correction_tree_h35.joblib').write_bytes(b'expert-fixture');(p/'policy.py').write_text('# fixture')
            with patch.object(live,'ROOT',p):
                old=live.public_model_identity('test');(p/'correction_tree_h35.joblib').write_bytes(b'changed-expert');self.assertNotEqual(old,live.public_model_identity('test'))
                s=Mock();a=Mock();f=Mock()
                with self.assertRaises(runner.AutomationError):live.run_once(s,a,f,{'policy':'test','model_identity':old},p,False)
                s.schedule.assert_not_called();f.snapshot.assert_not_called()
    def test_shared_llm_ledger_prevents_new_version_quota_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);ledger=p/'shared.json';ledger.write_text(json.dumps({'days':{str(i):{} for i in range(15)}}));a=Mock();a.config={'llm_enabled':True};wrapper=runner.RuntimeAgent(a,{},p/'production',shared_llm_ledger=ledger)
            o=dict(self.o,session_date='2026-10-12',decision_cutoff_utc_exclusive=(pd.Timestamp.now(tz='UTC')+pd.Timedelta(hours=1)).isoformat())
            with patch('llm_signal.classify') as call:wrapper.decide(o);call.assert_not_called()
            self.assertEqual(a.decide.call_args.args[0]['llm_signal']['reason'],'daily_LLM_call_already_reserved')

if __name__=='__main__':
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));(runner.ROOT.parent/'forecast_runtime_tests.json').write_text(json.dumps(dict(tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),passed=r.wasSuccessful(),network_calls=0,uploads=0,LLM_calls=0),indent=2)+'\n');raise SystemExit(0 if r.wasSuccessful() else 1)
