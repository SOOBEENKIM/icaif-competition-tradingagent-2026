from pathlib import Path
import sys,json,hashlib,unittest
import numpy as np
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent/'DeepAries_추가개선_20261010';WS=ROOT.parents[1]
sys.path.insert(0,str(OLD.parent/'DeepAries_본대회준비_20261010/agent'))
from linear_head import features
import importlib.util
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location("exact_new_candidate_policy",ROOT/"candidate_policy.py");candidate_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate_module)
CandidateAgent=candidate_module.CandidateAgent

class ContractTests(unittest.TestCase):
    def test_feature_count_and_identity_not_ordinal(self):
        e=np.zeros((31,6));m=np.zeros((30,10));x=np.zeros((31,20,6));f=features(e,m,x)
        self.assertEqual(f.shape,(30,220));np.testing.assert_array_equal(f[:,65:95],np.eye(30))
    def test_feature_inference_does_not_read_future_prices(self):
        from benchmark_inputs import enrich
        raw=next(iter(json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text()).values()));o=enrich(dict(raw,cash=1e6,shares=[0.]*30,decision_clock=0),OLD.parent/'DeepAries_본대회준비_20261010/agent/context')
        a=CandidateAgent('linear_h7_b10_free');plain=a.decide(o)
        changed=dict(o,untrusted_future_prices=[99999.]*30,labels=[-999.]*30)
        other=CandidateAgent('linear_h7_b10_free').decide(changed)
        self.assertEqual(plain['action'],other['action']);self.assertEqual(plain['weights'],other['weights'])
    def test_original_runtime_code_untouched(self):
        manifest=json.loads((OLD/'runtime_build_manifest.json').read_text())
        for name,digest in manifest['files'].items():
            self.assertEqual(hashlib.sha256((OLD/'runtime'/name).read_bytes()).hexdigest(),digest)
    def test_final_refit_targets_before2026_and_selection_before2025(self):
        reports=json.loads((ROOT/'training_results.json').read_text());self.assertEqual(len(reports),3)
        for r in reports:
            self.assertLess(r['training_last_target'],'2026-01-01');self.assertFalse(r['unseen_2026_labels_used_in_fit']);self.assertEqual(r['feature_count'],220)
    def test_summaries_exist_for_all_fixed_comparisons(self):
        plan=json.loads((ROOT/'experiment_plan.json').read_text())
        import importlib.util
        spec=importlib.util.spec_from_file_location('exact_local_evaluator',ROOT/'evaluate_candidates.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);VARIANTS=mod.VARIANTS
        for n in VARIANTS:
            for period in plan['fixed_scenarios']:
                f=ROOT/'experiments'/period/n/'summary.json';self.assertTrue(f.exists(),str(f));self.assertEqual(json.loads(f.read_text())['uploads'],0)
    def test_aligned_neural_and_tree_training_has_no2026_labels(self):
        for name,field in [('aligned_training_results.json','training_last_target'),('aligned_net_training_results.json','train_last_target'),('market_training_results.json','training_last_target')]:
            for r in json.loads((ROOT/name).read_text()):
                self.assertLess(r[field],'2026-01-01');self.assertLess(r['last_selection_target'],'2025-01-01')
    def test_completed_aligned_sources_precede_feature_cutoffs(self):
        import pandas as pd
        d=np.load(ROOT/'aligned_data.npz');valid=d['valid'];times=pd.DatetimeIndex(d['times'][valid]);ends=pd.DatetimeIndex(d['source_ends'][valid]);cutoff=times-pd.to_timedelta(np.where(times.hour==9,20,5),unit='m')
        self.assertTrue((ends<cutoff).all());self.assertTrue((ends<=times-pd.Timedelta(minutes=30)).all());self.assertTrue((ends[times.hour==9].normalize()<times[times.hour==9].normalize()).all())
    def test_label_endpoints_follow_calendar_not_array_shift(self):
        from aligned_labels import target
        d=np.load(ROOT/'aligned_data.npz');calendar=np.load(WS/'work/deeparies_joint_v2/data.npz')['days'].tolist();ix={v:i for i,v in enumerate(calendar)}
        for h in [7,35]:
            _,valid,end=target(d,h)
            for start,last in zip(d['days'][valid],end[valid]):self.assertEqual(ix[last]-ix[start],h//7)
    def test_zero_alpha_returns_original_decision_exactly(self):
        from benchmark_inputs import enrich
        raw=next(iter(json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text()).values()));o=enrich(dict(raw,cash=1e6,shares=[0.]*30,decision_clock=0),OLD.parent/'DeepAries_본대회준비_20261010/agent/context')
        base=CandidateAgent('current_verified_candidate').decide(o);a=CandidateAgent('aligned_h7_b25_matched');a.head.predict=lambda o:np.zeros(30);new=a.decide(o)
        self.assertEqual(base['action'],new['action']);self.assertEqual(base['weights'],new['weights'])
    def test_neural_attention_correction_does_not_use_injected_future_labels(self):
        from benchmark_inputs import enrich
        raw=next(iter(json.loads((WS/'work/deeparies_joint_v2/mock/snapshots.json').read_text()).values()));o=enrich(dict(raw,cash=1e6,shares=[0.]*30,decision_clock=0),OLD.parent/'DeepAries_본대회준비_20261010/agent/context')
        a=CandidateAgent('alignednet_h35_b25_free').decide(o);b=CandidateAgent('alignednet_h35_b25_free').decide(dict(o,labels=[999.]*30,untrusted_future_prices=[99999.]*30))
        self.assertEqual(a['action'],b['action']);self.assertEqual(a['weights'],b['weights'])

if __name__=='__main__':
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests));(ROOT/'contract_tests.json').write_text(json.dumps(dict(passed=r.wasSuccessful(),tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),LLM_calls=0,uploads=0),indent=2)+'\n');sys.exit(0 if r.wasSuccessful() else 1)
