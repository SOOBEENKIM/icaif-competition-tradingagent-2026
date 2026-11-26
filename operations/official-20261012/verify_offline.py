"""기존 운영 회귀 검사와 0원 경로를 네트워크 없이 검증한다."""
import datetime as dt
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import Mock, patch

import official_runner as r
from runtime_support import HERE, ASSET, STATE, IDENTITY, verify_preservation
from policy import trend_gate
from llm_signal import market_facts, PROMPT


class ZeroCostTests(unittest.TestCase):
    def test_no_paid_call_even_with_config_and_existing_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/'llm_cache').mkdir()
            (folder/'llm_cache/2026-10-12.json').write_text('{"status":"ok"}')
            agent=Mock()
            with patch('llm_signal.classify', side_effect=AssertionError('유료 호출 차단')):
                r.RuntimeAgent(agent, {'OPENAI_API_KEY':'test-only'}, folder,
                               llm_requests_enabled=True).decide({'session_date':'2026-10-12'})
            signal=agent.decide.call_args.args[0]['llm_signal']
            self.assertEqual(signal, {'status':'fallback','reason':'zero_cost_deterministic_policy'})

    def test_27_patterns_match_valid_llm_gate(self):
        for signs in itertools.product((-0.1,0.,0.1), repeat=3):
            m=r.np.zeros((30,10));m[:,:3]=signs
            o={'joint_metadata':m.tolist(),'as_of':'2026-10-12T11:00:00+00:00'}
            facts=market_facts(o);assets=[]
            for i, fact in enumerate(facts):
                p=fact['facts'][f'a{i}_sign_pattern']
                regime={'PPP':'stable_trend','NNN':'stable_trend','NPP':'reversal','PNN':'reversal'}.get(p,'unclear')
                confidence='low' if 'Z' in p else 'high' if regime!='unclear' else 'medium'
                assets.append({'asset_id':i,'regime':regime,'confidence':confidence,
                               'evidence_ids':[f'a{i}_m{k}' for k in (5,20,60)]})
            signal={'status':'ok','assets':assets,'as_of':o['as_of'],
                    'input_sha256':hashlib.sha256(json.dumps(facts,separators=(',',':')).encode()).hexdigest(),
                    'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest()}
            a,detail=trend_gate(dict(o,llm_signal=signal))
            b,_=trend_gate(dict(o,llm_signal={'status':'fallback','reason':'zero_cost_deterministic_policy'}))
            self.assertEqual(detail['llm_status'],'validated')
            self.assertTrue(r.np.array_equal(a,b))

    def test_incomplete_readiness_blocks_production(self):
        incomplete = {'candidate_identity': IDENTITY,
                      'deployment_identity': r.deployment_identity(),
                      'offline_verified': False}
        with patch.object(Path, 'read_text', return_value=json.dumps(incomplete)):
            with self.assertRaises(r.AutomationError):
                r.check_release()

    def test_original_candidate_identity_unchanged(self):
        self.assertEqual(verify_preservation(),71)
        agent=r.preserved.LiveAgent(r.CANDIDATE)
        self.assertEqual(agent.policy.artifact_identity(), IDENTITY)


def main():
    spec=importlib.util.spec_from_file_location('preserved_runner_tests',r.ROOT/'test_official_runner.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(old.Tests),
                              unittest.defaultTestLoader.loadTestsFromTestCase(ZeroCostTests)])
    with patch.object(socket.socket,'connect',side_effect=AssertionError('오프라인 검사 네트워크 차단')):
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    report={'status':'통과' if result.wasSuccessful() else '실패','tests':result.testsRun,
            'failures':len(result.failures),'errors':len(result.errors),
            'paid_api_calls':0,'real_uploads':0,'network_requests':0,
            'candidate_identity':IDENTITY,'deployment_identity':r.deployment_identity(),
            'checked_at_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
    (STATE/'offline-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':
    raise SystemExit(main())
