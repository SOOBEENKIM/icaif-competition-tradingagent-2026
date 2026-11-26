"""격리된 합성 대기/재개 회귀 검증. 실제 연구 실험을 실행하지 않는다."""
import hashlib, io, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'remote-service'))
from evidence_gate import EvidenceGate, WAIT, latest_supervisor_record, MAX_ARTIFACT
import service

def record(cid='verified-wait', request=True, complete=True):
    decision={'requested_supervisor_state': WAIT, 'next_action':'새 훈련 근거 전에는 대기'} if request else {'verdict':'hold'}
    return {'cycle_id':cid,'exit_code':0,'completed_review_cycle':complete,'preservation_passed':True,'leftover_gpu_pids':[], 'contract_audit':{'status':'RESEARCH_ONLY','decision':decision},'decision':decision}

class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.lab=self.root/'lab/trading-lab'
        (self.lab/'service').mkdir(parents=True);(self.lab/'remote-setup').mkdir()
        self.art=self.lab/'research-evidence/artifacts';self.art.mkdir(parents=True)
        self.req=self.lab/'research-evidence/requests';self.req.mkdir()
        self.g=EvidenceGate(self.root,lambda:'2026-10-11T00:00:00+00:00')

    def publish(self, name='fresh', body='새 훈련 구간의 독립적 신호 기여 분석 결과', **updates):
        p=self.art/(name+'.txt');p.write_text(body)
        d={'schema_version':1,'evidence_id':name,'reason':'이전 목적 항 분석에서 없었던 독립 훈련 근거가 추가되어 재검토를 요청합니다.', 'scope':'training_only_or_public_research','paid_api_krw':0,'closed_test_periods':['2025'],'artifacts':[{'path':str(p.relative_to(self.root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'kind':'training_analysis'}]}
        d.update(updates);q=self.req/(name+'.json');q.write_text(json.dumps(d));return q,d

    def test_verified_wait_survives_restart(self):
        self.g.observe(record());self.assertTrue(EvidenceGate(self.root,lambda:'now').waiting)
        self.assertIsNone(self.g.preview())

    def test_unverified_does_not_latch(self):
        self.g.observe(record(complete=False));self.assertFalse(self.g.waiting)

    def test_baseline_existing_artifact_cannot_wake(self):
        self.publish();self.g.observe(record());self.assertIsNone(self.g.preview())

    def test_new_fact_can_wake_once_even_after_restart(self):
        self.g.observe(record());self.publish();c=self.g.preview();self.assertIsNotNone(c)
        self.g.reserve(c,'wake-1');self.assertIsNone(EvidenceGate(self.root,lambda:'now').preview())
        self.g.observe(record('wake-1',request=False));self.assertTrue(self.g.waiting)
        self.assertEqual(self.g.data['last_claim']['status'],'completed');self.assertIsNone(self.g.preview())

    def test_renamed_or_reworded_request_cannot_reuse_content(self):
        self.g.observe(record());self.publish();self.g.reserve(self.g.preview(),'wake')
        self.publish(name='renamed',reason='다른 설명을 붙였지만 동일 내용이므로 재개해서는 안 되는 검증입니다.')
        self.assertIsNone(self.g.preview())

    def test_new_content_after_previous_claim_can_wake(self):
        self.g.observe(record());self.publish();self.g.reserve(self.g.preview(),'wake')
        self.publish(name='next',body='이전과 다른 독립 훈련 구간 실측 근거');self.assertIsNotNone(self.g.preview())

    def test_old_wait_record_never_rolls_back_release_cycle(self):
        self.g.observe(record());self.publish();self.g.reserve(self.g.preview(),'new-cycle')
        self.g.observe(record('new-cycle',request=False))
        restored=EvidenceGate(self.root,lambda:'now');restored.observe(record())
        self.assertEqual(restored.data['source_cycle_id'],'new-cycle')
        self.assertIsNone(restored.preview())

    def test_file_changes_after_preview_not_reserved(self):
        self.g.observe(record());self.publish();c=self.g.preview()
        (self.art/'fresh.txt').write_text('게시 해시와 다른 자료')
        with self.assertRaises(ValueError):self.g.reserve(c,'wake')
        self.assertEqual(self.g.data['consumed_digests'],[])

    def test_bad_hash_stays_waiting(self):
        self.g.observe(record());q,d=self.publish();d['artifacts'][0]['sha256']='0'*64;q.write_text(json.dumps(d))
        self.assertIsNone(self.g.preview());self.assertTrue(self.g.last_errors)

    def test_operational_state_cannot_wake(self):
        self.g.observe(record());q,d=self.publish();d['artifacts'][0]['path']='lab/trading-lab/service/state.json';q.write_text(json.dumps(d))
        self.assertIsNone(self.g.preview())

    def test_traversal_cannot_wake(self):
        self.g.observe(record());q,d=self.publish();d['artifacts'][0]['path']='lab/trading-lab/research-evidence/artifacts/../requests/fresh.json';q.write_text(json.dumps(d))
        self.assertIsNone(self.g.preview())

    def test_final_symlink_cannot_wake(self):
        self.g.observe(record());self.publish();p=self.art/'fresh.txt';raw=p.read_bytes();p.unlink()
        out=self.root/'outside.txt';out.write_bytes(raw);p.symlink_to(out);self.assertIsNone(self.g.preview())

    def test_parent_symlink_cannot_wake(self):
        self.g.observe(record());self.publish();outside=self.root/'moved';self.art.rename(outside);self.art.symlink_to(outside,target_is_directory=True)
        self.assertIsNone(self.g.preview())

    def test_fifo_cannot_block(self):
        self.g.observe(record());self.publish();p=self.art/'fresh.txt';p.unlink();os.mkfifo(p)
        self.assertIsNone(self.g.preview())

    def test_oversize_cannot_wake(self):
        self.g.observe(record());self.publish(body='x'*(MAX_ARTIFACT+1));self.assertIsNone(self.g.preview())

    def test_api_or_test_scope_cannot_wake(self):
        self.g.observe(record());self.publish(paid_api_krw=1);self.assertIsNone(self.g.preview())
        self.publish(closed_test_periods=[]);self.assertIsNone(self.g.preview())

    def test_known_secret_rejected(self):
        self.g.observe(record());self.publish(body='sk-'+ 'A'*32);self.assertIsNone(self.g.preview())

    def test_corrupt_gate_fails_closed(self):
        self.g.path.write_text('not JSON')
        with self.assertRaises(ValueError):EvidenceGate(self.root,lambda:'now')

    def setup_service(self, active=None):
        (self.lab/'remote-setup/AUTO_REPEAT_PROMPT_KO.txt').write_text('합성 회귀 검증용 프롬프트')
        service.write(self.lab/'service/control.json',{'enabled':True,'paid_api_krw':0,'auto_promote':False,'cycle_interval_seconds':300,'max_cycle_seconds':1800,'max_concurrent_gpu_jobs':4,'max_job_seconds':600})
        service.write(self.lab/'service/state.json',{'cycle':6,'last_result':record(),'active_codex_pid':active})

    def test_waiting_service_never_calls_codex_or_gpu_and_keeps_pid(self):
        self.setup_service(active=424245)
        with patch.object(sys,'argv',['service.py','--root',str(self.root),'--once']), patch.object(service.subprocess,'run',side_effect=AssertionError('Codex 금지')), patch.object(service.subprocess,'Popen',side_effect=AssertionError('실행 금지')), patch.object(service,'gpu_children',side_effect=AssertionError('GPU 탐색 금지')):
            service.main()
        s=service.read(self.lab/'service/state.json');self.assertEqual(s['status'],WAIT);self.assertEqual(s['active_codex_pid'],424245)
        self.assertEqual(s['cycle'],6);self.assertIsNone(s['next_cycle_at'])

    def test_history_wait_recovers_behind_failure(self):
        h=self.lab/'service/results.jsonl';h.write_text(json.dumps(record())+'\n'+json.dumps(record('failed',complete=False))+'\n')
        r=latest_supervisor_record(h,None);self.assertEqual(r['cycle_id'],'verified-wait');self.g.observe(r);self.assertTrue(self.g.waiting)

    def test_single_resume_service_integration_and_restart(self):
        self.setup_service();self.g.observe(record());self.publish()
        migration=self.root/'migration';migration.mkdir();service.write(migration/'verification.json',{'status':'PASS'})
        frozen=self.root/'preserved.txt';frozen.write_text('원본 보존');before=service.sha(frozen)
        service.write(migration/'preservation-guard.json',{'entries':{'preserved.txt':before}})
        class Child:
            pid=999999999;returncode=0
            def __init__(self,*a,**k):self.stdin=io.StringIO()
            def poll(self):return 0
        audit={'status':'RESEARCH_ONLY','decision':{'verdict':'hold','improved':False}}
        login=type('Login',(),{'returncode':0,'stdout':'Logged in using ChatGPT','stderr':''})()
        with patch.object(sys,'argv',['service.py','--root',str(self.root),'--once']),patch.object(service.subprocess,'run',return_value=login),patch.object(service.subprocess,'Popen',side_effect=Child) as launched,patch.object(service,'gpu_children',return_value=[]),patch.object(service,'validate_cycle',return_value=audit):service.main()
        self.assertEqual(launched.call_count,1);self.assertEqual(service.sha(frozen),before)
        s=service.read(self.lab/'service/state.json');self.assertEqual(s['cycle'],7);self.assertEqual(s['status'],WAIT)
        with patch.object(sys,'argv',['service.py','--root',str(self.root),'--once']),patch.object(service.subprocess,'run',side_effect=AssertionError('재시작 대기 중 Codex 금지')),patch.object(service.subprocess,'Popen',side_effect=AssertionError('증거 재사용 금지')):service.main()
        self.assertEqual(service.read(self.lab/'service/state.json')['cycle'],7)

if __name__=='__main__':unittest.main(verbosity=2)
