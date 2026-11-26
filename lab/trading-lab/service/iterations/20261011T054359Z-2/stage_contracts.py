"""실제 실행 전 peer 완료를 네 canonical 기록과 화면 단계에 반영한다."""
from cycle_io import *
import sys
sys.path.insert(0, str(LAB / 'remote-service'))
from contracts import validate_cycle

def main():
    verified = read(FOLDER / 'pre-execution-agent-verification.json')
    assert verified['status'] == 'PASS'
    telemetry = [json.loads(s) for s in (FOLDER / 'agent-telemetry.jsonl').read_text().splitlines() if s.strip()]
    finals = {}
    for role in ROLES:
        e = max((e for e in telemetry if e['kind'] == 'agent_final' and e.get('agent_role') == role), key=lambda e: e['timestamp'])
        reply = json.loads(e['text'])
        assert reply['reviewed_hypothesis_sha256'] == sha(FOLDER / 'hypothesis.json')
        finals[role] = reply
    peers = [{**edge, 'message': '요약: 정확 하락구간 귀속·하방 통계와 경로낙폭의 구분·단일 훈련항과 고정 코드·자료/시험 계약을 실제 교환했다.',
              'content_verified': False, 'recorded_at': now(),
              'visibility_note': '역할 회신과 부모 관측 요약이며 암호화된 persisted 본문 내용은 검증하지 않았다.'}
             for edge in verified['evidence']['direct_peer_edges']]
    review = {'iteration_id': CID, 'status': 'research_only', 'actual_agent_ids': IDS,
              'evidence_backend': 'persisted_rollout', 'delegations': {}, 'replies': {},
              'peer_exchanges': peers, 'rules_review': finals['rules_reviewer'],
              'validation_review': finals['validation_reviewer'], 'model_review': finals['model_strategy'],
              'checks': [], 'metrics': None, 'unresolved_findings': ['이번 GPU 실험·결과 검산은 미실행이다.'],
              'agent_verification': artifact(FOLDER / 'pre-execution-agent-verification.json'),
              'execution_stage': '실제 peer 검토·가설 및 코드 동결 완료. GPU 실행 전.',
              **{k: verified['evidence'][k] for k in ('profile_loading_verified','actual_delegation_verified','actual_replies_verified','actual_peer_exchange_verified','peer_content_verified','peer_content_visibility')}}
    write(FOLDER / 'review.json', review)
    g = guard()
    assert g['passed']
    write(FOLDER / 'pre-launch-guard.json', g)
    decision = {'iteration_id': CID, 'status': 'research_only', 'decided_at': now(), 'verdict': 'hold',
                'contract_hashes': {n: sha(FOLDER / (n + '.json')) for n in ('hypothesis','implementation','review')},
                'result_artifacts': [], 'selection_scope': 'development_diagnostic',
                'candidate_status': 'undetermined', 'next_action': '남은 예산과 원본 가드를 확인하고 등록한6개 작업만 승인 wrapper로 실행한 뒤 독립 검산한다.',
                'stagnation_count': 1, 'test_exposure': {'closed_periods': ['2025'], 'new_evaluations': 0,
                    'used_for_selection': False, 'prior_exposure_preserved': True},
                'constraints': {'paid_api_krw': 0, 'auto_promote': False, 'official_orders': False,
                    'evaluation_split': 'validation', 'long_only': True, 'stock_cap': .30, 'evaluation_fee': .001},
                'original_guard': {'manifest': g['manifest'], 'before_passed': True, 'after_passed': True},
                'reason': '세 역할의 새 위임·profile·실제6방향 교환·현재 가설SHA 최종회신을 검산했다. 이번 GPU 실험과 성능 결과는 아직 미실행이다.',
                'improved': False}
    write(FOLDER / 'decision.json', decision)
    report = validate_cycle(FOLDER, ROOT)
    write(FOLDER / 'pre-execution-contract-validation.json', report)
    assert report['status'] == 'RESEARCH_ONLY', report['errors']
    event('실행 전 계약 검산', '세 역할 새 생성·profile·최종회신·6방향 직접교환·현재 가설 SHA 연결 및 코드 계약을 검산했다. persisted 교환 본문은 암호화되어 내용 검증과 구분한다.',
          validation=artifact(FOLDER / 'pre-execution-contract-validation.json'))
    print(json.dumps({'status': report['status'], 'peer_verified': True, 'content_verified': False},ensure_ascii=False))

if __name__ == '__main__':
    main()
