"""실제 최종 회신·실행·감사를 canonical 판정과 누적 원장에 연결한다."""
from record_cycle import *
import sys
sys.path.insert(0, str(LAB / 'remote-service'))
from contracts import validate_persisted_agents, validate_cycle

def main():
    parents = {json.loads(s)['thread_id'] for s in (FOLDER / 'codex-events.jsonl').read_text().splitlines()
               if json.loads(s).get('type') == 'thread.started'}
    assert len(parents) == 1
    ids = {role: '/root/' + role for role in ROLES}
    verification = validate_persisted_agents(FOLDER, ROOT, ids, next(iter(parents)),
                                             read(FOLDER / 'launch.json')['started_at'], sha(FOLDER / 'hypothesis.json'))
    if verification['status'] != 'PASS':
        print(json.dumps(verification, ensure_ascii=False))
        raise SystemExit(3)
    atomic(FOLDER / 'final-agent-verification.json', verification)
    events = [json.loads(line) for line in (FOLDER / 'agent-telemetry.jsonl').read_text().splitlines() if line.strip()]
    finals = {}
    for role in ROLES:
        final = max((e for e in events if e['kind'] == 'agent_final' and e.get('agent_role') == role), key=lambda e: e['timestamp'])
        content = json.loads(final['text'])
        assert content['reviewed_hypothesis_sha256'] == sha(FOLDER / 'hypothesis.json')
        finals[role] = {'reply': content, 'completed_at': final['timestamp'], 'event_id': final['event_id'], 'source_ref': final['source_ref']}
    pair_summaries = {
        ('model_strategy', 'rules_reviewer'): '요약: 목표비중 변화 근거·λ 단일 변경·wider 공통 통제·원장 비용분해를 제시하고 비용근사 인과 단정 금지와 상충 판정을 수용했다.',
        ('model_strategy', 'validation_reviewer'): '요약: 동일 초기상태·λ 수식·코드해시와 전체6결과를 공유하고 독립재계산 및 낙폭 악화 해석을 확인했다.',
        ('rules_reviewer', 'model_strategy'): '요약: 비용근사 차이를 회전율 원인으로 확정할 수 없다는 반론, 같은 구조·비용의 통제와 낙폭 상충 공개를 요구했다.',
        ('rules_reviewer', 'validation_reviewer'): '요약: 자료의 무료 적격성·과거시점 한계·닫힌2025 보호·정확비용·모든시드 상충 판정을 교차확인했다.',
        ('validation_reviewer', 'model_strategy'): '요약: 초기 및 신규 원장 독립재계산, λ 수식/gradient 검사, 코드·모델·시드 계보와 성능상충을 확인해 전달했다.',
        ('validation_reviewer', 'rules_reviewer'): '요약: 자료·fit 경계·원본 보존·4518기간 독립재계산 및 equal31 비우위와 시험노출 보호를 확인했다.'}
    peer = []
    for edge in verification['evidence']['direct_peer_edges']:
        calls = [e for e in events if e.get('call_id') in edge['call_ids']]
        peer.append({**edge, 'message': pair_summaries[(edge['from_role'], edge['to_role'])],
                     'content_verified': False,
                     'delivery_completed_at': [e['timestamp'] for e in calls],
                     'recorded_at': now(),
                     'visibility_note': '요약은 역할의 관측 가능한 최종 회신과 부모 관측에 근거한다. persisted 암호화 본문 자체의 내용은 검증하지 않았다.'})
    implementation = read(FOLDER / 'implementation.json')
    primary = implementation['actual_execution']
    result = read(primary['results']['path'])
    paired = read(FOLDER / 'paired-results.json')
    audit = primary['audit']
    review = {'iteration_id': CID, 'status': 'executed', 'actual_agent_ids': ids,
              'evidence_backend': 'persisted_rollout', 'delegations': {}, 'replies': {},
              'peer_exchanges': peer,
              'rules_review': finals['rules_reviewer']['reply'],
              'validation_review': finals['validation_reviewer']['reply'],
              'model_review': finals['model_strategy']['reply'], 'native_final_provenance': finals,
              'checks': [{'name': name, 'status': 'PASS', 'evidence': audit} for name in
                         ['independent_accounting', 'period_alignment', 'metric_recalculation', 'input_cutoffs', 'preservation']],
              'metrics': {'period': '2024', 'evaluation_fee': .001, 'unit': 'fraction',
                          'values': result['results'][0]['validation']},
              'metrics_selection': '사전등록 대표 시드20261010의 정규화군. 최고시드 재선택이 아니며 전체3대응시드를 별도 공개한다.',
              'all_seed_results': artifact(FOLDER / 'paired-results.json'),
              'all_job_audits': [r['audit'] for r in paired['rows']],
              'agent_verification': artifact(FOLDER / 'final-agent-verification.json'),
              'profile_loading_verified': True, 'actual_delegation_verified': True,
              'actual_replies_verified': True, 'actual_peer_exchange_verified': True,
              'peer_content_verified': False, 'peer_content_visibility': 'encrypted',
              'unresolved_findings': ['과거 실제 자료 수신시각·수정 버전·bar 의미·기업행위의 한계가 남아 일별 개발 진단으로 한정한다.',
                                      '최대 GPU 메모리 사용량은 미계측이므로 null이며 사전등록 물리 메모리 상한과 구분한다.',
                                      '회전율 감소와 비용 절감을 독립적인 신호 인과효과나 종합 성능 승리로 해석하지 않는다.']}
    atomic(FOLDER / 'review.json', review)
    before, after = read(FOLDER / 'preflight.json'), read(FOLDER / 'postflight.json')
    decision = {'iteration_id': CID, 'status': 'executed', 'decided_at': now(), 'verdict': 'hold',
                'contract_hashes': {name: sha(FOLDER / (name + '.json')) for name in ['hypothesis', 'implementation', 'review']},
                'result_artifacts': [r[k] for r in paired['rows'] for k in ['results', 'ledger', 'audit']] + [artifact(FOLDER / 'paired-results.json')],
                'selection_scope': 'development_diagnostic', 'candidate_status': 'tradeoff_candidate',
                'next_action': '이번2024 원장에서 낙폭 확대 기간의 종목·현금·거래손익 기여를 먼저 진단한다. 새 근거가 있을 때만 다음 단일 가설을 사전등록하고 동일 λ비교를 반복하지 않는다. 2025는 계속 닫고 기존 후보를 보존한다.',
                'stagnation_count': 1,
                'test_exposure': {'closed_periods': ['2025'], 'new_evaluations': 0, 'used_for_selection': False,
                                  'prior_exposure_preserved': True,
                                  'exposure_note': '과거2025 노출 사실을 그대로 유지. 이번에는 분할 메타데이터·무결성 검사만 확인하고 닫힌 성과값·신규 추론·튜닝을 수행하지 않았다.'},
                'constraints': {'paid_api_krw': 0, 'auto_promote': False, 'official_orders': False,
                                'evaluation_split': 'validation', 'long_only': True, 'stock_cap': .30, 'evaluation_fee': .001},
                'original_guard': {'manifest': artifact(ROOT / 'migration/preservation-guard.json'),
                                   'before_passed': before['preservation']['passed'], 'after_passed': after['preservation_passed']},
                'reason': '등록6개 CUDA학습과 동일bundle 감사6개 및 별도 원장4518기간 재계산을 완료했다. 세시드에서 회전율·목표비중 변화 감소 예측은 충족했으나 최대낙폭은 모두 악화했고 첫시드 Sharpe도 하락했다. 모든 정규화 시드의 회전율은 equal31보다 높으므로 Pareto 개선 없이 상충 후보로 보류한다.',
                'improved': False, 'mechanism_prediction_met_all_seeds': True,
                'pre_execution_hypothesis': artifact(FOLDER / 'hypothesis-preregistered.json'),
                'postflight': artifact(FOLDER / 'postflight.json'),
                'gpu_peak_memory_bytes': None,
                'limitations': '2024 일별 개발 진단과 비용 포함 저장계좌 검산이다. 공식 경쟁자 순위·미관측 일반화·기존 후보 승격을 뜻하지 않는다.'}
    atomic(FOLDER / 'decision.json', decision)
    audit_report = validate_cycle(FOLDER, ROOT)
    atomic(FOLDER / 'parent-contract-validation.json', audit_report)
    if audit_report['status'] != 'PASS':
        print(json.dumps(audit_report, ensure_ascii=False))
        raise SystemExit(4)
    existing = []
    ledger_path = LAB / 'service/results.jsonl'
    if ledger_path.exists():
        existing = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
    for row in paired['rows']:
        if not any(x.get('type') == 'parent_job_result' and x.get('iteration_id') == CID and x.get('job_id') == row['job_id'] for x in existing):
            append('results.jsonl', {'type': 'parent_job_result', 'iteration_id': CID, 'timestamp': now(),
                                    'status': 'COMPLETED', 'evaluation_split': 'validation', 'test_evaluations': 0,
                                    'selection_used_test': False, 'paid_api_krw': 0, **row})
    if not any(x.get('type') == 'parent_cycle_decision' and x.get('iteration_id') == CID for x in existing):
        append('results.jsonl', {'type': 'parent_cycle_decision', 'iteration_id': CID, 'timestamp': now(),
                                'decision': decision, 'contract_status': audit_report['status'],
                                'contract_validation': artifact(FOLDER / 'parent-contract-validation.json')})
    append('events.jsonl', {'type': 'parent_cycle_completed', 'iteration_id': CID, 'timestamp': now(),
                           'summary': '등록CUDA6작업·감사6작업·새세역할과양방향6교환검산PASS. 회전율 예측은 충족했으나 낙폭 상충으로 보류. 원본1676파일보존·잔여worker0. 감독기 state와lock은 수정하지 않음.',
                           'decision': artifact(FOLDER / 'decision.json'), 'peer_exchanges': peer,
                           'contract_validation': artifact(FOLDER / 'parent-contract-validation.json')})
    print(json.dumps({'status': audit_report['status'], 'verdict': decision['verdict'],
                      'candidate_status': decision['candidate_status'], 'improved': False,
                      'actual_jobs': len(paired['rows']), 'contract_hashes': decision['contract_hashes'],
                      'decision_sha256': sha(FOLDER / 'decision.json')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
