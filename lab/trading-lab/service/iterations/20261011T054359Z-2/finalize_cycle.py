"""새 최종 회신·실제 CUDA 증거·독립 감사를 판정 및 추가 원장에 연결한다."""
from cycle_io import *
import sys
sys.path.insert(0, str(LAB / 'remote-service'))
from contracts import validate_cycle
from verify_agents import verify

def main():
    verified = verify('final-agent-verification.json')
    assert verified['status'] == 'PASS', verified['errors']
    telemetry = [json.loads(s) for s in (FOLDER / 'agent-telemetry.jsonl').read_text().splitlines() if s.strip()]
    finals = {}
    for role in ROLES:
        final = max((e for e in telemetry if e['kind'] == 'agent_final' and e.get('agent_role') == role), key=lambda e: e['timestamp'])
        content = json.loads(final['text'])
        assert content['reviewed_hypothesis_sha256'] == sha(FOLDER / 'hypothesis.json')
        finals[role] = {'reply': content, 'completed_at': final['timestamp'],
                        'event_id': final['event_id'], 'source_ref': final['source_ref']}
    summaries = {
        ('model_strategy','rules_reviewer'): '요약: 위험항 단일 변경·2024 훈련 경계·회계 귀속 한계를 제시하고 하방 통계와 MDD 분리 반론을 수용했다. 실행 후 모든 시드의 수익·회전율 상충과 보류를 확인했다.',
        ('model_strategy','validation_reviewer'): '요약: 초기 현금 해석에서 trough 이후 거래를 제외한 정밀 구간 반론을 수용했다. 동결 코드·기울기·대조 재현과 실행 후 두 예측 및 상충 결과를 교환했다.',
        ('rules_reviewer','model_strategy'): '요약: 기존 λ 재탐색 금지·하방 통계와 경로낙폭의 차이·단일항 및 동일 대조를 확인했다. 현재 결과를 공식 순위나 Pareto 승리로 표현하지 않도록 반론했다.',
        ('rules_reviewer','validation_reviewer'): '요약: raw-only 계보·시점 한계·닫힌2025·fraction^2 정의·고정 계좌와 전체6결과의 감사·상충 판정을 교차 확인했다.',
        ('validation_reviewer','model_strategy'): '요약: 정확 peak부터trough까지 종목손익과 fee를 독립 분해해 공통 현금감소 설명을 반박했다. 실행 후 독립 계좌 재계산과 두 예측 및 수익·거래비용 상충을 확인했다.',
        ('validation_reviewer','rules_reviewer'): '요약: 학습708·개발251의 시점 경계·보존 및 별도 주식/현금/양방향fee/NAV/네지표 검산 결과와 평가 한계를 직접 확인했다.'}
    peers = []
    for edge in verified['evidence']['direct_peer_edges']:
        delivered = [e['timestamp'] for e in telemetry if e.get('call_id') in edge['call_ids']]
        peers.append({**edge, 'message': summaries[(edge['from_role'], edge['to_role'])],
                      'content_verified': False, 'delivery_completed_at': delivered, 'recorded_at': now(),
                      'visibility_note': '실제 도구 전달·최종화 시각을 검산했다. 요약은 관측 가능한 회신에 근거하며 암호화된 persisted 본문 자체는 검증하지 않았다.'})
    paired = read(FOLDER / 'paired-results.json')
    implementation = read(FOLDER / 'implementation.json')
    primary = implementation['actual_execution']
    result = read(primary['results']['path'])
    independent = read(FOLDER / 'validation-execution-audit.json')
    assert independent['status'] == 'PASS'
    after = read(FOLDER / 'postflight.json')
    assert after['passed'] and len(implementation['actual_executions']) == 6
    evidence = verified['evidence']
    review = {'iteration_id': CID, 'status': 'executed', 'actual_agent_ids': IDS,
              'evidence_backend': 'persisted_rollout', 'delegations': {}, 'replies': {}, 'peer_exchanges': peers,
              'rules_review': finals['rules_reviewer']['reply'], 'validation_review': finals['validation_reviewer']['reply'],
              'model_review': finals['model_strategy']['reply'], 'native_final_provenance': finals,
              'checks': [{'name': n, 'status': 'PASS', 'evidence': primary['audit']} for n in
                         ('independent_accounting','period_alignment','metric_recalculation','input_cutoffs','preservation')],
              'metrics': {'period': '2024', 'evaluation_fee': .001, 'unit': 'fraction', 'values': result['results'][0]['validation']},
              'metrics_selection': '사전등록 대표 downside_seed_20261010이다. 전체3개 대응시드를 공개하며 최고시드 재선택이 아니다.',
              'all_seed_results': artifact(FOLDER / 'paired-results.json'),
              'all_job_audits': [r['audit'] for r in paired['rows']],
              'additional_independent_recalculation': artifact(FOLDER / 'validation-execution-audit.json'),
              'agent_verification': artifact(FOLDER / 'final-agent-verification.json'),
              **{k: evidence[k] for k in ('profile_loading_verified','actual_delegation_verified','actual_replies_verified','actual_peer_exchange_verified','peer_content_verified','peer_content_visibility')},
              'unresolved_findings': ['과거 available_at·자료 수정 버전·bar 의미·기업행위 한계가 남는다.',
                                      '실측 GPU 최대 메모리는 미계측이므로 null이다.',
                                      '하방항은 훈련 비용 근사를 사용한다. 저장 exact 계좌의 성과 및 회계 검산과 목적함수 인과 분석은 구분한다.',
                                      '모든 시드에서 위험 감소와 수익·회전율 악화가 상충하며 equal31 네지표 우위가 아니다.']}
    write(FOLDER / 'review.json', review)
    decision = {'iteration_id': CID, 'status': 'executed', 'decided_at': now(), 'verdict': 'hold',
                'contract_hashes': {n: sha(FOLDER / (n + '.json')) for n in ('hypothesis','implementation','review')},
                'result_artifacts': [r[k] for r in paired['rows'] for k in ('results','ledger','audit')]
                    + [artifact(FOLDER / 'paired-results.json'), artifact(FOLDER / 'validation-execution-audit.json')],
                'selection_scope': 'development_diagnostic', 'candidate_status': 'tradeoff_candidate',
                'next_action': '이번2024 원장에서 수익 저하를 추가 수수료와 실제 보유가격손익으로 분리하고 추가 거래의 시점·종목·비중 기여를 진단한다. 새 근거 없이 하방계수를 재탐색하지 않는다. 다음에도 정체하여3회가 되면 문헌·자료·목적·기준 전략 재진단으로 전환한다. 2025는 닫고 기존 후보를 보존한다.',
                'stagnation_count': 2, 'test_exposure': {'closed_periods': ['2025'], 'new_evaluations': 0,
                    'used_for_selection': False, 'prior_exposure_preserved': True,
                    'exposure_note': '기존2025 노출 사실을 유지했다. 이번 신규 평가·추론·튜닝·선택은 없고 구조적 무결성 검사만 수행했다.'},
                'constraints': {'paid_api_krw': 0, 'auto_promote': False, 'official_orders': False,
                    'evaluation_split': 'validation', 'long_only': True, 'stock_cap': .30, 'evaluation_fee': .001},
                'original_guard': {'manifest': artifact(ROOT / 'migration/preservation-guard.json'),
                    'before_passed': read(FOLDER / 'preflight.json')['preservation']['passed'], 'after_passed': after['preservation_passed']},
                'reason': '등록CUDA6작업·같은bundle감사6개·별도수식4518기간 재계산을 완료했다. 대조군은 직전λ=.001의 원장과 비중을 재현했다. 세시드 하방2차모멘트와 최대낙폭 감소 예측은 모두 충족했으나 수익은모두약0.35~0.37%p하락·회전율증가·Sharpe두시드하락이다. 모든 변경군이equal31보다 수익과 회전율에서 열세이므로 상충후보로 보류한다.',
                'improved': False, 'prediction_1_met_all_seeds': paired['prediction_1_met_all_seeds'],
                'prediction_2_met_all_seeds': paired['prediction_2_met_all_seeds'],
                'pre_execution_hypothesis': artifact(FOLDER / 'hypothesis-preregistered.json'),
                'pre_execution_validation': artifact(FOLDER / 'pre-execution-contract-validation.json'),
                'postflight': artifact(FOLDER / 'postflight.json'), 'gpu_peak_memory_bytes': None,
                'limitations': '2024 일별 개발 진단이다. 실행·감사 PASS는 성능 승리·공식 순위·미관측 일반화·후보 승격을 뜻하지 않는다.'}
    assert paired['improved'] is False
    write(FOLDER / 'decision.json', decision)
    report = validate_cycle(FOLDER, ROOT)
    write(FOLDER / 'parent-contract-validation.json', report)
    assert report['status'] == 'PASS', report['errors']
    existing = [json.loads(s) for s in (LAB / 'service/results.jsonl').read_text().splitlines() if s.strip()]
    for row in paired['rows']:
        if not any(x.get('type') == 'parent_job_result' and x.get('iteration_id') == CID and x.get('job_id') == row['job_id'] for x in existing):
            append('results.jsonl', {'type': 'parent_job_result', 'iteration_id': CID, 'timestamp': now(),
                'status': 'COMPLETED', 'evaluation_split': 'validation', 'test_evaluations': 0,
                'selection_used_test': False, 'paid_api_krw': 0, **row})
    if not any(x.get('type') == 'parent_cycle_decision' and x.get('iteration_id') == CID for x in existing):
        append('results.jsonl', {'type': 'parent_cycle_decision', 'iteration_id': CID, 'timestamp': now(),
               'decision': decision, 'contract_status': report['status'],
               'contract_validation': artifact(FOLDER / 'parent-contract-validation.json')})
    event('반복 완료·상충 후보 보류', decision['reason'], decision=artifact(FOLDER / 'decision.json'),
          actual_agent_ids=IDS, peer_exchanges=peers, validation=artifact(FOLDER / 'parent-contract-validation.json'))
    write(FOLDER / 'dashboard-observation.json', {'updated_at': now(), 'iteration_id': CID, 'stage': '실행·독립검산 완료·보류',
          'hypothesis': read(FOLDER / 'hypothesis.json')['hypothesis'], 'gpu_jobs_completed': 6, 'gpu_jobs_running': 0,
          'metrics': review['metrics'], 'all_seed_results': artifact(FOLDER / 'paired-results.json'),
          'agent_evidence': {k: review[k] for k in ('profile_loading_verified','actual_delegation_verified','actual_replies_verified','actual_peer_exchange_verified','peer_content_verified','peer_content_visibility')},
          'decision': artifact(FOLDER / 'decision.json'), 'limitations': decision['limitations']})
    print(json.dumps({'status': report['status'], 'verdict': decision['verdict'],
          'candidate_status': decision['candidate_status'], 'improved': False, 'stagnation_count': 2,
          'actual_jobs': 6, 'decision_sha256': sha(FOLDER / 'decision.json')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
