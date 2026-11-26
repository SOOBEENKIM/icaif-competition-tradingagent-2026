"""실제 persisted 교환과 원장 독립 진단을 연구 전용 판정에 연결한다."""
import sys
from cycle_io import *

sys.path.insert(0, str(LAB / 'remote-service'))
from contracts import validate_cycle, validate_persisted_agents


def main():
    events = [json.loads(x) for x in (FOLDER / 'codex-events.jsonl').read_text().splitlines() if x.strip()]
    parents = {e['thread_id'] for e in events if e.get('type') == 'thread.started'}
    assert len(parents) == 1
    proof = validate_persisted_agents(FOLDER, ROOT, IDS, next(iter(parents)),
             read(FOLDER / 'launch.json')['started_at'], sha(FOLDER / 'hypothesis.json'))
    if proof['status'] != 'PASS':
        print(json.dumps(proof, ensure_ascii=False))
        raise SystemExit(3)
    write(FOLDER / 'final-agent-verification.json', proof)
    telemetry = [json.loads(x) for x in (FOLDER / 'agent-telemetry.jsonl').read_text().splitlines() if x.strip()]
    finals = {}
    for role in ROLES:
        final = max((e for e in telemetry if e['kind'] == 'agent_final' and e.get('agent_role') == role), key=lambda e: e['timestamp'])
        assert final.get('secret_suspected') is False
        reply = json.loads(final['text'])
        assert reply['reviewed_hypothesis_sha256'] == sha(FOLDER / 'hypothesis.json')
        finals[role] = {'reply': reply, 'completed_at': final['timestamp'],
                        'event_id': final['event_id'], 'source_ref': final['source_ref']}
    summaries = {
        ('model_strategy', 'rules_reviewer'): '요약: 기존 결과에 노출된 사후 분해 가설임을 제시하고 USD·fraction·부호·잔차 표시 반론을 수용했다. 새 계수 탐색과 과거 epoch 재선택 없이 연구 전용 재진단에 동의했다.',
        ('model_strategy', 'validation_reviewer'): '요약: 현금 변화의 방향이 세 시드에서 달라 공통 원인으로 확정할 수 없음을 전달했다. 주식×가격 독립 결과 및 보유손익에도 후속 수수료 영향이 포함된다는 반론을 수용했다.',
        ('rules_reviewer', 'model_strategy'): '요약: 사후 진단과 미관측 예측을 구분하고 각 항의 부호·초기 NAV fraction·잔차를 기록하도록 요구했다. 진단을 성능 개선이나 인과효과로 표현하지 않도록 확인했다.',
        ('rules_reviewer', 'validation_reviewer'): '요약: raw-only 계보와 공개무료 규정·닫힌2025·시점 한계를 확인했다. 최종 보고서와 코드 및 기존 입력36개 해시를 대조하고 연구 전용 범위를 확인했다.',
        ('validation_reviewer', 'model_strategy'): '요약: 실현 주식×가격손익·직접 fee의 독립 분해를 전달했다. gross에도 수수료가 후속 투자규모에 미친 영향이 포함되며 세 시드는 독립 시장표본이 아님을 지적했고 모델 담당이 수용했다.',
        ('validation_reviewer', 'rules_reviewer'): '요약: 1506기간 회계·네 지표·train-only scaler·purge 검산과 입력해시를 전달했다. raw에서 파생가격을 새로 구축한 검증은 아니며 역사적 시점 한계가 남음을 확인했다.'}
    peers = []
    for edge in proof['evidence']['direct_peer_edges']:
        peers.append({**edge, 'message': summaries[(edge['from_role'], edge['to_role'])],
            'content_verified': False, 'delivery_completed_at': [e['timestamp'] for e in telemetry if e.get('call_id') in edge['call_ids']],
            'recorded_at': now(), 'visibility_note': '실제 도구 전달·상대·최종화 시각을 검산했다. 요약은 가시적인 역할 회신에 근거하며 암호화된 persisted 메시지 본문 자체는 검증하지 않았다.'})
    report = read(FOLDER / 'independent-diagnostic-v2.json')
    assert report['status'] == 'PASS' and report['prediction_met_all_seeds'] is True
    assert report['script']['sha256'] == sha(FOLDER / 'code/validation_diagnostic.py')
    assert sha(FOLDER / 'code/validation_diagnostic_v1.py') == 'fd179c339269144e8112e0d89720da5905871d69e48b6b4ef34a4ac138f25e5f'
    after = read(FOLDER / 'postflight.json')
    assert after['status'] == 'PASS' and not after['leftover_gpu_workers']
    evidence = proof['evidence']
    keys = ('profile_loading_verified', 'actual_delegation_verified', 'actual_replies_verified',
            'actual_peer_exchange_verified', 'peer_content_verified', 'peer_content_visibility', 'current_cycle_reply_bound')
    review = {'iteration_id': CID, 'status': 'research_only', 'actual_agent_ids': IDS,
        'evidence_backend': 'persisted_rollout', 'delegations': {}, 'replies': {}, 'peer_exchanges': peers,
        'rules_review': finals['rules_reviewer']['reply'], 'validation_review': finals['validation_reviewer']['reply'],
        'model_review': finals['model_strategy']['reply'], 'native_final_provenance': finals,
        'checks': [{'name': n, 'status': 'PASS', 'evidence': artifact(FOLDER / 'independent-diagnostic-v2.json'),
                    'scope': '기존2024 모델6개의1506기간 원장 재계산이며 신규 GPU 실험 검증이 아니다.'}
                   for n in ('independent_accounting', 'period_alignment', 'metric_recalculation', 'input_cutoffs')]
                  + [{'name': 'preservation', 'status': 'PASS', 'evidence': artifact(FOLDER / 'postflight.json')}],
        'metrics': None, 'diagnostic_report': artifact(FOLDER / 'independent-diagnostic-v2.json'),
        'agent_verification': artifact(FOLDER / 'final-agent-verification.json'),
        'literature_review': artifact(FOLDER / 'literature-review.json'),
        **{k: evidence[k] for k in keys},
        'unresolved_findings': ['자료의 과거 available_at·수정버전·bar 의미·기업행위 정합성은 미확인이다.',
            'raw에서 파생가격을 새로 재구축하지 않았으며 기존 해시가 연결된 파생가격으로 검산했다.',
            '동일 시장경로의 세 시드는 독립 통계표본이 아니다. 사후 회계 귀속은 인과효과나 미관측 일반화 증거가 아니다.',
            '손익 신호를 개선할 새 변경 근거가 부족하여 새 GPU 실험을 등록하지 않았다.']}
    write(FOLDER / 'review.json', review)
    decision = {'iteration_id': CID, 'status': 'research_only', 'decided_at': now(), 'verdict': 'rediagnose',
        'contract_hashes': {n: sha(FOLDER / (n + '.json')) for n in ('hypothesis', 'implementation', 'review')},
        'result_artifacts': [artifact(FOLDER / n) for n in ('independent-diagnostic-v2.json', 'diagnostic-execution-v2.json',
                             'independent-diagnostic.json', 'diagnostic-execution.json', 'literature-review.json')],
        'selection_scope': 'development_diagnostic', 'candidate_status': 'undetermined',
        'next_action': '정체3으로 재진단을 유지한다. 훈련 구간에 한정한 신호·목적 기여와 사전 고정 선택 기준을 검토할 새로운 근거가 준비되기 전에는 근거 부족 대기한다. 동일 회계 가설·동일 계수·모델 확대·2024 과거 epoch 재선택을 반복하지 않는다. 2025는 닫고 기존 후보·pointer를 보존한다. 감독기가 대기 상태를 반영해야 하며 부모는 state나 서비스를 변경하지 않았다.',
        'stagnation_count': 3, 'test_exposure': {'closed_periods': ['2025'], 'new_evaluations': 0,
            'used_for_selection': False, 'prior_exposure_preserved': True,
            'exposure_note': '기존2025 노출 이력을 보존했고 이번 새로운2025 성능 열람·추론·평가·튜닝·선택은 없다.'},
        'constraints': {'paid_api_krw': 0, 'auto_promote': False, 'official_orders': False,
            'evaluation_split': 'validation', 'long_only': True, 'stock_cap': .30, 'evaluation_fee': .001},
        'original_guard': {'manifest': artifact(ROOT / 'migration/preservation-guard.json'),
            'before_passed': read(FOLDER / 'preflight.json')['status'] == 'PASS', 'after_passed': after['status'] == 'PASS'},
        'reason': '신규 GPU 학습·모델추론 없이 기존 control/downside3시드1506기간을 독립 재계산했다. 모든 시드의 NAV 하락에서 보유가격손익 항의 산술 귀속 비율은67.88%·81.25%·71.73%여서 진단 기준을 충족했다. 이는 과거 수수료의 후속 투자규모 영향을 포함하므로 인과 분리가 아니다. 문헌의 비용·위험·수익 구분을 재검토했고 새 계수 탐색이나 모델 확대 근거가 부족하여 연구 전용 재진단으로 마친다.',
        'improved': False, 'diagnostic_prediction_met_all_seeds': True,
        'diagnostic_prediction_scope': '노출된 기존 결과의 사후 회계 진단이며 새 성능 실험이나 일반화 판정이 아니다.',
        'new_training_jobs': 0, 'new_model_inferences': 0,
        'requested_supervisor_state': '근거 부족 대기', 'supervisor_state_modified_by_parent': False,
        'postflight': artifact(FOLDER / 'postflight.json'),
        'limitations': '일별2024 개발 진단이며 공식7라운드·경쟁자 순위·미관측 일반화·기존 후보 승격을 뜻하지 않는다. 회계 PASS와 성능 개선은 구분한다.'}
    write(FOLDER / 'decision.json', decision)
    checked = validate_cycle(FOLDER, ROOT)
    write(FOLDER / 'parent-contract-validation.json', checked)
    assert checked['status'] == 'RESEARCH_ONLY', checked['errors']
    existing = [json.loads(x) for x in (LAB / 'service/results.jsonl').read_text().splitlines() if x.strip()]
    if not any(x.get('type') == 'parent_cycle_decision' and x.get('iteration_id') == CID for x in existing):
        append('results.jsonl', {'type': 'parent_cycle_decision', 'iteration_id': CID, 'timestamp': now(),
            'decision': decision, 'contract_status': checked['status'], 'contract_validation': artifact(FOLDER / 'parent-contract-validation.json')})
        event('연구 전용 반복 완료·재진단', decision['reason'], actual_agent_ids=IDS,
            peer_exchanges=peers, decision=artifact(FOLDER / 'decision.json'), validation=artifact(FOLDER / 'parent-contract-validation.json'))
    write(FOLDER / 'dashboard-observation.json', {'updated_at': now(), 'iteration_id': CID,
        'stage': '연구 전용 진단 완료·새 실행 근거 부족 대기 요청', 'hypothesis': read(FOLDER / 'hypothesis.json')['hypothesis'],
        'gpu_jobs_requested': 0, 'gpu_jobs_completed': 0, 'gpu_jobs_running': 0,
        'metrics': None, 'diagnostic_report': artifact(FOLDER / 'independent-diagnostic-v2.json'),
        'diagnostic_periods': report['total_recomputed_periods'],
        'historical_pairs': [{k: v for k, v in q.items() if k not in ('daily', 'monthly', 'symbol_holding_price_pnl_delta_usd')} for q in report['pairs']],
        'agent_evidence': {k: evidence[k] for k in keys}, 'decision': artifact(FOLDER / 'decision.json'),
        'contract_status': checked['status'], 'limitations': decision['limitations']})
    print(json.dumps({'status': checked['status'], 'verdict': decision['verdict'], 'stagnation_count': 3,
        'new_gpu_jobs': 0, 'independent_periods': report['total_recomputed_periods'],
        'peer_verified': checked['evidence']['actual_peer_exchange_verified'],
        'peer_content_verified': checked['evidence']['peer_content_verified'],
        'decision': artifact(FOLDER / 'decision.json')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
