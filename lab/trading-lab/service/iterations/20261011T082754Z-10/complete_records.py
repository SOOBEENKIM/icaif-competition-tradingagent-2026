"""감독기의 실제 캡처를 읽어 연구 전용 검토와 판정을 마감한다."""
import sys
import json
from record_cycle import FOLDER, LAB, ROOT, ROLES, IDS, now, read, sha, ref, write, append

sys.path.insert(0, str(LAB / 'remote-service'))
from contracts import validate_persisted_agents, validate_cycle

def canonical_artifacts(value):
    if isinstance(value, list):
        return [canonical_artifacts(item) for item in value]
    if not isinstance(value, dict):
        return value
    copied = {key: canonical_artifacts(item) for key, item in value.items()}
    if 'path' in copied and 'sha256' in copied:
        from pathlib import Path
        path = Path(copied['path'])
        if not path.is_absolute():
            candidates = [base / path for base in (LAB, ROOT)]
            matches = [candidate for candidate in candidates if candidate.is_file() and sha(candidate) == copied['sha256']]
            assert len(matches) == 1, '역할 회신의 상대 경로와 SHA를 유일하게 연결해야 한다.'
            path = matches[0]
        assert sha(path) == copied['sha256'], '역할 회신 artifact SHA 불일치'
        copied['path'] = str(path.resolve())
    return copied

def complete():
    launch = read(FOLDER / 'launch.json')
    records = [json.loads(line) for line in (FOLDER / 'agent-telemetry.jsonl').read_text().splitlines() if line.strip()]
    parent = {event['parent_thread_id'] for event in records}
    assert len(parent) == 1, '이번 부모 식별자 확인 필요'
    hsha = sha(FOLDER / 'hypothesis.json')
    check = validate_persisted_agents(FOLDER, ROOT, IDS, parent.pop(), launch['started_at'], hsha)
    write('peer-validation.json', check)
    if check['status'] != 'PASS':
        print(json.dumps(check, ensure_ascii=False))
        return
    finals = {}
    final_events = {}
    for role in ROLES:
        matches = [event for event in records if event['kind'] == 'agent_final' and event.get('agent_role') == role]
        latest = max(matches, key=lambda event: event['timestamp'])
        finals[role] = json.loads(latest['text'])
        final_events[role] = {'event_id': latest['event_id'], 'received_at_utc': latest['timestamp'], 'recorded_at_utc': now()}
    write('peer-finals.json', {'iteration_id': FOLDER.name, 'hypothesis_sha256': hsha, 'finals': finals, 'native_receipt_evidence': final_events})
    summaries = {
        ('model_strategy','rules_reviewer'): '모델 담당이 초기 비용 억압의 근거와 비용 일정 조건을 질의하고, 문헌의 상수배분과 로컬 과매매를 동일 원인으로 묶을 수 없다는 반론을 반영했다.',
        ('model_strategy','validation_reviewer'): '모델 담당이 초기 계측 충분성을 질의하고 출력 기울기·선택 후 상태 진단·실제 parameter 업데이트의 차이를 확인했다.',
        ('rules_reviewer','model_strategy'): '규정 담당이 문헌만으로 실행 근거가 되지 않으며 초기 성분별 parameter 계측이 필요하다고 확인했다.',
        ('rules_reviewer','validation_reviewer'): '규정 담당이 훈련708행과 선택 후 checkpoint 한계, 2025 문헌 참고와 닫힌 시험의 구분을 확인했다.',
        ('validation_reviewer','model_strategy'): '검증 담당이 초기 기울기 미계측 및 직전 세 시드 회전율 악화 재계산 결과를 전달했다.',
        ('validation_reviewer','rules_reviewer'): '검증 담당이 훈련 경계·선택 편향·출력 기울기와 parameter 기울기 차이 및 기존 원장 검산 범위를 확인했다.'}
    peers = []
    for edge in check['evidence']['direct_peer_edges']:
        calls = [e for e in records if e.get('call_id') in edge['call_ids']]
        peers.append({**edge, 'message': '요약: ' + summaries[(edge['from_role'], edge['to_role'])], 'is_summary': True,
            'content_verified': check['evidence']['peer_content_verified'], 'delivery_verified': True,
            'source_target': IDS[edge['to_role']], 'received_at_utc': [e['timestamp'] for e in calls],
            'recorded_at_utc': now(), 'visibility_note': '직접 전달은 실제 persisted call-output으로 검증했다. 위 문장은 부모가 수신한 역할 보고를 요약했으며 암호화된 원문 본문을 검증했다는 뜻이 아니다.'})
    existing_edges = set()
    for line in (LAB / 'service/events.jsonl').read_text().splitlines():
        event = json.loads(line)
        if event.get('iteration_id') == FOLDER.name and event.get('type') == 'peer_exchange_summary':
            existing_edges.add((event.get('from_role'), event.get('to_role')))
    for peer in peers:
        if (peer['from_role'], peer['to_role']) not in existing_edges:
            append('events.jsonl', {'type': 'peer_exchange_summary', 'iteration_id': FOLDER.name, **peer})
    checks = [
        {'name': name, 'status': '미실행', 'evidence': ref(FOLDER / 'evidence-review.json'),
         'scope': '이번 신규 GPU 실험의 검사는 미실행이다. 직전 결과의 독립 재계산은 validation_review에 별도로 기록한다.'}
        for name in ('independent_accounting', 'period_alignment', 'metric_recalculation', 'input_cutoffs')]
    checks.append({'name': 'preservation', 'status': 'PASS', 'evidence': ref(FOLDER / 'preservation-after.json'), 'scope': '원본1676파일의 실제 전후 SHA 검산'})
    review = {
        'iteration_id': FOLDER.name, 'status': 'research_only', 'evidence_backend': 'persisted_rollout',
        'actual_agent_ids': IDS, 'delegations': {}, 'replies': {}, 'peer_exchanges': peers,
        'rules_review': canonical_artifacts(finals['rules_reviewer']), 'validation_review': canonical_artifacts(finals['validation_reviewer']),
        'model_review': canonical_artifacts(finals['model_strategy']), 'checks': checks, 'metrics': None,
        'unresolved_findings': [
            '이번 release와 연결자료에서 초기 비용·수익·위험별 parameter 기울기 및 실제 업데이트 상충의 계측이 확인되지 않았다.',
            '비용 일정 효과 자체를 반증한 것은 아니며 별도 초기 진단 전에는 일정·seed·epoch를 선택하지 않는다.',
            '실제6방향 전달 및 가설 SHA 바인딩 검증과 암호화 메시지 본문의 내용 검증은 구분한다.'],
        'peer_verification': ref(FOLDER / 'peer-validation.json'), 'native_finals': ref(FOLDER / 'peer-finals.json'),
        'verification_scope': check['evidence'], 'new_training_jobs': 0, 'new_model_inferences': 0}
    write('review.json', review)
    before = read(FOLDER / 'preservation-before.json')
    after = read(FOLDER / 'preservation-after.json')
    assert before['passed'] and after['passed'], '원본 보존 실패 시 종료 계약 재검토 필요'
    decision = {
        'iteration_id': FOLDER.name, 'status': 'research_only', 'decided_at': now(), 'verdict': 'rediagnose',
        'contract_hashes': {name: sha(FOLDER / (name + '.json')) for name in ('hypothesis', 'implementation', 'review')},
        'result_artifacts': [ref(FOLDER / name) for name in ('evidence-review.json', 'literature-review.json', 'peer-validation.json', 'peer-finals.json', 'preservation-before.json', 'preservation-after.json', 'operational-observations.json', 'supervisor-lock-observation.json', 'recording-failures.json')],
        'selection_scope': 'development_diagnostic', 'candidate_status': 'undetermined',
        'next_action': '근거 부족 대기로 복귀한다. 동일 초기tensor·훈련 경계·코드 SHA에 연결된 초기 성분별 parameter 기울기와 실제 업데이트 방향의 사전등록 진단이 새 근거로 준비되기 전에는 비용 일정 실험·같은 검토·자동 반복을 시작하지 않는다.',
        'stagnation_count': 9, 'stagnation_count_at_start': 9,
        'stagnation_count_note': '시작 시 감독기가 제공한9를 보존했다. 종료 후 영구 정체 카운터와 대기 상태는 감독기가 관리한다.',
        'test_exposure': {'closed_periods': ['2025'], 'new_evaluations': 0, 'used_for_selection': False, 'prior_exposure_preserved': True,
            'prior_exposure_read': True, 'note': '기존 문서의2025 노출 언급과 원본 전체 바이트 해시 접근을 기록한다. 닫힌2025의 새 성과 분석·추론·평가·선택은 없다.'},
        'constraints': {'paid_api_krw': 0, 'auto_promote': False, 'official_orders': False, 'evaluation_split': 'validation', 'long_only': True, 'stock_cap': .30, 'evaluation_fee': .001},
        'original_guard': {'manifest': ref(ROOT / 'migration/preservation-guard.json'), 'before_passed': before['passed'], 'after_passed': after['passed']},
        'reason': '새 문헌은 비용 일정의 동기를 제공하지만 연결된 기존 기록에 초기 비용 억압의 parameter 계측이 없다. 직전6개 원장 독립 재계산은 세시드 회전율 증가와 뒤두시드 네지표 악화를 재확인했으나 초기 억압을 입증하지 않는다. 실제 새 세역할·직접6방향 교환·현재 가설SHA 최종회신 검증을 마치고 신규 학습·추론 없이 연구 전용 재진단으로 종료한다.',
        'improved': False, 'requested_supervisor_state': '근거 부족 대기',
        'supervisor_state_modified_by_parent': False, 'supervisor_wait_applied': None,
        'peer_verified': True, 'peer_content_verified': check['evidence']['peer_content_verified'],
        'new_training_jobs': 0, 'new_model_inferences': 0, 'new_test_evaluations': 0,
        'limits': ['비용 일정 가설 자체의 기각이 아니라 이번 실행 근거 부족이다.', '문헌의PPO·Oracle·합성자료·비용0.0025와 로컬 모델의 조건은 다르다.', '2024개발에서 선택한 모델 및 기존 성과는 미관측 일반화·공식순위·이번 학습성과가 아니다.', '현재 목적의net 비용.001·추가 회전율.001·분산 영향을 혼동하지 않는다.', '감독기가 실제 대기를 적용했는지는 부모 종료 전 확인할 수 없다.']}
    write('decision.json', decision)
    validation = validate_cycle(FOLDER, ROOT)
    write('contract-check.json', validation)
    if validation['status'] != 'RESEARCH_ONLY':
        print(json.dumps({'status': validation['status'], 'errors': validation.get('errors'), 'unverified': validation.get('unverified')}, ensure_ascii=False))
        return
    append('results.jsonl', {'type': 'parent_research_review', 'iteration_id': FOLDER.name, 'recorded_at': now(),
        'status': 'research_only', 'contract_status': validation['status'], 'decision': ref(FOLDER / 'decision.json'),
        'verdict': 'rediagnose', 'candidate_status': 'undetermined', 'improved': False,
        'reason': decision['reason'], 'requested_supervisor_state': '근거 부족 대기',
        'new_training_jobs': 0, 'new_model_inferences': 0, 'new_test_evaluations': 0, 'paid_api_krw': 0,
        'stagnation_count_at_start': 9, 'peer_verified': True, 'peer_content_verified': check['evidence']['peer_content_verified']})
    append('events.jsonl', {'type': 'parent_cycle_completed', 'iteration_id': FOLDER.name, 'recorded_at': now(), 'is_summary': True,
        'summary': '초기 비용 억압의 로컬 계측이 없어 연구 전용 재진단으로 마감했다. 원본 전후 가드와 실제 역할6방향 교환·가설SHA 바인딩 검증을 통과했다. 감독기에 근거 부족 대기 복귀를 요청한다.',
        'contract_status': validation['status'], 'decision': ref(FOLDER / 'decision.json'), 'requested_supervisor_state': '근거 부족 대기'})
    write('final-ledger-written.json', {'iteration_id': FOLDER.name, 'recorded_at': now(), 'results_appended': True, 'events_appended': True,
        'state_modified': False, 'supervisor_started': False, 'contract_status': validation['status']})
    print(json.dumps({'status': validation['status'], 'errors': validation.get('errors'), 'peer_verified': True,
        'peer_content_verified': check['evidence']['peer_content_verified'], 'new_training_jobs': 0, 'requested_supervisor_state': '근거 부족 대기'}, ensure_ascii=False))

if __name__ == '__main__':
    complete()
