"""실행 없는 순수 계약 검산. JSON 서술만으로 실제 위임·실험을 승인하지 않는다.

Codex rust-v0.154.0의 native item.completed/collab_tool_call만 읽는다.
감독기는 stdout capture와 보존 기준 manifest를 에이전트가 수정하지 못하게
보호해야 한다. 이 함수는 로컬 파일의 일관성을 검증하며 서명을 제공하지 않는다.
"""
import hashlib
import json
import math
import re
import datetime
import tomllib
from pathlib import Path

ROLES = ('model_strategy', 'rules_reviewer', 'validation_reviewer')
STATES = ('executed', 'research_only', 'blocked', 'failed', 'partial')
REQUIRED = {
    'hypothesis': ('iteration_id', 'status', 'created_at', 'hypothesis', 'failure_evidence', 'changed_component', 'development_period', 'closed_test_periods', 'control_set', 'seeds', 'budget'),
    'implementation': ('iteration_id', 'status', 'hypothesis_sha256', 'command_argv', 'changed_files', 'input_artifacts', 'actual_execution', 'fit_cutoffs', 'code_bundle'),
    'review': ('iteration_id', 'status', 'actual_agent_ids', 'delegations', 'replies', 'peer_exchanges', 'rules_review', 'validation_review', 'checks', 'metrics', 'unresolved_findings'),
    'decision': ('iteration_id', 'status', 'decided_at', 'verdict', 'contract_hashes', 'result_artifacts', 'selection_scope', 'candidate_status', 'next_action', 'stagnation_count', 'test_exposure', 'constraints', 'original_guard', 'reason', 'improved'),
}
SHA = re.compile(r'^[a-f0-9]{64}$')
STATEFUL_REGISTRY_SHA256 = '9aa90145c6854ae2ad1a276b72d102af7b59de4aa56d54c8cc675e4b09b28417'

def registered_stateful_audit(root,code_dir,result,audit,audit_path):
    """등록된 명시적 상태 감사만 허용한다. 기존 시장입력 감사 경로와 별도다."""
    def bounded_digest(path,anchor):
        path,anchor=Path(path),Path(anchor)
        path.resolve(strict=True).relative_to(anchor.resolve(strict=True))
        current=path
        while current!=anchor:
            if current.is_symlink():raise ValueError('등록 상태 감사 symlink 경계 위반')
            if current==current.parent:raise ValueError('등록 상태 감사 경로 경계 위반')
            current=current.parent
        if anchor.is_symlink() or not path.is_file():raise ValueError('등록 상태 감사 일반 파일 경계 위반')
        return digest(path)
    registry=root/'lab/trading-lab/remote-service/stateful-interface-registry.json'
    if bounded_digest(registry,root)!=STATEFUL_REGISTRY_SHA256:raise ValueError('감독기 고정 상태 인터페이스 registry SHA 불일치')
    profile=parse_json(registry.read_text())['profiles'].get(result.get('execution_contract'))
    if not profile:raise ValueError('미등록 상태 인터페이스')
    auditor=code_dir/profile['independent_auditor']
    if bounded_digest(auditor,code_dir)!=profile['auditor_sha256'] or audit.get('audit_sha256')!=profile['auditor_sha256']:raise ValueError('등록 상태 감사 실제 source SHA 불일치')
    for name,expect in profile['protected_template_sha256'].items():
        if bounded_digest(code_dir/name,code_dir)!=expect:raise ValueError('상태 확장 중 고정 감사·계좌·보존·경로 변경 '+name)
    signature=audit.get('export_signature',[])
    if sum(s.get('kind')=='USER_INPUT' for s in signature)!=2 or any(s.get('kind') not in ('PARAMETER','USER_INPUT') for s in signature) or audit.get('export_constants_count')!=0:raise ValueError('명시적 두 입력·parameter-only export 계약 불일치')
    if audit.get('independent_accounting_verified') is not True or audit.get('decision_state_causal_timestamp_verified') is not True:raise ValueError('상태 시점·독립 계좌 검산 미통과')
    prereg=result.get('preregister',{})
    if prereg.get('fixed_helper_sha256')!=profile['fixed_helper_sha256'] or bounded_digest(root/'lab/trading-lab/remote-runtime/train.py',root)!=profile['fixed_helper_sha256']:raise ValueError('상태 실행의 고정 helper SHA 불일치')
    if prereg.get('state_scale') not in profile['allowed_state_scales'] or prereg.get('execution_contract')!=result.get('execution_contract'):raise ValueError('등록 상태 통로 계약 불일치')
    if audit.get('actual_export_state_scale_verified') is not True or audit.get('state_scale')!=prereg.get('state_scale') or result.get('state_scale')!=prereg.get('state_scale'):raise ValueError('실제 export·감사·결과의 상태 배율 연결 불일치')
    if audit.get('epochs_completed')!=40 or audit.get('seed')!=result.get('seed') or audit.get('state_mode')!=result.get('state_mode'):raise ValueError('상태 감사의 실제 epoch·seed·arm 연결 불일치')
    hashes=audit.get('input_sha256',{})
    required={'results.json','ledger.json','metrics_input.json','model.pt','model_cpu.pt2','targets.npy','inputs.npy','state-trace.json','savedscaler.json','history.json','initial-state.pt','preregister.json','control_equal31.json'}
    if not required.issubset(hashes):raise ValueError('상태 감사 필수 실제 입력 SHA 누락')
    for name,expect in hashes.items():
        if Path(name).name!=name or bounded_digest(audit_path.parent/name,audit_path.parent)!=expect:raise ValueError('상태 감사 실제 입력 SHA 불일치 '+name)
    saved=parse_json((audit_path.parent/'preregister.json').read_text())
    if saved!=prereg or saved.get('code_sha256')!={p.name:bounded_digest(p,code_dir) for p in code_dir.glob('*.py')}:raise ValueError('상태 감사와 승인 코드·사전등록 실제 bytes 불일치')
    if result.get('original_guard',{}).get('status')!='PASS':raise ValueError('상태 실험 원본 가드 미통과')
    benchmark=next((r.get('validation',{}) for r in result.get('results',[]) if r.get('model')=='30종목+현금 균등'),{})
    if audit.get('benchmark_independent_accounting_verified') is not True:raise ValueError('등록 상태 실험 equal31 독립 계좌 검산 미통과')
    for key,expected in profile['fixed_equal31_metrics'].items():
        for value in (benchmark.get(key),audit.get('benchmark_verified_metrics',{}).get(key)):
            if type(value) not in (int,float) or not math.isclose(value,expected,abs_tol=1e-12,rel_tol=0):raise ValueError('고정 equal31 지표 실제 결과·감사 연결 불일치')
    return audit.get('verified_metrics',{})


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def parse_json(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('중복 JSON 필드: ' + key)
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError('비유한 JSON 상수: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)


def schema_errors(value, spec, schema, location='$'):
    """동봉 스키마가 쓰는 키만 처리한다. 외부 라이브러리·네트워크 없이 검산한다."""
    if '$ref' in spec:
        name = spec['$ref'].split('/')[-1]
        return schema_errors(value, schema['$defs'][name], schema, location)
    if 'anyOf' in spec:
        choices = [schema_errors(value, choice, schema, location) for choice in spec['anyOf']]
        return [] if any(not result for result in choices) else [location + ' 허용 구조 불일치']
    errors = []
    kinds = {'object': dict, 'array': list, 'string': str, 'integer': int, 'boolean': bool, 'null': type(None)}
    kind = spec.get('type')
    if kind == 'number':
        okay = type(value) in (int, float) and math.isfinite(value)
    else:
        okay = not kind or type(value) is kinds.get(kind)
    if not okay:
        return [location + ' 필드 타입 불일치']
    if 'const' in spec and (value != spec['const'] or type(value) is not type(spec['const'])):
        errors.append(location + ' 고정 값 불일치')
    if 'enum' in spec and value not in spec['enum']:
        errors.append(location + ' 허용 값 불일치')
    if isinstance(value, dict):
        for key in spec.get('required', []):
            if key not in value:
                errors.append(location + '.' + key + ' 필수 필드 없음')
        props = spec.get('properties', {})
        if spec.get('additionalProperties') is False and set(value) - set(props):
            errors.append(location + ' 미등록 필드가 있습니다.')
        if 'maxProperties' in spec and len(value) > spec['maxProperties']:
            errors.append(location + ' 허용 필드 수 초과')
        for key, item in value.items():
            if key in props:
                errors.extend(schema_errors(item, props[key], schema, location + '.' + key))
    elif isinstance(value, list) and 'items' in spec:
        for i, item in enumerate(value):
            errors.extend(schema_errors(item, spec['items'], schema, location + '[' + str(i) + ']'))
    elif isinstance(value, str):
        if len(value) < spec.get('minLength', 0) or ('pattern' in spec and not re.search(spec['pattern'], value)):
            errors.append(location + ' 문자열 조건 불일치')
    elif type(value) in (int, float):
        if ('minimum' in spec and value < spec['minimum']) or ('maximum' in spec and value > spec['maximum']):
            errors.append(location + ' 수치 범위 불일치')
    return errors


def validate_persisted_agents(folder, root, actual_ids, parent_thread_id, since, hypothesis_sha256=None):
    """감독기가 persisted source에서 직접 재생성한 allowlist telemetry를 검산한다.

    암호화된 본문은 내용 일치 증거가 아니다. direct 전송 및 완료 출처만 검산한다.
    stdout 자체 보고·parent relay·일반 message 문자열을 완료 증거로 사용하지 않는다.
    """
    folder, root = Path(folder), Path(root)
    errors = []
    evidence = {'evidence_backend': 'persisted_rollout', 'actual_delegation_verified': False, 'actual_replies_verified': False, 'actual_peer_exchange_verified': False, 'profile_loading_verified': False, 'peer_content_verified': False, 'peer_content_visibility': 'unknown', 'current_cycle_reply_bound': False}

    def timestamp(value):
        parsed = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            raise ValueError('UTC offset 없는 실제 로그 시각')
        return parsed.timestamp()

    def provenance(ref):
        return isinstance(ref, dict) and type(ref.get('line')) is int and ref['line'] > 0 and isinstance(ref.get('log_file'), str) and Path(ref['log_file']).name == ref['log_file'] and ref['log_file'].endswith('.jsonl') and SHA.fullmatch(str(ref.get('record_sha256', ''))) is not None

    try:
        if not isinstance(parent_thread_id, str) or not parent_thread_id:
            raise ValueError('주 CLI의 실제 thread.started 식별자가 없습니다.')
        start = timestamp(since)
        if not isinstance(actual_ids, dict) or set(actual_ids) != set(ROLES) or len(set(actual_ids.values())) != 3 or not all(isinstance(x, str) and x.startswith('/root/') for x in actual_ids.values()):
            raise ValueError('세 역할의 실제 canonical ID가 없습니다.')
        path = (folder / 'agent-telemetry.jsonl').resolve()
        path.relative_to(root.resolve())
        records = [parse_json(line) for line in path.read_text().splitlines() if line.strip()]
        evidence['telemetry_sha256'] = digest(path)
        seen = set()
        for event in records:
            if not isinstance(event, dict) or event.get('captured_by') != 'icaif-supervisor' or event.get('capture_id') != folder.name or event.get('parent_thread_id') != parent_thread_id:
                raise ValueError('이번 감독기·반복·parent source에 연결되지 않은 telemetry')
            if event.get('kind') not in ('agent_metadata', 'call_completed', 'agent_final') or not provenance(event.get('source_ref')):
                raise ValueError('allowlist 이벤트 종류·native source_ref 불일치')
            if not event.get('event_id') or event['event_id'] in seen:
                raise ValueError('중복 또는 누락된 실제 이벤트 ID')
            seen.add(event['event_id'])
            timestamp(event.get('timestamp'))
        metadata, threads, initial = {}, {}, {}
        for role in ROLES:
            matches = [e for e in records if e['kind'] == 'agent_metadata' and e.get('agent_path') == actual_ids[role] and e.get('agent_role') == role]
            if len(matches) != 1:
                raise ValueError('역할별 유일한 실제 thread_spawn source가 없습니다: ' + role)
            meta = matches[0]
            if timestamp(meta['timestamp']) < start:
                raise ValueError('이번 새 parent의 launch 이후 생성된 자식이 아닙니다: ' + role)
            profile_path = root / 'lab/trading-lab/.codex/agents' / (role + '.toml')
            instructions = tomllib.loads(profile_path.read_text())['developer_instructions'].strip()
            wanted = hashlib.sha256(instructions.encode('utf-8')).hexdigest()
            if meta.get('profile_loading_verified') is not True or meta.get('role_instructions_sha256') != wanted or not provenance(meta.get('instructions_source_ref')):
                raise ValueError('실제 role developer instructions 주입·현재 TOML 해시 불일치: ' + role)
            if not isinstance(meta.get('thread_id'), str) or not meta['thread_id'] or meta['thread_id'] == parent_thread_id:
                raise ValueError('자식 실제 thread 식별자 불일치')
            if not meta['source_ref']['log_file'].endswith(meta['thread_id'] + '.jsonl') or meta['instructions_source_ref']['log_file'] != meta['source_ref']['log_file']:
                raise ValueError('profile·metadata가 같은 실제 자식 source가 아닙니다.')
            metadata[role] = meta
            threads[actual_ids[role]] = meta['thread_id']
        if len(set(threads.values())) != 3:
            raise ValueError('세 독립 자식 thread가 아닙니다.')
        evidence['profile_loading_verified'] = True
        evidence['actual_agent_ids'] = actual_ids
        calls = []
        for event in records:
            if event['kind'] != 'call_completed':
                continue
            if event.get('namespace') != 'collaboration' or event.get('name') not in ('spawn_agent', 'followup_task', 'send_message', 'wait_agent', 'list_agents') or not provenance(event.get('output_source_ref')) or event.get('call_output_observed') is not True or event.get('success') is not True or not event.get('call_id'):
                continue
            if timestamp(event.get('started_at')) < start or timestamp(event['timestamp']) < timestamp(event['started_at']):
                continue
            if event['source_ref']['log_file'] != event['output_source_ref']['log_file'] or event['source_ref']['line'] >= event['output_source_ref']['line']:
                raise ValueError('실제 function_call/output의 source·행 순서 불일치')
            if not isinstance(event.get('sender_thread_id'), str) or not event['source_ref']['log_file'].endswith(event['sender_thread_id'] + '.jsonl'):
                raise ValueError('실제 sender thread와 call source가 다릅니다.')
            calls.append(event)
        for role in ROLES:
            def delegated(e):
                if e.get('sender_agent_path') != '/root' or e.get('sender_thread_id') != parent_thread_id:
                    return False
                args, output = e.get('arguments', {}), e.get('output', {})
                if e['name'] == 'spawn_agent':
                    return args.get('agent_type') == role and output.get('task_name', output.get('agent_id')) == actual_ids[role]
                return False
            matched = [e for e in calls if delegated(e)]
            if not matched:
                raise ValueError('이번 새 parent의 실제 spawn call-output이 없습니다: ' + role)
            initial[role] = min(matched, key=lambda e: timestamp(e['started_at']))
        evidence['actual_delegation_verified'] = True
        final_candidates = {}
        for role in ROLES:
            available = [e for e in records if e['kind'] == 'agent_final' and e.get('agent_path') == actual_ids[role] and e.get('agent_role') == role and e.get('thread_id') == threads[actual_ids[role]] and e['source_ref']['log_file'] == metadata[role]['source_ref']['log_file'] and e.get('native_task_complete') is True and isinstance(e.get('text'), str) and e['text'].strip() and e['text'] != '[비밀값 의심 패턴으로 회신 내용 제외]' and timestamp(e['timestamp']) >= timestamp(initial[role]['timestamp']) and timestamp(e['timestamp']) >= start]
            if not available:
                raise ValueError('이번 실제 native task_complete 회신이 없습니다: ' + role)
            final_candidates[role] = max(available, key=lambda e: timestamp(e['timestamp']))
        evidence['actual_replies_verified'] = True
        evidence['native_final_event_ids'] = {role: e['event_id'] for role, e in final_candidates.items()}
        for role, event in final_candidates.items():
            if event.get('secret_suspected') is True:
                raise ValueError('비밀값 의심으로 제외된 final은 현재 반복 바인딩에 사용하지 않습니다.')
            value = parse_json(event['text'].strip())
            if not isinstance(value, dict) or value.get('cycle_id') != folder.name or value.get('role') != role or value.get('status') != 'completed':
                raise ValueError('최종 native JSON의 현재 cycle_id·role·완료 바인딩이 없습니다: ' + role)
            if hypothesis_sha256 is not None and value.get('reviewed_hypothesis_sha256') != hypothesis_sha256:
                raise ValueError('최종 회신이 현재 가설 파일 실제 SHA에 연결되지 않았습니다: ' + role)
        evidence['current_cycle_reply_bound'] = True
        edge_calls = {}
        for event in calls:
            if event['name'] not in ('send_message', 'followup_task'):
                continue
            sender = next((r for r in ROLES if actual_ids[r] == event.get('sender_agent_path')), None)
            target = next((r for r in ROLES if actual_ids[r] == event.get('arguments', {}).get('target')), None)
            if sender is None or target is None or sender == target or event.get('sender_thread_id') != threads[actual_ids[sender]] or event.get('sender_role') != sender:
                continue
            if timestamp(event['started_at']) < timestamp(initial[sender]['started_at']):
                continue
            edge_calls.setdefault((sender, target), []).append(event)
        evidence['direct_peer_edges'] = [{'from_role': a, 'to_role': b, 'call_ids': [e['call_id'] for e in es]} for (a, b), es in sorted(edge_calls.items())]
        expected_edges = {(a, b) for a in ROLES for b in ROLES if a != b}
        if set(edge_calls) != expected_edges:
            raise ValueError('세 역할 direct 실제 양방향6교환이 없습니다.')
        for role in ROLES:
            inbound = [e for (sender, target), values in edge_calls.items() if target == role for e in values]
            latest = max(timestamp(e['timestamp']) for e in inbound)
            if timestamp(final_candidates[role]['timestamp']) <= latest:
                raise ValueError('마지막 실제 inbound 교환 이후 최종 회신이 없습니다: ' + role)
        encrypted = any(e.get('arguments', {}).get('encrypted_message') is True for values in edge_calls.values() for e in values)
        hidden = any(e.get('secret_suspected') is True or e.get('arguments', {}).get('secret_suspected') is True or e.get('output', {}).get('secret_suspected') is True or e.get('arguments', {}).get('message') == '[비밀값 의심 패턴으로 회신 내용 제외]' for values in edge_calls.values() for e in values)
        plaintext = not hidden and all(isinstance(e.get('arguments', {}).get('message'), str) and e['arguments']['message'].strip() for values in edge_calls.values() for e in values)
        evidence['peer_content_visibility'] = 'redacted' if hidden else 'encrypted' if encrypted else 'plaintext' if plaintext else 'unavailable'
        evidence['peer_content_verified'] = plaintext and not encrypted
        evidence['actual_peer_exchange_verified'] = True
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append('persisted 실제 위임 검산 미확인: ' + str(exc))
    return {'status': 'PASS' if not errors else 'UNVERIFIED', 'errors': errors, 'evidence': evidence}


def validate_cycle(folder, root):
    """반환 status: PASS/RESEARCH_ONLY/BLOCKED/FAILED/PARTIAL/INVALID/UNVERIFIED.

    BLOCKED는 차단 사실을 정확히 기록한 반복이며 실험 성공이 아니다.
    JSON 계약이 불완전하면 INVALID, 실제 도구 증거 부족은 UNVERIFIED이다.
    함수는 파일·프로세스·원장을 수정하거나 명령을 실행하지 않는다.
    """
    root = Path(root).resolve()
    folder = Path(folder).resolve()
    errors, unverified, docs, evidence = [], [], {}, {'actual_delegation_verified': False, 'actual_peer_exchange_verified': False, 'experiment_verified': False}
    decision = None

    def fail(message):
        errors.append(message)

    def scoped(value):
        if not isinstance(value, str) or not value:
            raise ValueError('유효한 파일 경로가 필요합니다.')
        p = Path(value)
        p = (root / p).resolve() if not p.is_absolute() else p.resolve()
        try:
            p.relative_to(root)
        except ValueError:
            raise ValueError('프로젝트 밖 경로 또는 symlink입니다.')
        if not p.is_file():
            raise ValueError('실제 파일이 없습니다.')
        return p

    def artifact(ref):
        if not isinstance(ref, dict) or not SHA.fullmatch(str(ref.get('sha256', ''))):
            raise ValueError('artifact 경로·SHA256 계약이 필요합니다.')
        p = scoped(ref.get('path'))
        if digest(p) != ref['sha256']:
            raise ValueError('artifact 실제 SHA256 불일치')
        return p

    def scan_artifacts(obj):
        if isinstance(obj, dict):
            if 'path' in obj or 'sha256' in obj:
                if 'path' in obj and 'sha256' in obj:
                    artifact(obj)
                elif 'path' in obj:
                    raise ValueError('경로에는 실제 SHA256이 필요합니다.')
            for v in obj.values():
                scan_artifacts(v)
        elif isinstance(obj, list):
            for v in obj:
                scan_artifacts(v)

    def numeric_zero(value):
        return type(value) in (int, float) and value == 0

    try:
        expected = root / 'lab/trading-lab/service/iterations'
        if folder.parent != expected.resolve():
            raise ValueError('반복 폴더는 canonical service/iterations 바로 아래여야 합니다.')
        schema = parse_json(scoped('lab/trading-lab/remote-setup/cycle-contract.schema.json').read_text())
        for name, fields in REQUIRED.items():
            p = scoped(str(folder / (name + '.json')))
            doc = parse_json(p.read_text())
            if not isinstance(doc, dict):
                raise ValueError(name + ' 계약은 JSON 객체여야 합니다.')
            missing = [k for k in fields if k not in doc]
            if missing:
                fail(name + ' 필수 항목 누락: ' + ', '.join(missing))
            if doc.get('iteration_id') != folder.name:
                fail(name + ' 반복 ID 불일치')
            if doc.get('status') not in STATES:
                fail(name + ' 상태값 불일치')
            docs[name] = doc
            errors.extend(schema_errors(doc, schema['$defs'][name], schema, name))
        decision = docs['decision']
        state = decision.get('status')
        if any(doc.get('status') != state for doc in docs.values()):
            fail('네 계약의 상태값이 일치하지 않습니다.')
        for name, doc in docs.items():
            scan_artifacts(doc)
        expected_hashes = {n: digest(folder / (n + '.json')) for n in ('hypothesis', 'implementation', 'review')}
        if decision.get('contract_hashes') != expected_hashes:
            fail('판정의 hypothesis/implementation/review 실제 해시 연결 실패')
        if docs['implementation'].get('hypothesis_sha256') != expected_hashes['hypothesis']:
            fail('구현의 가설 해시 연결 실패')
        constraints = decision.get('constraints', {})
        required_constraints = {'paid_api_krw': 0, 'auto_promote': False, 'official_orders': False, 'evaluation_split': 'validation', 'long_only': True, 'stock_cap': .30, 'evaluation_fee': .001}
        for k, v in required_constraints.items():
            actual = constraints.get(k)
            if type(actual) is not type(v) or actual != v:
                fail('승인 범위·비용 계약 불일치: ' + k)
        exposure = decision.get('test_exposure', {})
        if exposure.get('closed_periods') != ['2025'] or exposure.get('new_evaluations') != 0 or exposure.get('used_for_selection') is not False or exposure.get('prior_exposure_preserved') is not True:
            fail('닫힌 2025 시험·영구 노출 기록 계약 불일치')
        h = docs['hypothesis']
        if h.get('development_period') != '2024' or h.get('closed_test_periods') != ['2025']:
            fail('가설의 개발·시험 기간 계약 불일치')
        if not isinstance(h.get('hypothesis'), str) or not h['hypothesis'].strip():
            fail('실제 단일 가설 또는 차단 진단이 없습니다.')
        budget = h.get('budget', {})
        for key, maximum in (('max_epochs', 40), ('max_seconds', 600), ('max_gpus', 4), ('max_jobs', 12)):
            value = budget.get(key)
            if type(value) is not int or not 0 <= value <= maximum or (state == 'executed' and value < 1):
                fail('유한 사전등록 예산 불일치: ' + key)
        if type(decision.get('stagnation_count')) is not int or decision['stagnation_count'] < 0:
            fail('영구 정체 횟수가 유효하지 않습니다.')
        if decision.get('selection_scope') != 'development_diagnostic' or decision.get('candidate_status') not in ('research_candidate', 'tradeoff_candidate', 'rejected', 'undetermined'):
            fail('후보 판정 범위 불일치')
        if state in ('blocked', 'failed', 'partial', 'research_only') and not str(decision.get('reason', '')).strip():
            fail('미완료·연구 전용 상태의 구체적인 사유가 없습니다.')
        guard = decision.get('original_guard', {})
        manifest_path = artifact(guard.get('manifest'))
        if manifest_path != (root / 'migration/preservation-guard.json').resolve():
            fail('보존 기준 manifest 경로가 고정 canonical 경로와 다릅니다.')
        entries = parse_json(manifest_path.read_text()).get('entries')
        if not isinstance(entries, dict) or not entries:
            fail('보존 기준 해시 항목이 없습니다.')
        else:
            for path, actual_hash in entries.items():
                try:
                    artifact({'path': path, 'sha256': actual_hash})
                except ValueError:
                    if state != 'blocked' or guard.get('after_passed') is not False:
                        raise
                    evidence.setdefault('preservation_mismatches', []).append(path)
        if (guard.get('before_passed') is not True or guard.get('after_passed') is not True) and state != 'blocked':
            fail('실행 전·후 원본 보존 관측이 통과하지 않았습니다.')
        if type(guard.get('before_passed')) is not bool or type(guard.get('after_passed')) is not bool:
            fail('원본 가드 관측은 실제 bool이어야 합니다.')
        evidence['preservation_files'] = len(entries or {})
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        fail('계약 읽기·파일 검산 실패: ' + str(exc))
        return {'status': 'INVALID', 'errors': errors, 'evidence': evidence, 'decision': decision}

    # supervisor가 직접 캡처한 원본 JSONL만 허용한다. agent가 만든 요약 로그는 불허.
    log_path = folder / 'codex-events.jsonl'
    raw_items, raw_line_hashes, native_parents = {}, {}, set()
    try:
        scoped(str(log_path))
        log_sha = digest(log_path)
        for line_number, text in enumerate(log_path.read_text().splitlines(), 1):
            try:
                event = parse_json(text)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get('type') == 'thread.started' and isinstance(event.get('thread_id'), str):
                native_parents.add(event['thread_id'])
            if isinstance(event, dict) and event.get('type') == 'item.completed' and isinstance(event.get('item'), dict):
                raw_items[line_number] = event['item']
                raw_line_hashes[line_number] = hashlib.sha256(text.encode('utf-8')).hexdigest()
        evidence['codex_log_sha256'] = log_sha
    except (OSError, ValueError):
        unverified.append('감독기 캡처 Codex 로그가 없습니다.')
        log_sha = None

    def native(ref, tools=None):
        if not isinstance(ref, dict):
            raise ValueError('실제 native 증거 참조가 필요합니다.')
        number = ref.get('line')
        if type(number) is not int:
            raise ValueError('증거의 1 기반 행 번호가 필요합니다.')
        if ref.get('line_sha256') != raw_line_hashes.get(number):
            raise ValueError('실제 native 로그 행 해시가 다릅니다.')
        item = raw_items.get(number, {})
        if item.get('id') != ref.get('item_id') or item.get('type') != 'collab_tool_call' or item.get('status') != 'completed':
            raise ValueError('실제 완료 native collab_tool_call이 아닙니다.')
        if tools and item.get('tool') not in tools:
            raise ValueError('증거의 실제 도구 종류가 다릅니다.')
        return item, number

    review = docs['review']
    ids = review.get('actual_agent_ids', {})
    identities_valid = isinstance(ids, dict) and set(ids) == set(ROLES) and all(isinstance(v, str) and v for v in ids.values()) and len(set(ids.values())) == 3
    if not identities_valid:
        unverified.append('실제 세 역할의 독립 ID가 확인되지 않습니다.')
    elif review.get('evidence_backend', 'codex_exec') == 'persisted_rollout':
        try:
            launch = parse_json(scoped(str(folder / 'launch.json')).read_text())
            parent_id = next(iter(native_parents)) if len(native_parents) == 1 else None
            persisted = validate_persisted_agents(folder, root, ids, parent_id, launch.get('started_at'), expected_hashes['hypothesis'])
            evidence.update(persisted['evidence'])
            unverified.extend(persisted['errors'])
            if persisted['status'] == 'PASS':
                observed = {(e['from_role'], e['to_role']): set(e['call_ids']) for e in evidence['direct_peer_edges']}
                reported = review.get('peer_exchanges', [])
                report_edges = {(e.get('from_role'), e.get('to_role')) for e in reported if isinstance(e, dict)}
                if report_edges != set(observed):
                    unverified.append('실제 direct 교환과 review의6방향 기록이 일치하지 않습니다.')
                for item in reported:
                    key = (item.get('from_role'), item.get('to_role'))
                    if set(item.get('call_ids', [])) - observed.get(key, set()):
                        unverified.append('보고한 교환 call_id가 실제 도구 source에 없습니다.')
                    if evidence['peer_content_verified'] is False and item.get('content_verified') is not False:
                        unverified.append('암호화·비가시 본문을 검증한 것으로 기록했습니다.')
        except (OSError, ValueError, TypeError, KeyError) as exc:
            unverified.append('persisted 이번 반복의 시작·실제 parent 연결 실패: ' + str(exc))
    else:
        try:
            delegations = review.get('delegations', {})
            replies = review.get('replies', {})
            reply_lines = {}
            for role in ROLES:
                call, line = native(delegations[role], ('spawn_agent', 'send_input'))
                if ids[role] not in call.get('receiver_thread_ids', []) or '역할: ' + role not in str(call.get('prompt', '')):
                    raise ValueError('역할별 실제 위임 ID·프롬프트 marker가 다릅니다.')
                reply, reply_line = native(replies[role], ('wait', 'send_input', 'spawn_agent'))
                agent_state = reply.get('agents_states', {}).get(ids[role], {})
                if agent_state.get('status') != 'completed' or not isinstance(agent_state.get('message'), str) or not agent_state['message'].strip() or reply_line < line:
                    raise ValueError('역할별 실제 완료 회신이 없습니다.')
                reply_lines[role] = reply_line
            evidence['actual_delegation_verified'] = True
            evidence['actual_agent_ids'] = ids
            edges = set()
            for exchange in review.get('peer_exchanges', []):
                source, target = exchange['from_role'], exchange['to_role']
                if source not in ROLES or target not in ROLES or source == target:
                    raise ValueError('검토 교환의 역할이 다릅니다.')
                send, send_line = native(exchange['send_evidence'], ('send_input',))
                msg = exchange.get('message')
                if not isinstance(msg, str) or not msg.strip() or msg not in str(send.get('prompt', '')) or ids[target] not in send.get('receiver_thread_ids', []):
                    raise ValueError('실제 전달 대상·메시지가 다릅니다.')
                # 부모 relay는 원 출처 회신 안에 같은 실제 문장이 있어야 한다.
                if send.get('sender_thread_id') != ids[source]:
                    origin, origin_line = native(exchange['source_reply_evidence'], ('wait', 'send_input', 'spawn_agent'))
                    source_state = origin.get('agents_states', {}).get(ids[source], {})
                    if source_state.get('status') != 'completed' or msg not in str(source_state.get('message', '')) or origin_line >= send_line:
                        raise ValueError('부모 전달의 실제 원 회신·시간 순서가 확인되지 않습니다.')
                if reply_lines[target] <= send_line:
                    raise ValueError('반론 전달 이후 상대의 실제 최종 회신이 없습니다.')
                edges.add((source, target))
            expected_edges = {(a, b) for a in ROLES for b in ROLES if a != b}
            if edges != expected_edges:
                raise ValueError('세 역할 간 양방향 실제 교환 6방향이 확인되지 않습니다.')
            evidence['actual_peer_exchange_verified'] = True
            evidence['peer_content_verified'] = True
            evidence['peer_content_visibility'] = 'plaintext'
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            unverified.append('위임·회신·상호 검토 증거 미확인: ' + str(exc))

    try:
        implementation = docs['implementation']
        argv = implementation.get('command_argv')
        if not isinstance(argv, list) or any(not isinstance(x, str) for x in argv):
            fail('실제 명령은 문자열 인수 배열이어야 합니다.')
        elif any(x == '--test-approval' or x.startswith('--test-approval=') or x == 'test' or x == '--evaluation-split=test' for x in argv):
            fail('자동 반복에 닫힌 시험 접근 명령이 있습니다.')
        if state == 'executed' and not any(Path(arg).name == 'launch_job.py' for arg in argv):
            fail('GPU 실행은 승인한 launch_job.py wrapper만 이용해야 합니다.')
        bundle = implementation.get('code_bundle')
        bundle_hashes = None
        if bundle is not None:
            code_dir = Path(bundle.get('directory', ''))
            code_dir = (root / code_dir).resolve() if not code_dir.is_absolute() else code_dir.resolve()
            template = root / 'lab/trading-lab/remote-runtime'
            if code_dir != (folder / 'code').resolve() or not code_dir.is_dir():
                fail('실험 코드 복사본은 이번 iteration/code여야 합니다.')
            bundle_hashes = bundle.get('code_hashes')
            if not isinstance(bundle_hashes, dict) or not bundle_hashes:
                fail('실험 코드 bundle 전체 파일 해시가 없습니다.')
            else:
                for name, hashed in bundle_hashes.items():
                    file = artifact({'path': str(code_dir / name), 'sha256': hashed})
                    try:
                        file.relative_to(code_dir)
                    except ValueError:
                        fail('bundle 해시가 코드 복사본 밖 파일을 가리킵니다.')
                for name in ('train.py', 'audit.py', 'runtime_config.py', 'common_daily_replay.py', 'origin-snapshot.json'):
                    if name not in bundle_hashes:
                        fail('실행·감사 bundle 필수 파일 누락: ' + name)
                for name in ('common_daily_replay.py', 'origin-snapshot.json'):
                    if bundle_hashes.get(name) != digest(scoped(str(template / name))):
                        fail('고정 계좌 엔진 또는 원본 기준 변경: ' + name)
                if not isinstance(bundle.get('approved_change'), str) or not bundle['approved_change'].strip():
                    fail('근거 가설에 따른 한 가지 승인 변경 설명이 없습니다.')
            if state == 'executed':
                values = [argv[n + 1] for n, x in enumerate(argv[:-1]) if x == '--code-dir'] + [x.split('=', 1)[1] for x in argv if x.startswith('--code-dir=')]
                if len(values) != 1:
                    fail('승인 bundle을 실제 wrapper --code-dir에 연결해야 합니다.')
                else:
                    selected = Path(values[0])
                    selected = (root / selected).resolve() if not selected.is_absolute() else selected.resolve()
                    if selected != code_dir:
                        fail('실제 wrapper 코드 경로와 승인 bundle이 다릅니다.')
        elif state == 'executed':
            fail('새 실험은 반복별 code bundle과 변경·대조를 기록해야 합니다.')
        run = implementation.get('actual_execution')
        result_artifacts = decision.get('result_artifacts')
        if not isinstance(result_artifacts, list):
            fail('결과 artifact 배열이 필요합니다.')
        if state in ('blocked', 'research_only'):
            if run is not None or review.get('metrics') is not None:
                fail('미실행 상태에 실제 실행 또는 성능 수치가 있습니다.')
            if decision.get('improved') is not False:
                fail('미실행을 성능 개선으로 표시했습니다.')
            evidence['experiment_verified'] = False
        elif state == 'executed':
            if not isinstance(run, dict) or run.get('exit_code') != 0 or run.get('command_argv') != argv or not run.get('started_at') or not run.get('ended_at') or run.get('kind') not in ('training', 'diagnostic'):
                fail('실험 완료의 실제 실행 계약이 없습니다.')
            else:
                if not isinstance(run.get('device'), str) or not run['device'].startswith('cuda:'):
                    fail('승인 GPU 실행 증거가 없습니다.')
                for key in ('log', 'results', 'ledger'):
                    artifact(run[key])
                if run['kind'] == 'training':
                    artifact(run['model'])
                if not result_artifacts or run['results'] not in result_artifacts or run['ledger'] not in result_artifacts:
                    fail('판정이 실제 결과·원장 artifact에 연결되지 않았습니다.')
                result = parse_json(artifact(run['results']).read_text())
                if result.get('status') != 'COMPLETED' or result.get('evaluation_split') != 'validation' or result.get('test_evaluations') != 0 or result.get('selection_used_test') is not False or not numeric_zero(result.get('paid_api_krw')):
                    fail('실제 결과 상태·개발 전용·0원 계약이 다릅니다.')
                if run['kind'] == 'training' and result.get('actual_training_started') is not True:
                    fail('실제 학습이 시작되지 않았습니다.')
                if result.get('device') != run.get('device'):
                    fail('실제 결과 장치가 실행 계약과 다릅니다.')
                if result.get('preregister', {}).get('code_sha256') != {name: value for name, value in (bundle_hashes or {}).items() if name.endswith('.py')}:
                    fail('실제 worker의 사전등록 코드 해시와 승인 bundle이 다릅니다.')
                if result.get('seed') not in h.get('seeds', []):
                    fail('실제 seed가 사전등록에 없습니다.')
                observed_seeds = set()
                for ref in result_artifacts:
                    p = artifact(ref)
                    if p.suffix != '.json':
                        continue
                    candidate = parse_json(p.read_text())
                    if isinstance(candidate, dict) and candidate.get('status') == 'COMPLETED' and 'results' in candidate:
                        if candidate.get('evaluation_split') != 'validation' or candidate.get('test_evaluations') != 0 or candidate.get('selection_used_test') is not False or not numeric_zero(candidate.get('paid_api_krw')):
                            fail('병렬 결과의 개발 전용·0원 계약 불일치')
                        observed_seeds.add(candidate.get('seed'))
                if observed_seeds != set(h.get('seeds', [])):
                    fail('사전등록 seed 전체 완료 결과가 없습니다. 부분 완료로 기록해야 합니다.')
                command = raw_items.get(run['command_evidence']['line'], {})
                ref = run['command_evidence']
                if ref.get('line_sha256') != raw_line_hashes.get(ref.get('line')) or command.get('id') != ref.get('item_id') or command.get('type') != 'command_execution' or command.get('status') != 'completed' or command.get('exit_code') != 0:
                    fail('주 에이전트 실제 실행 tool 로그가 확인되지 않습니다.')
                # raw command에 등록한 인수가 실제 들어가야 한다. shell parsing은 금지.
                if any(arg not in str(command.get('command', '')) for arg in argv):
                    fail('사전등록 명령과 raw 실행 명령이 연결되지 않습니다.')
                if not isinstance(review.get('metrics'), dict) or not review.get('checks'):
                    fail('실제 성능 지표·독립 검증이 없습니다.')
                else:
                    metric_keys = ('cumulative_return', 'sharpe_ratio', 'maximum_drawdown', 'turnover')
                    measured = review['metrics']
                    if measured.get('period') != '2024' or measured.get('evaluation_fee') != .001 or measured.get('unit') != 'fraction' or set(measured.get('values', {})) != set(metric_keys):
                        fail('네 지표·단위·기간·비용의 정규화 계약이 없습니다.')
                    for value in measured.get('values', {}).values():
                        if type(value) not in (int, float) or value != value or abs(value) == float('inf'):
                            fail('비유한 성능 지표가 있습니다.')
                    actual_metrics = (result.get('results') or [{}])[0].get('validation', {})
                    for key in metric_keys:
                        reported, actual = measured.get('values', {}).get(key), actual_metrics.get(key)
                        if type(reported) not in (int, float) or type(actual) not in (int, float) or not math.isclose(reported, actual, rel_tol=1e-10, abs_tol=1e-12):
                            fail('실제 results와 review의 지표 불일치: ' + key)
                    # 정체 카운터를 초기화하는 개선은 고정 equal31에 대한 네 지표 Pareto 우위다.
                    comparator = next((x.get('validation', {}) for x in result.get('results', []) if x.get('model') == '30종목+현금 균등'), {})
                    if all(type(actual_metrics.get(k)) in (int, float) and type(comparator.get(k)) in (int, float) for k in metric_keys):
                        changes = [actual_metrics['cumulative_return'] - comparator['cumulative_return'], actual_metrics['sharpe_ratio'] - comparator['sharpe_ratio'], comparator['maximum_drawdown'] - actual_metrics['maximum_drawdown'], comparator['turnover'] - actual_metrics['turnover']]
                        improvement = all(x >= -1e-12 for x in changes) and any(x > 1e-12 for x in changes)
                        if decision.get('improved') is not improvement:
                            fail('정체 초기화용 개선 판정과 equal31 실제 Pareto 비교가 다릅니다.')
                        evidence['equal31_pareto_improved'] = improvement
                    else:
                        fail('같은 조건 equal31 대조군 네 지표가 없습니다.')
                    checks = review['checks']
                    for name in ('independent_accounting', 'period_alignment', 'metric_recalculation', 'input_cutoffs', 'preservation'):
                        matched = [c for c in checks if isinstance(c, dict) and c.get('name') == name and c.get('status') == 'PASS']
                        if len(matched) != 1:
                            fail('필수 독립 검산 항목 통과가 없습니다: ' + name)
                        else:
                            audit_path = artifact(matched[0]['evidence'])
                            audit = parse_json(audit_path.read_text())
                            if audit.get('status') != 'PASS' or audit.get('run_id') != result.get('run_id') or audit.get('job_id') != result.get('job_id'):
                                fail('독립 감사의 같은 작업·PASS 연결 실패: ' + name)
                            stateful=result.get('execution_contract')
                            stateful_metrics=None
                            if stateful:
                                stateful_metrics=registered_stateful_audit(root,code_dir,result,audit,audit_path)
                            elif audit.get('code_sha256') != result.get('preregister', {}).get('code_sha256'):
                                fail('독립 감사가 같은 승인 코드 bundle에 연결되지 않았습니다.')
                            input_sha = audit.get('input_sha256', audit.get('input_hashes', {}))
                            if not isinstance(input_sha, dict) or input_sha.get('results.json') != run['results']['sha256'] or input_sha.get('ledger.json') != run['ledger']['sha256']:
                                fail('독립 감사가 같은 results·ledger 해시에 연결되지 않습니다: ' + name)
                            audited_metrics = stateful_metrics if stateful_metrics is not None else audit.get('verified_metrics', {}).get((result.get('results') or [{}])[0].get('model'), {})
                            for key in metric_keys:
                                reported, actual = measured.get('values', {}).get(key), audited_metrics.get(key)
                                if type(reported) not in (int, float) or type(actual) not in (int, float) or not math.isclose(reported, actual, rel_tol=1e-10, abs_tol=1e-12):
                                    fail('독립 감사와 review 지표 연결 실패: ' + key)
                evidence['experiment_verified'] = not errors
        elif state in ('failed', 'partial'):
            evidence['experiment_verified'] = False
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        fail('실제 실행·결과 검산 실패: ' + str(exc))

    evidence['unverified_reasons'] = unverified
    if errors:
        final = 'INVALID'
    elif state == 'blocked':
        final = 'BLOCKED'
    elif unverified:
        final = 'UNVERIFIED'
    else:
        final = {'executed': 'PASS', 'research_only': 'RESEARCH_ONLY', 'failed': 'FAILED', 'partial': 'PARTIAL'}[state]
    return {'status': final, 'errors': errors + unverified, 'evidence': evidence, 'decision': decision}
