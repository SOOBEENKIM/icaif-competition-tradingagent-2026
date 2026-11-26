"""새 근거 탐색의 순수 검산기. 실행·게시·파일 쓰기·네트워크 접근을 하지 않는다.

감독기가 보호한 launch/stdout/telemetry가 신뢰 경계다. 문장만으로 열람,
실제 위임, 독립 검산 또는 의미적 새로움을 확정하지 않는다. PASS는 제한된
연구 가설을 게시할 수 있다는 뜻이며 학습·주문·후보 승격 승인이 아니다.

추가 최소 계약:
review.json: evidence_backend=persisted_rollout, actual_agent_ids,
peer_exchanges=[{from_role,to_role,call_ids,content_verified}],
source_checks=[{identity,status:PASS,source_sha256,primary_source_verified,
novelty_verified,reviewer_role:rules_reviewer|validation_reviewer}].
자식 final은 기존 cycle_id/role/status/reviewed_hypothesis_sha256 계약을 쓴다.

문헌 artifact는 JSON으로 source_url/title/publication_date/retrieved_at/body_text,
read_proof={command_evidence:{line,item_id,line_sha256},stdout_excerpt}를 담거나,
txt artifact와 같은 필드를 source.read_proof/source.retrieved_at에 담는다.
stdout_excerpt는 실제 원문과 실제 성공 실행 stdout에 있는 80자 이상 구절이다.
body_sha256은 실제 body_text UTF-8의 해시다. 단일 curl -fLS 원문 URL만 허용한다.
공식 1차 출처 판정은 별도 rules_reviewer check 및 실제 최종 회신에 연결한다.

훈련 분석 source에는 고정 question_id/method_id가 필요하다. analysis_proof는
JSON {status:PASS,split:train,used_years:[2021..2023],closed_test_used:false,
gpu_training:false,paid_api_krw:0,input_artifacts,output_artifact,
execution:{command_evidence,command_argv},independent_check:{status:PASS,
reviewer_role:validation_reviewer,input_artifacts,report:{path,sha256},
command_evidence,command_argv}}를 담는다.
launch.analysis_registry의 감독기 고정 registry를 검산하고 분석 결과.values와
감사 report.verified_values·실제 훈련 timestamp를 대조한다.
두 실제 명령은 다르고 순서대로 완료되며 각각 출력 SHA를 stdout에 남겨야 한다.
입력·출력 해시와 수치를 대조한다. 이 검사는 실행 연결·수치 일관성 검산이며
분석 방법의 독립성·인과성 자체를 증명하는 것은 아니다.
"""
import datetime
import hashlib
import math
import re
import shlex
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

try:
    from .contracts import ROLES, SHA, digest, parse_json, validate_persisted_agents
except ImportError:
    from contracts import ROLES, SHA, digest, parse_json, validate_persisted_agents


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ' 비어 있지 않은 문자열이 필요합니다.')
    return value.strip()


def _identity(value):
    value = unicodedata.normalize('NFKC', _text(value, 'identity')).casefold()
    return re.sub(r'[\s_\-]+', '-', value).strip('-')


def command_argv(command):
    """실제 CLI의 단일 셸 래퍼 한 단계만 해제하고 혼합 실행을 거부한다."""
    raw = _text(command, '실제 native command')
    argv = shlex.split(raw)
    if len(argv) == 3 and ((argv[0] == '/bin/bash' and argv[1] == '-lc') or
                           (argv[0] == '/bin/sh' and argv[1] == '-c')):
        raw = argv[2]
    # 셸 확장·줄바꿈 명령·리다이렉션/파이프는 단일 argv 비교로 검산할 수 없다.
    if any(value in raw for value in ('\n', '\r', '$', '`')):
        raise ValueError('명령 줄바꿈·셸 변수/치환 확장은 허용하지 않습니다.')
    lexer = shlex.shlex(raw, posix=True, punctuation_chars=';&|<>()')
    lexer.whitespace_split = True
    lexer.commenters = ''
    parsed = list(lexer)
    if any(re.fullmatch(r'[;&|<>()]+', token) for token in parsed):
        raise ValueError('혼합 셸 명령·파이프·리다이렉션은 허용하지 않습니다.')
    if parsed and parsed[0] in ('/bin/bash', '/bin/sh', 'bash', 'sh'):
        raise ValueError('중첩 셸 래퍼는 허용하지 않습니다.')
    return parsed


def _url(value):
    parsed = urlsplit(_text(value, '원문 URL'))
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('자격증명 없는 공개 HTTPS 원문 URL이 필요합니다.')
    if parsed.query and re.search(r'(?:key|token|secret|auth|signature)=', parsed.query, re.I):
        raise ValueError('자격증명 의심 URL은 기록하지 않습니다.')
    host = parsed.hostname.casefold().removeprefix('www.')
    if host in ('localhost', '127.0.0.1') or host.endswith('.local'):
        raise ValueError('공개 원문 URL이 아닙니다.')
    return urlunsplit(('https', host, parsed.path.rstrip('/'), '', ''))


def canonical_literature_identity(url, doi=None):
    """실제 원문 주소로 논문 ID를 정규화한다. DOI 인수는 원문에서 확인한 값만 쓴다."""
    url = _url(url)
    parsed = urlsplit(url)
    if parsed.hostname in ('arxiv.org', 'export.arxiv.org'):
        match = re.fullmatch(r'/(?:abs|pdf|html)/((?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7}))(?:v\d+)?(?:\.pdf)?', parsed.path, re.I)
        if match:
            return 'arxiv:' + match.group(1).casefold()
    match = re.search(r'10\.\d{4,9}/[^\s?#]+', parsed.path, re.I)
    if match:
        actual = match.group(0).casefold().rstrip('/')
        if doi and str(doi).casefold().removeprefix('doi:').rstrip('/') != actual:
            raise ValueError('실제 원문 URL의 DOI와 제공한 DOI가 다릅니다.')
        return 'doi:' + actual
    match = re.fullmatch(r'(?:doi:)?(10\.\d{4,9}/[^\s?#]+)', str(doi or ''), re.I)
    if match:
        return 'doi:' + match.group(1).casefold().rstrip('/')
    return 'url:' + url.casefold()


def _known(value):
    value = _text(value, '기존 semantic identity')
    if value.startswith('url:'):
        return 'url:' + _url(value[4:]).casefold()
    if value.startswith(('https://', 'http://')):
        return canonical_literature_identity(value.replace('http://', 'https://', 1))
    if value.casefold().startswith('arxiv:'):
        return re.sub(r'v\d+$', '', value.casefold())
    return _identity(value)


def validate_discovery(folder, root, known_identities):
    """반환 status: PASS/NO_NEW_EVIDENCE/INVALID/UNVERIFIED. 모든 동작은 읽기 전용."""
    root, folder = Path(root).resolve(), Path(folder).resolve()
    errors, missing, identities = [], [], []
    proposal = None
    evidence = {'experiment_verified': False, 'new_evidence_verified': False,
                'actual_delegation_verified': False, 'actual_peer_exchange_verified': False,
                'source_checks': [], 'duplicate_identities': [],
                'semantic_novelty_limit': '고정 논문 ID/질문 ID/방법 ID와 실제 검토를 대조하며 문장 의미의 완전한 동치 판정을 보장하지 않습니다.'}

    def result(status):
        return {'status': status, 'errors': errors + missing, 'proposal': proposal,
                'semantic_identities': identities, 'evidence': evidence}

    def scoped(value):
        value = _text(value, 'artifact path')
        if Path(value).is_absolute():
            raise ValueError('artifact는 root-relative 경로여야 합니다.')
        path = (root / value).resolve()
        path.relative_to(root)
        if not path.is_file():
            raise ValueError('실제 artifact 파일이 없습니다.')
        return path

    def artifact(ref):
        if not isinstance(ref, dict) or not SHA.fullmatch(str(ref.get('sha256', ''))):
            raise ValueError('artifact path·실제 SHA256이 필요합니다.')
        path = scoped(ref.get('path'))
        if digest(path) != ref['sha256']:
            raise ValueError('artifact 실제 SHA256 불일치')
        return path

    def staged(ref):
        path = artifact(ref)
        stage = folder / 'artifacts'
        if stage.resolve() != stage:
            raise ValueError('staging artifacts 폴더의 symlink 이동은 허용하지 않습니다.')
        path.relative_to(stage)
        if path.stat().st_size > 1024 * 1024:
            raise ValueError('탐색 staging artifact는 1MiB 이하로 제한합니다.')
        return path

    def exact_script_command(item, argv, script, interpreter):
        if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(v, str) for v in argv):
            raise ValueError('고정 분석 명령의 실제 argv가 필요합니다.')
        if argv[0] != interpreter or Path(argv[1]).resolve() != script or command_argv(str(item.get('command', ''))) != argv:
            raise ValueError('실제 명령이 고정 registry의 interpreter·script·argv와 다릅니다.')
        if any(v in ('-c', '-m', '--test', '--test-approval', '--evaluation-split=test') for v in argv):
            raise ValueError('탐색에서 임의 실행·닫힌 시험 명령은 허용하지 않습니다.')

    def refs(items):
        if not isinstance(items, list) or not items:
            raise ValueError('분석의 실제 훈련 입력 artifact가 필요합니다.')
        seen, matched = set(), {}
        for ref in items:
            path = artifact(ref)
            key = str(path.relative_to(root))
            if key in seen or ref.get('split') != 'train' or ref.get('closed_test_used') is not False:
                raise ValueError('입력 중복 또는 훈련 전용·닫힌 시험 미사용 계약 불일치')
            seen.add(key)
            matched[key] = ref['sha256']
        return matched

    items, line_hashes, parents = {}, {}, set()

    def native(ref):
        if not isinstance(ref, dict) or type(ref.get('line')) is not int:
            raise ValueError('실제 실행 native 행 참조가 필요합니다.')
        item = items.get(ref['line'], {})
        if (ref.get('line_sha256') != line_hashes.get(ref['line']) or
                item.get('id') != ref.get('item_id') or item.get('type') != 'command_execution' or
                item.get('status') != 'completed' or type(item.get('exit_code')) is not int or item['exit_code'] != 0):
            raise ValueError('감독기 실제 성공 command_execution과 연결되지 않았습니다.')
        return item, ref['line']

    try:
        folder.relative_to(root / 'lab/trading-lab/service/discovery/attempts')
        if folder.parent != (root / 'lab/trading-lab/service/discovery/attempts').resolve():
            raise ValueError('탐색은 canonical service/discovery/attempts 바로 아래여야 합니다.')
        proposal_path = scoped(str((folder / 'hypothesis.json').relative_to(root)))
        proposal = parse_json(proposal_path.read_text())
        if not isinstance(proposal, dict):
            raise ValueError('hypothesis.json은 객체여야 합니다.')
        required = ('discovery_id', 'status', 'reason', 'hypothesis', 'sources', 'constraints')
        if set(required) - set(proposal):
            raise ValueError('탐색 가설 필수 필드가 없습니다.')
        if proposal['discovery_id'] != folder.name or proposal['status'] not in ('ready', 'no_new_evidence'):
            raise ValueError('discovery_id·탐색 상태가 다릅니다.')
        _text(proposal['reason'], 'reason')
        if proposal['status'] == 'ready':
            _text(proposal['hypothesis'], '새 근거에 기반한 가설')
        constraints = proposal['constraints']
        if not isinstance(constraints, dict) or type(constraints.get('paid_api_krw')) not in (int, float) or constraints['paid_api_krw'] != 0:
            raise ValueError('유료 API 0원 계약이 필요합니다.')
        if constraints.get('closed_test_periods') != ['2025'] or any(constraints.get(k) is not False for k in ('gpu_training', 'official_orders', 'auto_promote')):
            raise ValueError('2025 폐쇄·GPU 학습/주문/자동승격 금지 계약 불일치')
        if not isinstance(proposal['sources'], list) or len(proposal['sources']) > 8:
            raise ValueError('탐색 sources는 8개 이하 배열이어야 합니다.')
        if proposal['status'] == 'no_new_evidence' and proposal['sources']:
            raise ValueError('새 근거 없음 상태에는 sources를 비워야 합니다.')
        review = parse_json(scoped(str((folder / 'review.json').relative_to(root))).read_text())
        if not isinstance(review, dict) or review.get('evidence_backend') != 'persisted_rollout':
            raise ValueError('실제 persisted 역할 검토 계약이 필요합니다.')
        if review.get('discovery_id', folder.name) != folder.name:
            raise ValueError('review discovery_id가 다릅니다.')
        if not isinstance(known_identities, (list, tuple, set, frozenset)):
            raise ValueError('known_identities는 이전 identity의 배열/집합이어야 합니다.')
        known = {_known(v) for v in known_identities}
        launch = parse_json(scoped(str((folder / 'launch.json').relative_to(root))).read_text())
        if launch.get('cycle_id', folder.name) != folder.name or not launch.get('started_at'):
            raise ValueError('감독기의 이번 탐색 launch가 없습니다.')
        log = scoped(str((folder / 'codex-events.jsonl').relative_to(root)))
        for number, line in enumerate(log.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                event = parse_json(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get('type') == 'thread.started':
                parents.add(event.get('thread_id'))
            if isinstance(event, dict) and event.get('type') == 'item.completed' and isinstance(event.get('item'), dict):
                items[number] = event['item']
                line_hashes[number] = hashlib.sha256(line.encode('utf-8')).hexdigest()
        evidence['codex_log_sha256'] = digest(log)
        checks = review.get('source_checks')
        if not isinstance(checks, list):
            raise ValueError('review.source_checks 배열이 필요합니다.')
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append('탐색 입력 계약 오류: ' + str(exc))
        return result('INVALID')

    parent = next(iter(parents)) if len(parents) == 1 else None
    agents = validate_persisted_agents(folder, root, review.get('actual_agent_ids'), parent,
                                       launch['started_at'], digest(proposal_path))
    evidence.update(agents['evidence'])
    missing.extend(agents['errors'])
    if agents['status'] == 'PASS':
        observed = {(v['from_role'], v['to_role']): set(v['call_ids']) for v in evidence['direct_peer_edges']}
        reported = review.get('peer_exchanges', [])
        if not isinstance(reported, list) or len(reported) != 6:
            missing.append('review에 실제 direct 6방향 교환이 없습니다.')
        else:
            observed_reports = set()
            for exchange in reported:
                if not isinstance(exchange, dict):
                    missing.append('교환 객체가 아닙니다.')
                    continue
                edge = (exchange.get('from_role'), exchange.get('to_role'))
                call_ids = exchange.get('call_ids')
                if edge in observed_reports or edge not in observed or not isinstance(call_ids, list) or not call_ids or not all(isinstance(v, str) for v in call_ids) or set(call_ids) - observed.get(edge, set()):
                    missing.append('실제 direct 교환과 review 역할·call_id가 다릅니다.')
                observed_reports.add(edge)
                if type(exchange.get('content_verified')) is not bool or (not evidence['peer_content_verified'] and exchange['content_verified'] is not False):
                    missing.append('비가시 교환 본문을 검증 완료로 기록했습니다.')
            if observed_reports != set(observed):
                missing.append('review에 6방향 교환을 빠짐없이 연결하지 않았습니다.')

    for source in proposal['sources']:
        try:
            if not isinstance(source, dict) or source.get('kind') not in ('literature', 'training_analysis'):
                raise ValueError('허용된 문헌/훈련 분석 source가 아닙니다.')
            for field in ('identity', 'title', 'relevance', 'novelty_vs_prior'):
                _text(source.get(field), field)
            path = staged(source)
            if path.suffix not in ('.txt', '.json', '.csv'):
                raise ValueError('source artifact는 txt/json/csv만 허용합니다.')
            matching = [c for c in checks if isinstance(c, dict) and c.get('identity') == source['identity']]
            if len(matching) != 1:
                raise ValueError('source별 유일한 실제 역할 검토 기록이 없습니다.')
            check = matching[0]
            role = 'rules_reviewer' if source['kind'] == 'literature' else 'validation_reviewer'
            if check.get('status') != 'PASS' or check.get('source_sha256') != source['sha256'] or check.get('reviewer_role') != role or check.get('novelty_verified') is not True:
                raise ValueError('source의 현재 artifact SHA·역할·새로움 검토 불일치')
            if source['kind'] == 'literature':
                url = _url(source['url'])
                identity = canonical_literature_identity(url)
                if source.get('primary_source') is not True or check.get('primary_source_verified') is not True:
                    raise ValueError('공식 1차 출처의 별도 규정 검토가 필요합니다.')
                date = _text(source.get('publication_date'), '실제 원문 publication_date')
                datetime.date.fromisoformat(date)
                doc = parse_json(path.read_text()) if path.suffix == '.json' else source
                if not isinstance(doc, dict):
                    raise ValueError('문헌 원문 provenance 객체가 필요합니다.')
                if _url(doc.get('source_url', source.get('url'))) != url or doc.get('title') != source['title'] or doc.get('publication_date') != date:
                    raise ValueError('문헌 원문 URL·제목·출판일 불일치')
                retrieved = datetime.datetime.fromisoformat(_text(doc.get('retrieved_at'), 'retrieved_at').replace('Z', '+00:00'))
                if retrieved.tzinfo is None:
                    raise ValueError('원문 열람 시각에 UTC offset이 필요합니다.')
                launched = datetime.datetime.fromisoformat(launch['started_at'].replace('Z', '+00:00'))
                if retrieved < launched or retrieved > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=2):
                    raise ValueError('이번 탐색 launch 이후 실제 원문 열람 시각이어야 합니다.')
                if datetime.date.fromisoformat(date) > retrieved.date():
                    raise ValueError('열람 시점 이후 출판일을 확정하지 않습니다.')
                body = doc.get('body_text') if path.suffix == '.json' else path.read_text()
                if not isinstance(body, str) or len(body.strip()) < 160:
                    raise ValueError('실제 읽은 원문 텍스트가 없습니다.')
                if doc.get('doi'):
                    if not isinstance(doc['doi'], str) or doc['doi'].casefold().removeprefix('doi:') not in body.casefold():
                        raise ValueError('원문에서 확인하지 않은 DOI는 identity로 사용할 수 없습니다.')
                    identity = canonical_literature_identity(url, doc['doi'])
                proof = doc.get('read_proof')
                if not isinstance(proof, dict):
                    raise ValueError('원문 실제 읽기 proof가 필요합니다.')
                command, _ = native(proof.get('command_evidence'))
                excerpt = _text(proof.get('stdout_excerpt'), '원문 stdout_excerpt')
                if len(excerpt) < 80 or excerpt not in body or excerpt not in str(command.get('aggregated_output', '')):
                    raise ValueError('원문 텍스트와 실제 실행 stdout의 열람 구절 불일치')
                argv = command_argv(str(command.get('command', '')))
                if not argv or argv[0] not in ('curl', '/usr/bin/curl'):
                    raise ValueError('문헌은 승인된 단일 curl 원문 획득 명령을 사용해야 합니다.')
                has_fail, found_url, i = False, False, 1
                while i < len(argv):
                    token = argv[i]
                    if token == source['url'] and not found_url:
                        found_url = True
                    elif token in ('--fail', '--location', '--silent', '--show-error'):
                        has_fail = has_fail or token == '--fail'
                    elif re.fullmatch(r'-[fLsS]+', token):
                        has_fail = has_fail or 'f' in token
                    elif token in ('--max-time', '--connect-timeout') and i + 1 < len(argv):
                        i += 1
                        if not argv[i].isdigit() or not 0 < int(argv[i]) <= 60:
                            raise ValueError('curl timeout은 1~60초여야 합니다.')
                    else:
                        raise ValueError('curl 옵션·쉘혼합·본문 위조 출력 명령은 허용하지 않습니다.')
                    i += 1
                if not has_fail or not found_url:
                    raise ValueError('실제 원문 URL·HTTP 실패 차단 curl 실행이 필요합니다.')
                if doc.get('body_sha256') != hashlib.sha256(body.encode('utf-8')).hexdigest():
                    raise ValueError('문헌 원문 body_sha256이 실제 읽은 본문과 다릅니다.')
            else:
                inputs = refs(source.get('input_artifacts'))
                question = _identity(source.get('question_id'))
                method = _identity(source.get('method_id'))
                registry_path = artifact(launch.get('analysis_registry'))
                if registry_path != (root / 'lab/trading-lab/remote-service/discovery-analysis-registry.json').resolve():
                    raise ValueError('감독기의 canonical 고정 분석 registry가 필요합니다.')
                registry = parse_json(registry_path.read_text())
                methods = registry.get('methods') if isinstance(registry, dict) else None
                if not isinstance(methods, list):
                    raise ValueError('고정 분석 registry.methods 배열이 필요합니다.')
                matches = [m for m in methods if isinstance(m, dict) and _identity(m.get('question_id')) == question and _identity(m.get('method_id')) == method]
                if len(matches) != 1:
                    raise ValueError('감독기 등록 고정 질문·방법 identity와 다릅니다.')
                registered = matches[0]
                # 초기 registry는 manifest를 input_artifacts에 포함했다. 실제 두
                # 고정 스크립트는 NPZ를 입력으로, manifest SHA를 별도 provenance로 쓴다.
                registry_inputs = registered.get('input_artifacts')
                if not isinstance(registry_inputs, list) or not registry_inputs:
                    raise ValueError('고정 registry 입력 배열이 필요합니다.')
                manifest_path = root / 'lab/trading-lab/research-inputs/train-only-manifest.json'
                manifest_refs, data_refs = [], []
                for ref in registry_inputs:
                    (manifest_refs if artifact(ref) == manifest_path else data_refs).append(ref)
                if registered.get('input_manifest') is not None:
                    manifest_refs.append(registered['input_manifest'])
                if not manifest_refs:
                    raise ValueError('고정 registry의 실제 train-only manifest SHA가 필요합니다.')
                manifest_sha = None
                for ref in manifest_refs:
                    if artifact(ref) != manifest_path or ref.get('split') != 'train' or ref.get('closed_test_used') is not False:
                        raise ValueError('보조 manifest는 canonical train-only-manifest.json만 허용합니다.')
                    if manifest_sha is not None and manifest_sha != ref['sha256']:
                        raise ValueError('registry 안의 manifest SHA가 서로 다릅니다.')
                    manifest_sha = ref['sha256']
                if refs(data_refs) != inputs:
                    raise ValueError('고정 registry 훈련 입력 SHA와 다릅니다.')
                analysis_script = artifact(registered.get('analysis_script'))
                audit_script = artifact(registered.get('audit_script'))
                if analysis_script == audit_script or registered['analysis_script']['sha256'] == registered['audit_script']['sha256']:
                    raise ValueError('분석과 독립 감사는 서로 다른 고정 스크립트여야 합니다.')
                interpreter = _text(registry.get('python_executable'), '고정 Python interpreter')
                if not Path(interpreter).is_absolute():
                    raise ValueError('고정 interpreter는 절대 경로여야 합니다.')
                # 고정 질문/방법 ID를 재사용한다. 새 run 이름·문장 말바꿈은 key가 아니다.
                input_identity = hashlib.sha256(parse_json_identity(inputs).encode()).hexdigest()
                identity = 'train:' + input_identity + ':' + question + ':' + method
                proof = parse_json(staged(source.get('analysis_proof')).read_text())
                if not isinstance(proof, dict) or proof.get('status') != 'PASS' or proof.get('split') != 'train':
                    raise ValueError('실제 훈련 분석 proof의 PASS·train 계약이 필요합니다.')
                years = proof.get('used_years')
                if not isinstance(years, list) or not years or any(type(y) is not int or y not in (2021, 2022, 2023) for y in years) or len(set(years)) != len(years):
                    raise ValueError('분석 사용 기간은 2021~2023 훈련 구간만 허용합니다.')
                if proof.get('closed_test_used') is not False or proof.get('gpu_training') is not False or type(proof.get('paid_api_krw')) not in (int, float) or proof['paid_api_krw'] != 0:
                    raise ValueError('훈련 분석의 닫힌 구간 미사용·새 학습 금지·0원 계약 불일치')
                if refs(proof.get('input_artifacts')) != inputs:
                    raise ValueError('분석 실제 입력 SHA가 source와 다릅니다.')
                output = proof.get('output_artifact')
                if artifact(output) != path or output['sha256'] != source['sha256']:
                    raise ValueError('분석 proof의 실제 결과가 등록 source와 다릅니다.')
                run = proof.get('execution')
                if not isinstance(run, dict):
                    raise ValueError('분석 실제 실행 proof가 없습니다.')
                executed, execution_line = native(run.get('command_evidence'))
                exact_script_command(executed, run.get('command_argv'), analysis_script, interpreter)
                if run['command_argv'] != [interpreter, str(analysis_script), '--root', str(root), '--output', str(path)]:
                    raise ValueError('분석 argv는 고정 root와 현재 staging 결과만 사용해야 합니다.')
                independent = proof.get('independent_check')
                if not isinstance(independent, dict) or independent.get('status') != 'PASS' or independent.get('reviewer_role') != 'validation_reviewer' or refs(independent.get('input_artifacts')) != inputs:
                    raise ValueError('별도 검증 역할의 동일 훈련 입력 독립 검산이 없습니다.')
                report_path = staged(independent.get('report'))
                report = parse_json(report_path.read_text())
                if not isinstance(report, dict) or report.get('status') != 'PASS' or report.get('result_sha256') != source['sha256'] or refs(report.get('input_artifacts')) != inputs:
                    raise ValueError('고정 감사의 실제 보고서와 입력·결과 SHA 연결이 다릅니다.')
                if report.get('training_split_verified') is not True:
                    raise ValueError('고정 감사의 실제 훈련 mask·시각 검증이 없습니다.')
                for endpoint in ('max_target_end', 'max_decision_time', 'max_source_end'):
                    value = _text(report.get(endpoint), endpoint)
                    date = datetime.datetime.fromisoformat(value.replace('Z', '+00:00')).date()
                    if date >= datetime.date(2024, 1, 1):
                        raise ValueError('실제 훈련 분석 시각에 2024 이후가 포함됩니다.')
                audited, audit_line = native(independent.get('command_evidence'))
                exact_script_command(audited, independent.get('command_argv'), audit_script, interpreter)
                if independent['command_argv'] != [interpreter, str(audit_script), '--root', str(root), '--result', str(path), '--output', str(report_path)]:
                    raise ValueError('독립 감사 argv는 동일 root와 실제 staging 결과만 사용해야 합니다.')
                if audit_line <= execution_line or audited.get('id') == executed.get('id') or audited.get('command') == executed.get('command'):
                    raise ValueError('분석 실행과 별도 후속 검산을 구분할 수 없습니다.')
                measured = parse_json(path.read_text())
                if not isinstance(measured, dict) or _identity(measured.get('question_id')) != question or _identity(measured.get('method_id')) != method or refs(measured.get('input_artifacts')) != inputs:
                    raise ValueError('실제 분석 결과의 고정 질문·방법·훈련 입력 연결이 다릅니다.')
                if measured.get('input_manifest_sha256') != manifest_sha or report.get('input_manifest_sha256') != manifest_sha:
                    raise ValueError('실제 분석·독립 감사의 별도 train-only manifest SHA가 다릅니다.')
                values, verified = measured.get('values'), report.get('verified_values')
                if not isinstance(values, dict) or not values or not isinstance(verified, dict) or set(values) != set(verified):
                    raise ValueError('실제 분석 수치와 독립 재계산 수치가 없습니다.')
                for key, value in values.items():
                    other = verified[key]
                    if type(value) not in (int, float) or type(other) not in (int, float) or not math.isfinite(value) or not math.isfinite(other) or not math.isclose(value, other, rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError('분석 수치 독립 검산 불일치: ' + str(key))
                for item in (executed, audited):
                    stdout = str(item.get('aggregated_output', ''))
                    if source['sha256'] not in stdout or any(sha not in stdout for sha in inputs.values()):
                        raise ValueError('분석/검산 실제 stdout에 동일 입력·출력 SHA가 없습니다.')
                if independent['report']['sha256'] not in str(audited.get('aggregated_output', '')):
                    raise ValueError('실제 독립 감사 stdout에 감사 보고서 SHA가 없습니다.')
            if identity in identities:
                raise ValueError('이번 탐색 내 semantic identity가 중복되었습니다.')
            identities.append(identity)
            if _known(identity) in known:
                evidence['duplicate_identities'].append(identity)
            evidence['source_checks'].append({'identity': identity, 'kind': source['kind'], 'sha256': source['sha256'], 'status': 'PASS'})
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            missing.append('새 근거 실제 열람·검산 미확인: ' + str(exc))

    if missing:
        return result('UNVERIFIED')
    fresh = [v for v in identities if v not in evidence['duplicate_identities']]
    evidence['fresh_semantic_identities'] = fresh
    if proposal['status'] == 'no_new_evidence' or not fresh:
        return result('NO_NEW_EVIDENCE')
    evidence['new_evidence_verified'] = True
    return result('PASS')


def parse_json_identity(inputs):
    """입력 경로 이동은 새 분석이 아니다. 입력 내용 집합으로 동일성을 검산한다."""
    # 경로 이동·복사로 새 분석으로 등록하지 못하게 실제 내용 SHA 집합을 사용한다.
    return '\n'.join(sorted(set(inputs.values())))
