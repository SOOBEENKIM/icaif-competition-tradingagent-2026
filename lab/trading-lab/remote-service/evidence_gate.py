"""근거 부족 대기의 영구 latch와 명시적으로 게시된 새 연구 근거 검사."""
import hashlib
import json
import os
import re
import stat
from pathlib import Path

WAIT = '근거 부족 대기'
KINDS = {'literature', 'rules', 'training_analysis', 'data_provenance'}
MAX_ARTIFACT = 1024 * 1024
SECRET = re.compile(r'-----BEGIN .*PRIVATE KEY-----|\bsk-(?:proj-)?[A-Za-z0-9_-]{18,}|\bAIza[A-Za-z0-9_-]{30,}|\bgh[pousr]_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{15,}')

def _json(path):
    return json.loads(path.read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)

def _regular(path, anchor, limit):
    parts = path.relative_to(anchor).parts
    if not parts: raise ValueError('근거 파일 경로 필요')
    # 부모 경로 교체 중에도 root 밖으로 탈출하거나 FIFO에서 block하지 않는다.
    directory = os.open(anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    fd = None
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory); directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_size > limit:
            raise ValueError('일반 파일·크기 제한 위반')
        chunks, size = [], 0
        while size <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - size))
            if not chunk: break
            chunks.append(chunk); size += len(chunk)
        if size > limit: raise ValueError('읽기 중 파일 크기 제한 초과')
        return b''.join(chunks)
    finally:
        if fd is not None: os.close(fd)
        os.close(directory)

class EvidenceGate:
    def __init__(self, root, timestamp):
        self.root = Path(root).resolve()
        self.lab = self.root / 'lab/trading-lab'
        self.path = self.lab / 'service/evidence-gate.json'
        self.inbox = self.lab / 'research-evidence/requests'
        self.artifacts = self.lab / 'research-evidence/artifacts'
        self.timestamp = timestamp
        self.last_errors = []
        if self.path.exists():
            self.data = _json(self.path)
            if not isinstance(self.data, dict) or self.data.get('schema_version') != 1 or type(self.data.get('waiting')) is not bool:
                raise ValueError('근거 대기 원장 손상 · 자동 실행 차단')
            for k in ('baseline_digests', 'consumed_digests'):
                if not isinstance(self.data.get(k), list) or any(not isinstance(x,str) or not re.fullmatch('[0-9a-f]{64}', x) for x in self.data[k]):
                    raise ValueError('근거 대기 원장 해시 손상 · 자동 실행 차단')
            seen=self.data.setdefault('processed_cycle_ids', [self.data['processed_cycle_id']] if self.data.get('processed_cycle_id') else [])
            if not isinstance(seen,list) or any(not isinstance(x,str) for x in seen):
                raise ValueError('근거 대기 원장 반복 ID 손상 · 자동 실행 차단')
        else:
            self.data = {'schema_version': 1, 'waiting': False, 'baseline_digests': [], 'consumed_digests': [], 'source_cycle_id': None, 'processed_cycle_id': None, 'processed_cycle_ids': [], 'last_claim': None}

    @property
    def waiting(self): return self.data['waiting']

    def save(self):
        self.data['updated_at'] = self.timestamp()
        _write(self.path, self.data)

    def parse_request(self, path):
        path.relative_to(self.inbox)
        payload = _regular(path, self.root, 32768)
        d = json.loads(payload.decode('utf-8'), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        if d.get('schema_version') != 1 or not isinstance(d.get('evidence_id'), str) or not re.fullmatch('[A-Za-z0-9_-]{1,80}', d['evidence_id']):
            raise ValueError('근거 ID/스키마 오류')
        reason = d.get('reason')
        if not isinstance(reason, str) or not 20 <= len(reason.strip()) <= 4000 or SECRET.search(reason):
            raise ValueError('새 근거·기존 실패와의 연결 설명 필요')
        if d.get('scope') != 'training_only_or_public_research' or type(d.get('paid_api_krw')) is not int or d['paid_api_krw'] != 0 or d.get('closed_test_periods') != ['2025']:
            raise ValueError('훈련/공개 근거·API0·닫힌 시험 계약 오류')
        refs = d.get('artifacts')
        if not isinstance(refs, list) or not 1 <= len(refs) <= 16:
            raise ValueError('근거 파일은1~16개')
        clean, digests, total = [], set(), 0
        for ref in refs:
            rel = ref.get('path')
            if not isinstance(rel, str) or Path(rel).is_absolute() or '..' in Path(rel).parts:
                raise ValueError('근거는 지정 폴더의 상대 경로만 허용')
            if ref.get('kind') not in KINDS or not re.fullmatch('[0-9a-f]{64}', ref.get('sha256', '')):
                raise ValueError('근거 종류/해시 오류')
            p = self.root / rel
            p.relative_to(self.artifacts)
            if p.suffix.lower() not in {'.txt', '.json', '.csv'}:
                raise ValueError('근거는 UTF8 txt/json/csv만 허용')
            raw = _regular(p, self.root, MAX_ARTIFACT)
            total += len(raw)
            if total > 2 * MAX_ARTIFACT: raise ValueError('근거 묶음2MiB 제한')
            body = raw.decode('utf-8')
            if not body.strip() or SECRET.search(body): raise ValueError('빈 자료 또는 인증 비밀 의심 근거 제외')
            digest = hashlib.sha256(raw).hexdigest()
            if digest != ref['sha256']: raise ValueError('근거 내용SHA 불일치')
            clean.append({'path': rel, 'sha256': digest, 'kind': ref['kind']}); digests.add(digest)
        identity = hashlib.sha256('\n'.join(sorted(digests)).encode()).hexdigest()
        return {'evidence_id': d['evidence_id'], 'reason': reason, 'scope': d['scope'], 'artifacts': clean, 'digests': sorted(digests), 'fingerprint': identity, 'request_path': str(path.relative_to(self.root))}

    def scan(self):
        self.last_errors = []
        if not self.inbox.exists(): return []
        if self.inbox.is_symlink():
            self.last_errors = ['근거 요청 폴더 symlink 금지']; return []
        paths = []
        for p in self.inbox.glob('*.json'):
            paths.append(p)
            if len(paths) > 64: break
        if len(paths) > 64:
            self.last_errors = ['근거 요청 파일64개 제한 · 게시 자료 정리 필요']; return []
        result = []
        for path in sorted(paths):
            try: result.append(self.parse_request(path))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
                self.last_errors.append(path.name + ': ' + str(e))
        return result

    def observe(self, record):
        """검증 완료된 감독 결과만 대기 요청으로 인정. 원장 변경은1회."""
        if not record or record.get('completed_review_cycle') is not True or record.get('preservation_passed') is not True or record.get('leftover_gpu_pids') != [] or record.get('exit_code') != 0:
            return
        audit = record.get('contract_audit') or {}
        if audit.get('status') not in {'PASS', 'RESEARCH_ONLY', 'BLOCKED'}: return
        cid = record.get('cycle_id')
        if not cid or cid in self.data['processed_cycle_ids']: return
        decision = audit.get('decision') or record.get('decision') or {}
        if decision.get('requested_supervisor_state') == WAIT:
            if not self.waiting:
                # 대기 시작 전에 이미 게시된 자료는 새 근거로 재사용하지 않는다.
                self.data['baseline_digests'] = sorted({h for r in self.scan() for h in r['digests']})
            self.data.update(waiting=True, source_cycle_id=cid, reason=decision.get('next_action') or decision.get('reason') or WAIT)
        self.data['processed_cycle_id'] = cid
        self.data['processed_cycle_ids'].append(cid)
        claim = self.data.get('last_claim')
        if claim and claim.get('cycle_id') == cid:
            claim['status'] = 'completed'; claim['completed_at'] = self.timestamp()
            # 한 근거는 한 반복만 허용. 추가 자동 검토에는 또 다른 실제 근거가 필요하다.
            self.data.update(waiting=True, source_cycle_id=cid)
        self.save()

    def preview(self):
        if not self.waiting: return None
        known = set(self.data['baseline_digests']) | set(self.data['consumed_digests'])
        for candidate in self.scan():
            if set(candidate['digests']) - known: return candidate
        return None

    def reserve(self, candidate, cycle_id):
        """guard 이후, Popen 이전 fsync. 재시작은 예약한 근거를 재실행하지 않음."""
        fresh = self.parse_request(self.root / candidate['request_path'])
        if fresh != candidate: raise ValueError('검사 이후 근거 변경 · 실행 차단')
        known = set(self.data['baseline_digests']) | set(self.data['consumed_digests'])
        if not set(fresh['digests']) - known: raise ValueError('이미 처리한 근거')
        self.data['consumed_digests'] = sorted(set(self.data['consumed_digests']) | set(fresh['digests']))
        claim = dict(fresh, cycle_id=cycle_id, source_cycle_id=self.data.get('source_cycle_id'), status='reserved', reserved_at=self.timestamp())
        self.data['last_claim'] = claim
        self.save()
        return claim

    def summary(self):
        return {'waiting': self.waiting, 'source_cycle_id': self.data.get('source_cycle_id'), 'reason': self.data.get('reason'), 'request_directory': str(self.inbox), 'artifact_directory': str(self.artifacts), 'consumed_content_hashes': len(self.data['consumed_digests']), 'poll_seconds': 60, 'input_errors': self.last_errors, 'last_claim': self.data.get('last_claim')}

def latest_supervisor_record(history, fallback):
    """미검증/실패가 뒤에 쌓여도 마지막 검증된 대기 요청을 복구."""
    def requested(d):
        if not isinstance(d,dict): return False
        audit=d.get('contract_audit') or {}
        decision=audit.get('decision') or d.get('decision') or {}
        return d.get('completed_review_cycle') is True and d.get('preservation_passed') is True and d.get('leftover_gpu_pids') == [] and d.get('exit_code') == 0 and audit.get('status') in {'PASS','RESEARCH_ONLY','BLOCKED'} and decision.get('requested_supervisor_state') == WAIT
    latest = fallback if requested(fallback) else None
    if history.exists():
        for line in history.read_text().splitlines():
            try: d = json.loads(line)
            except ValueError: continue
            if requested(d) and d.get('cycle_id'): latest = d
    return latest
