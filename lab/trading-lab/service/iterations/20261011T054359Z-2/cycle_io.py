"""이번 반복의 부모 전용 원자 기록·원장 추가·읽기 검산 도우미."""
import datetime, fcntl, hashlib, json, os
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
LAB = FOLDER.parents[2]
ROOT = LAB.parents[1]
CID = FOLDER.name
ROLES = ('model_strategy', 'rules_reviewer', 'validation_reviewer')
IDS = {r: '/root/' + r for r in ROLES}

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def artifact(p):
    p = Path(p).resolve()
    assert p.is_relative_to(ROOT) and p.is_file()
    return {'path': str(p), 'sha256': sha(p)}

def write(p, value):
    p = Path(p)
    t = p.with_name(p.name + '.' + str(os.getpid()) + '.tmp')
    with t.open('w') as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(t, p)

def append(name, value):
    with (LAB / 'service' / name).open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def event(kind, text, **extra):
    append('events.jsonl', {'timestamp': now(), 'iteration_id': CID,
                          'from': '주 에이전트', 'type': kind, 'text': text,
                          'summary': True, **extra})

def guard():
    p = ROOT / 'migration/preservation-guard.json'
    d = read(p)
    bad = [r for r, h in d['entries'].items()
           if not (ROOT / r).is_file() or sha(ROOT / r) != h]
    return {'observed_at': now(), 'manifest': artifact(p),
            'checked_files': len(d['entries']), 'passed': not bad, 'mismatches': bad}

if __name__ == '__main__':
    source = LAB / 'remote-verification/cuda-graph-environment/workers/wider_policy_seed_20261010'
    source_refs = [artifact(source / (n + '.json')) for n in
                   ('results', 'independent-audit', 'ledger', 'surrogate_discrepancy', 'architecture-lineage')]
    write(FOLDER / 'source-artifacts.json', {'observed_at': now(), 'source_artifacts': source_refs,
          'previous_decision': artifact(FOLDER.parent / '20261011T052918Z-1/decision.json'),
          'previous_comparison': artifact(FOLDER.parent / '20261011T052918Z-1/paired-results.json'),
          'summary': '실제 시작 근거와 직전 반복의 상충 결과 해시를 확인했다. 닫힌 2025 성과는 열람하지 않았다.'})
    event('사전 검사·실제 위임', '보존 1676파일 일치·backoff 만료·잔여 학습 없음. 이번 부모에서 세 역할을 새로 생성하고 정확한 상대 canonical target을 전달했다.',
          actual_agent_ids=IDS, preflight=artifact(FOLDER / 'preflight.json'),
          process_preflight=artifact(FOLDER / 'process-preflight.json'))
