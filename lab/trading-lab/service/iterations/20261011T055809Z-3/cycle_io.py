"""이번 반복의 부모 전용 원자적 기록과 단일 작성자 원장 추가."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
CID = FOLDER.name
LAB = FOLDER.parents[2]
ROOT = LAB.parent.parent
PYTHON = ROOT / '.venv/bin/python'
ROLES = ('model_strategy', 'rules_reviewer', 'validation_reviewer')
IDS = {r: '/root/' + r for r in ROLES}

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def artifact(p):
    p = Path(p).resolve()
    assert p.is_relative_to(ROOT) and p.is_file()
    return {'path': str(p), 'sha256': sha(p)}

def write(p, value):
    p = Path(p)
    assert p.parent == FOLDER
    tmp = p.with_name(p.name + '.' + str(os.getpid()) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)

def append(name, value):
    assert name in ('events.jsonl', 'results.jsonl')
    with (LAB / 'service' / name).open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())

def event(kind, text, **values):
    append('events.jsonl', {'type': 'parent_event', 'iteration_id': CID,
           'timestamp': now(), 'from': '주 에이전트', 'stage': kind, 'text': text, **values})

def guard():
    p = ROOT / 'migration/preservation-guard.json'
    entries = read(p)['entries']
    bad = [rel for rel, expected in entries.items()
           if not (ROOT / rel).is_file() or sha(ROOT / rel) != expected]
    return {'checked_at': now(), 'status': 'PASS' if not bad else 'FAIL',
            'checked_files': len(entries), 'mismatches': bad, 'manifest': artifact(p)}
