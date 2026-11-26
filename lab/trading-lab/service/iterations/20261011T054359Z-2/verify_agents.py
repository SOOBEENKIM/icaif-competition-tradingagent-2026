"""감독기의 읽기 전용 persisted 증거를 현재 가설 SHA에 연결한다."""
from cycle_io import *
import sys
sys.path.insert(0, str(LAB / 'remote-service'))
from contracts import validate_persisted_agents

def verify(name):
    events = [json.loads(s) for s in (FOLDER / 'codex-events.jsonl').read_text().splitlines() if s.strip()]
    parents = {e['thread_id'] for e in events if e.get('type') == 'thread.started'}
    assert len(parents) == 1
    report = validate_persisted_agents(FOLDER, ROOT, IDS, next(iter(parents)),
              read(FOLDER / 'launch.json')['started_at'], sha(FOLDER / 'hypothesis.json'))
    write(FOLDER / name, report)
    print(json.dumps(report, ensure_ascii=False))
    return report

if __name__ == '__main__':
    result = verify(sys.argv[1])
    raise SystemExit(0 if result['status'] == 'PASS' else 3)
