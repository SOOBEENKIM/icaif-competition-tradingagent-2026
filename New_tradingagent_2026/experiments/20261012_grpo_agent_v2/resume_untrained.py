"""중단 이력을 보존하고 사전등록 대조군의 남은 두 평가만 완료합니다."""
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timezone

from data_pipeline import HERE, V1, save, sha


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    folder = HERE / 'jobs' / 'untrained_resume'
    folder.mkdir(exist_ok=False)
    protected = json.loads((V1 / 'preservation_before.json').read_text())
    assert all(sha(p) == h for p, h in protected.items())
    original = json.loads((HERE / 'jobs/untrained/status.json').read_text())
    assert original['status'] == '실패 또는 부분 완료'
    state = {
        'job': 'untrained_resume', 'started_at': now(),
        'reason': '1분기 수정 진단 완료 후 사전등록된 나머지 평가 재개',
        'original_interruption_preserved': True,
        'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'stages': [],
    }
    for period in ('2024_Q4', 'legacy_2026'):
        assert not (HERE / 'results' / period / 'untrained/summary.json').exists()
        cmd = [sys.executable, str(HERE / 'runner.py'), 'evaluate',
               '--arm', 'untrained', '--period', period, '--seed', '17', '--epoch', '1']
        entry = {'period': period, 'command': cmd, 'timeout_seconds': 1800,
                 'status': '실행 중', 'started_at': now()}
        state['stages'].append(entry)
        save(folder / 'status.json', state)
        with (folder / f'{period}.log').open('x') as log:
            process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            entry['pid'] = process.pid
            save(folder / 'status.json', state)
            try:
                code = process.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                code = 124
        entry.update(returncode=code, finished_at=now(),
                     status='완료' if code == 0 else '실패 또는 시간초과')
        save(folder / 'status.json', state)
        if code:
            break
    state['preservation_mismatches'] = [p for p, h in protected.items() if sha(p) != h]
    complete = len(state['stages']) == 2 and all(s.get('returncode') == 0 for s in state['stages'])
    state['status'] = '완료' if complete and not state['preservation_mismatches'] else '실패 또는 부분 완료'
    state['finished_at'] = now()
    save(folder / 'status.json', state)
    print(json.dumps(state, ensure_ascii=False), flush=True)
    if state['status'] != '완료':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
