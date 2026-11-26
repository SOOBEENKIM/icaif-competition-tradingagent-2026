"""원본 실행기는 보존하고, 완료된 제출 상태에서 발생한 통신 실패만 재시작한다."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
UTC = dt.timezone.utc
NETWORK_FAILURE = 'Network request failed; resume this checkpoint or submission ID.'


def now():
    return dt.datetime.now(UTC)


def retry_allowed(root, mode, returncode, started_at):
    """현재 자식의 정확한 오류와 완료 checkpoint를 요구한다. 불명확 상태는 재시도하지 않는다."""
    if returncode != 78:
        return False
    try:
        status = json.loads((root/'state/status.json').read_text())
        if (status.get('status') != '운영 확인 필요'
                or status.get('reason') != NETWORK_FAILURE
                or status.get('uploads_enabled') is not False
                or dt.datetime.fromisoformat(status['checked_at_utc']) < started_at):
            return False
        client = json.loads((root/'private/official'/mode/'client_checkpoint.json').read_text())
        operations = client['operations']
        return isinstance(operations, dict) and all(
            isinstance(op, dict) and op.get('state') == 'finished'
            for op in operations.values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def emit(root, status, **details):
    # 인증값·URL·서버 응답은 전달하지 않는다.
    value = dict(status=status, checked_at_utc=now().isoformat(),
                 paid_llm_requests=0, uploads_enabled=False, **details)
    target = root/'state/status.json'
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.supervisor-', dir=target.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, ensure_ascii=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def supervise(root, mode, *, once=False, check_only=False, prepare_now=False,
              run_child=subprocess.call, sleep=time.sleep):
    command = [sys.executable, '-B', str(root/'official_runner.py'), '--mode', mode]
    for enabled, flag in ((once, '--once'), (check_only, '--check-only'), (prepare_now, '--prepare-now')):
        if enabled:
            command.append(flag)
    failures = 0
    while True:
        started_at = now()
        started_mono = time.monotonic()
        returncode = run_child(command)
        if once or check_only or prepare_now or not retry_allowed(root, mode, returncode, started_at):
            return returncode if returncode >= 0 else 128-returncode
        if time.monotonic()-started_mono >= 600:
            failures = 0
        failures += 1
        delay = (60, 120, 240, 300)[min(failures-1, 3)]
        emit(root, '통신 복구 대기', mode=mode, retry_attempt=failures,
             retry_after_seconds=delay,
             next_retry_at_utc=(now()+dt.timedelta(seconds=delay)).isoformat(),
             reason='미완료 제출 없음 확인. 기존 계좌·후보·마감 검사를 거쳐 실행기를 다시 시작합니다.')
        sleep(delay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('dry_run', 'production'), default='dry_run')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--prepare-now', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    (HERE/'private').mkdir(mode=0o700, exist_ok=True)
    with (HERE/'private/supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print('다른 공식 운영 감시 프로세스가 실행 중입니다.', flush=True)
            return 78
        return supervise(HERE, **vars(args))


if __name__ == '__main__':
    raise SystemExit(main())
