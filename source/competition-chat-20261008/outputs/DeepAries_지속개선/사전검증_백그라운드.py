"""Detach the Validation runner after hidden credential entry.

No tokens in files, arguments, environment variables, or logs. This is a local
background process, not an always-on remote server or a reboot-persistent service.
"""
import argparse
import datetime as dt
import fcntl
import getpass
import importlib.util
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PRIVATE = BASE / 'agent/manual_private'
LOG = PRIVATE / 'validation_background.log'
PIDFILE = PRIVATE / 'validation_background_pid.json'


def json_line(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def lock(path):
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        raise RuntimeError('ALREADY_RUNNING') from None
    return fd


def save_pid(path):
    data = dict(pid=os.getpid(), started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    temporary = path.with_suffix('.pending')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as output:
        json.dump(data, output)
    temporary.replace(path)
    return data


def detach(task, log, pidfile, held_lock):
    """Double fork, detach terminal/session, redirect all stdio, then run task."""
    read_fd, write_fd = os.pipe()
    offset = log.stat().st_size if log.exists() else 0
    sys.stdout.flush()
    sys.stderr.flush()
    first = os.fork()
    if first:
        os.close(write_fd)
        os.waitpid(first, 0)
        ready, _, _ = select.select([read_fd], [], [], 10)
        if not ready:
            os.close(read_fd)
            raise RuntimeError('BACKGROUND_START_FAILED')
        raw = os.read(read_fd, 4096)
        os.close(read_fd)
        if not raw:
            raise RuntimeError('BACKGROUND_START_FAILED')
        return json.loads(raw), offset
    os.close(read_fd)
    os.setsid()
    second = os.fork()
    if second:
        os._exit(0)
    os.umask(0o077)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    stdin = os.open(os.devnull, os.O_RDONLY)
    output = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.fchmod(output, 0o600)
    os.dup2(stdin, 0)
    os.dup2(output, 1)
    os.dup2(output, 2)
    if stdin > 2:
        os.close(stdin)
    if output > 2:
        os.close(output)
    sys.stdout = os.fdopen(os.dup(1), 'w', buffering=1)
    sys.stderr = os.fdopen(os.dup(2), 'w', buffering=1)
    info = save_pid(pidfile)
    os.write(write_fd, json.dumps(info).encode())
    os.close(write_fd)
    exit_code = 0
    try:
        task()
    except KeyboardInterrupt:
        json_line(dict(status='BACKGROUND_STOPPED_BY_USER'))
    except SystemExit as error:
        exit_code = int(error.code or 0)
    except BaseException as error:
        # Error type only: never dump arbitrary response bodies, locals or keys.
        json_line(dict(status='BACKGROUND_STOPPED', error_type=type(error).__name__))
        exit_code = 2
    finally:
        json_line(dict(status='BACKGROUND_PROCESS_EXITED', exit_code=exit_code))
        os.close(held_lock)
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(exit_code)


def wait_for_running(log, offset, pid, timeout=180):
    until = time.monotonic() + timeout
    with log.open() as stream:
        stream.seek(offset)
        while time.monotonic() < until:
            line = stream.readline()
            if not line:
                time.sleep(.2)
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            status = value.get('status')
            if status == 'VALIDATION_SERVER_PREFLIGHT_OK':
                json_line(value)
            if status in ('VALIDATION_AUTOMATION_RUNNING', 'SELF_TEST_DETACHED'):
                json_line(dict(status='BACKGROUND_RUNNING', pid=pid, phase='validation',
                               log=str(log), terminal_can_close=True))
                return True
            if status in ('BACKGROUND_STOPPED', 'BACKGROUND_PROCESS_EXITED'):
                json_line(value)
                return False
    json_line(dict(status='BACKGROUND_START_NOT_YET_CONFIRMED', pid=pid, log=str(log)))
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remaining-credits', type=int, default=600)
    parser.add_argument('--self-test', action='store_true', help='Detach a dummy process only; no credentials, network or trading.')
    args = parser.parse_args()
    if args.self_test:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            fd = lock(folder / 'test.lock')
            def dummy():
                assert not os.isatty(0) and not os.isatty(1) and not os.isatty(2)
                json_line(dict(status='SELF_TEST_DETACHED', sid=os.getsid(0), pid=os.getpid()))
                time.sleep(.5)
            info, offset = detach(dummy, folder / 'test.log', folder / 'test.pid', fd)
            os.close(fd)
            assert wait_for_running(folder / 'test.log', offset, info['pid'], timeout=10)
            time.sleep(1)
            text = (folder / 'test.log').read_text()
            assert 'BACKGROUND_PROCESS_EXITED' in text
            json_line(dict(status='DETACH_SELF_TEST_OK', uploads=0, source_requests=0, keys_saved=False))
        return
    if args.remaining_credits < 30:
        raise RuntimeError('INSUFFICIENT_CONFIGURED_CREDITS')
    PRIVATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = lock(PRIVATE / 'validation_background.lock')
    try:
        # Check the existing foreground runner before asking for keys or forking.
        check_fd = lock(PRIVATE / 'validation_watch.lock')
        fcntl.flock(check_fd, fcntl.LOCK_UN)
        os.close(check_fd)
        token = getpass.getpass('Homepage personal API token (hidden): ').strip()
        source_key = getpass.getpass('Twelve Data API key (hidden; memory only): ').strip()
        if not token or not source_key:
            raise RuntimeError('EMPTY_KEY')
        def run():
            # Import model/runtime only after fork; avoid forking a Torch thread pool.
            spec = importlib.util.spec_from_file_location('validation_runner', BASE / '사전검증_자동운영.py')
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
            answers = {'Homepage personal API token (hidden): ': token,
                       'Twelve Data API key (hidden; memory only): ': source_key}
            def hidden(prompt):
                if prompt not in answers:
                    raise RuntimeError('Unexpected credential prompt')
                return answers.pop(prompt)
            runner.getpass.getpass = hidden
            sys.argv = [str(BASE / '사전검증_자동운영.py'), '--upload', '--remaining-credits', str(args.remaining_credits)]
            wake = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())],
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                runner.main()
            except runner.AutomationError as error:
                safe = runner.session_redact(str(error), [token, source_key])
                json_line(dict(status='BACKGROUND_STOPPED', error=safe))
                raise SystemExit(2)
            finally:
                wake.terminate()
        info, offset = detach(run, LOG, PIDFILE, fd)
        token = source_key = ''
        # Closing the parent's copy does not release the daemon's inherited lock.
        os.close(fd)
        fd = None
        if not wait_for_running(LOG, offset, info['pid']):
            raise SystemExit(2)
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Cancelled.', flush=True)
    except RuntimeError as error:
        if str(error) == 'ALREADY_RUNNING':
            print('STOP: Existing Validation process is running. Stop the foreground command with Ctrl+C before switching; do not start a duplicate.', flush=True)
        else:
            print('STOP: ' + str(error), flush=True)
        sys.exit(2)
