"""원본·종료 PID·고정 복사본의 실행 후 읽기 검산."""
from cycle_io import *

def main():
    saved = guard()
    leftovers = []
    errors = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid != os.getuid():
                continue
            argv = (p / 'cmdline').read_bytes().split(b'\0')
            if any(x.endswith((b'/code/train.py', b'/remote-runtime/train.py', b'/remote-runtime/launch_job.py')) for x in argv):
                leftovers.append(int(p.name))
        except FileNotFoundError:
            pass
        except OSError:
            errors.append(int(p.name))
    h = read(FOLDER / 'hypothesis.json')
    hashes = h['preregistration']['code_hashes']
    changed = [n for n, value in hashes.items() if sha(FOLDER / 'code' / n) != value]
    report = {'observed_at': now(), 'preservation': saved,
              'preservation_passed': saved['passed'], 'leftover_gpu_pids': leftovers,
              'unreadable_same_user_pids': errors, 'code_hash_mismatches': changed,
              'passed': saved['passed'] and not leftovers and not errors and not changed}
    write(FOLDER / 'postflight.json', report)
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report['passed'] else 2)

if __name__ == '__main__':
    main()
