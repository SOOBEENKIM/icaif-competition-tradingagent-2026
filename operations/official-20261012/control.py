"""인증값을 표시하지 않는 공식 운영 서비스 제어."""
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
UNIT='icaif-official.service'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('status','stop','dry-run','production'))
    args=parser.parse_args()
    if args.command=='status':
        for name in ('readiness.json','state/status.json'):
            path=HERE/name
            if path.exists():
                print(path.read_text())
        return subprocess.call(['systemctl','--user','show',UNIT,'-p','ActiveState','-p','SubState','-p','UnitFileState'])
    if args.command=='stop':
        return subprocess.call(['systemctl','--user','stop',UNIT])
    if args.command=='production':
        from official_runner import check_release
        check_release()
    subprocess.run(['systemctl','--user','stop',UNIT],check=True)
    mode='production' if args.command=='production' else 'dry_run'
    target=HERE/'service.env';pending=target.with_suffix('.env.pending')
    pending.write_text('ICAIF_MODE='+mode+'\n');pending.replace(target)
    subprocess.run(['systemctl','--user','reset-failed',UNIT],check=True)
    subprocess.run(['systemctl','--user','enable','--now',UNIT],check=True)
    print(json.dumps({'서비스':UNIT,'모드':mode,'주의':'production은 다음 유효 라운드부터 실제 자동 제출을 허용합니다.'},ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
