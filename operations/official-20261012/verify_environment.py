"""다른 작업의 패키지 변경으로 검증되지 않은 환경이 실행되는 것을 막는다."""
import importlib.metadata as metadata
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
failures=[]
for line in (here/'requirements-runtime.lock.txt').read_text().splitlines():
    name, expected=line.split('==',1)
    try:
        actual=metadata.version(name)
    except metadata.PackageNotFoundError:
        actual=None
    if actual!=expected:
        failures.append(name)
if failures:
    print('검증된 실행 환경이 변경되어 시작을 차단했습니다. 패키지:', ', '.join(failures))
    sys.exit(78)
print('고정된 실행 환경 버전 확인 통과')
