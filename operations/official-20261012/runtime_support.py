"""보존 후보를 읽기 전용으로 연결하는 별도 운영 환경."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ASSET = PROJECT / 'source/competition-chat-20261008/outputs/DeepAries_동반하락_추가개선_20261011'
ROOT = ASSET / 'runtime'
CANDIDATE = 'runtime_partial_add50_conviction_reserve2'
IDENTITY = '25e1475c1a1e302f921c1c69d6aa1e20cfc19f0a15dd8dbc934d208be3dd3e36'
PRIVATE = HERE / 'private'
STATE = HERE / 'state'
CREDENTIALS_INPUT = PRIVATE / 'credentials.json'


def verify_preservation():
    manifest = json.loads((HERE / 'candidate-preservation.json').read_text())
    if manifest['identity'] != IDENTITY:
        raise RuntimeError('보존 기준 identity 불일치')
    for name, expected in manifest['files'].items():
        if hashlib.sha256((ASSET / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('보존 후보 파일 불일치')
    return len(manifest['files'])


def load_private_input():
    """프로그램 내부에서만 사용한다. 값·계정 식별자는 반환 로그에 넣지 않는다."""
    fields = ('CODABENCH_TOKEN', 'TWELVEDATA_API_KEY', 'team_id', 'team_token')
    try:
        fd = os.open(CREDENTIALS_INPUT, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd) as f:
            metadata = os.fstat(f.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
                return None, '인증 파일 소유자 또는 권한 확인 필요'
            obj = json.load(f)
        if not isinstance(obj, dict) or any(not isinstance(obj.get(k), str) or not obj[k].strip() for k in fields):
            return None, '인증 파일의 네 항목 입력 대기'
        if any(obj[k] != obj[k].strip() or '\n' in obj[k] or '\r' in obj[k] for k in fields):
            return None, '인증 입력 공백 또는 줄바꿈 확인 필요'
        return {k: obj[k] for k in fields}, None
    except FileNotFoundError:
        return None, '인증 파일 입력 대기'
    except (OSError, ValueError, TypeError):
        return None, '인증 파일 형식 확인 필요'


def import_preserved():
    verify_preservation()
    # 보존 패키지의 macOS LightGBM 라이브러리보다 설치된 Linux 모듈을 먼저 로딩한다.
    import lightgbm  # noqa: F401
    import torch
    torch.set_num_threads(4)
    sys.path[:0] = [str(ASSET), str(ROOT / 'agent')]
    spec = importlib.util.spec_from_file_location('preserved_official_runner', ROOT / 'official_runner.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
