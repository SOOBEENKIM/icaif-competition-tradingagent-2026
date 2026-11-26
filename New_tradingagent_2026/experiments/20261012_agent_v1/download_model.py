"""인증 정보를 사용하지 않고 고정된 공개 모델 버전을 내려받습니다."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def main():
    info = json.loads((HERE / 'model_source.json').read_text())
    target = ROOT / 'models/Qwen3-4B' / info['sha']
    target.mkdir(parents=True, exist_ok=True)
    names = [n for n in info['files'] if n != '.gitattributes']
    def fetch(name):
        path = target / name
        if not path.exists():
            with requests.get(f"https://huggingface.co/{info['id']}/resolve/{info['sha']}/{name}", stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                with path.with_suffix(path.suffix + '.part').open('wb') as out:
                    for chunk in response.iter_content(8 * 1024 * 1024):
                        out.write(chunk)
            path.with_suffix(path.suffix + '.part').replace(path)
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        print(json.dumps({'file': name, 'bytes': path.stat().st_size, 'status': '완료'}, ensure_ascii=False), flush=True)
        return name, {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        files = dict(pool.map(fetch, names))
    (HERE / 'model_download.json').write_text(json.dumps({'path': str(target), 'revision': info['sha'], 'files': files}, ensure_ascii=False, indent=2) + '\n')

if __name__ == '__main__':
    main()
