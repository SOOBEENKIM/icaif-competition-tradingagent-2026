"""공개 데이터 수집: 원본 보존, 출처·해시 기록, 낮은 요청 빈도."""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


class PublicFetcher:
    def __init__(self, run_dir, user_agent, interval=0.6):
        self.run_dir = run_dir
        self.user_agent = user_agent
        self.interval = interval
        self.last_request = 0
        self.records = []
        self.manifest = run_dir / "download_manifest.json"
        if self.manifest.exists():
            self.records = json.loads(self.manifest.read_text())

    def fetch(self, url, relative_path, max_bytes=50_000_000):
        target = self.run_dir / relative_path
        if target.exists():
            body = target.read_bytes()
            digest = hashlib.sha256(body).hexdigest()
            previous = next((x for x in self.records if x.get("path") == relative_path and x.get("status") == "완료"), None)
            if previous and previous["sha256"] == digest and previous["url"] == url:
                return body
            raise ValueError("기존 파일의 출처 또는 해시가 일치하지 않습니다.")
        time.sleep(max(0, self.interval - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        record = {"url": url, "path": relative_path, "requested_at_utc": now()}
        try:
            request = urllib.request.Request(url, headers={"User-Agent": self.user_agent, "Accept": "*/*"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if int(response.headers.get("Content-Length", 0)) > max_bytes:
                    raise ValueError("사전 설정 다운로드 크기 상한 초과")
                temporary = target.with_suffix(target.suffix + ".part")
                temporary.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                count = 0
                with temporary.open("wb") as out:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        count += len(chunk)
                        if count > max_bytes:
                            raise ValueError("다운로드 크기 상한 초과")
                        out.write(chunk)
                        digest.update(chunk)
                os.replace(temporary, target)
                record.update(status="완료", http_status=response.status, bytes=count, sha256=digest.hexdigest(), collected_at_utc=now())
        except Exception as error:
            record.update(status="실패", error_type=type(error).__name__, http_status=getattr(error, "code", None))
            self.records.append(record)
            write_json(self.manifest, self.records)
            raise
        self.records.append(record)
        write_json(self.manifest, self.records)
        return target.read_bytes()

    def json(self, url, relative_path, max_bytes=50_000_000):
        return json.loads(self.fetch(url, relative_path, max_bytes))
