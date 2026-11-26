"""FinMultiTime 공개 ZIP에서 필요한 종목 파일만 HTTP Range로 받습니다."""
import hashlib
import io
import json
import os
import re
import sys
import time
import threading
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, PublicFetcher, now, write_json

REPO = "Wenyan0110/Multimodal-Dataset-Image_Text_Table_TimeSeries-for-Financial-Time-Series-Forecasting"
REVISION = "72d4e97b9acb92651949b8efb22c55676ff633ff"
BASE = "https://huggingface.co/datasets/" + REPO + "/resolve/" + REVISION + "/"


class RemoteZip(io.RawIOBase):
    request_lock = threading.Lock()
    next_request = 0.0

    def __init__(self, url, size, capture_dir=None):
        self.url, self.size, self.position = url, size, 0
        self.received = 0
        self.ranges = []
        self.capture_dir = capture_dir

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else (self.position if whence == 1 else self.size) + offset
        if self.position < 0:
            raise ValueError("음수 위치")
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""
        if size > 150_000_000 or self.received + size > 1_500_000_000:
            raise ValueError("선별 다운로드 상한 초과")
        start, end = self.position, self.position + size - 1
        request = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (start, end), "User-Agent": "NewTradingAgent2026/1.0"})
        with self.request_lock:
            time.sleep(max(0, RemoteZip.next_request - time.monotonic()))
            RemoteZip.next_request = time.monotonic() + 1 / 6
        with urllib.request.urlopen(request, timeout=90) as response:
            expected = "bytes %d-%d/%d" % (start, end, self.size)
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError("서버의 부분 다운로드 응답이 요청 범위와 다릅니다.")
            body = response.read(size + 1)
        if len(body) != size:
            raise ValueError("부분 다운로드 길이 불일치")
        self.position += size
        self.received += size
        self.ranges.append({"start": start, "end": end, "bytes": size, "sha256": hashlib.sha256(body).hexdigest()})
        if self.capture_dir is not None:
            self.capture_dir.mkdir(parents=True, exist_ok=True)
            (self.capture_dir / ("%d-%d.bin" % (start, end))).write_bytes(body)
        return body


def main():
    root = ROOT / "data/raw/external/finmultitime" / REVISION[:12]
    fetcher = PublicFetcher(root, "NewTradingAgent2026/1.0")
    fetcher.fetch(BASE + "README.md", "README.upstream.md")
    fetcher.fetch(BASE + "sp500stock_data_description.csv", "sp500stock_data_description.csv")
    tree = fetcher.json("https://huggingface.co/api/datasets/" + REPO + "/tree/" + REVISION + "/text", "text-tree.json")
    entry = next(x for x in tree if x["path"] == "text/sp500_news.zip")
    source = RemoteZip(BASE + entry["path"], entry["size"])
    universe = json.loads((ROOT / "starter-kit/universe.json").read_text())
    tickers = [t for group in universe["sectors"].values() for t in group]
    manifest = {"source": "https://huggingface.co/datasets/" + REPO, "revision": REVISION, "dataset_license_label": "MIT", "paper": "https://arxiv.org/abs/2506.05019", "archive_url": BASE + entry["path"], "archive_bytes": entry["size"], "archive_lfs_sha256": entry.get("lfs", {}).get("oid"), "archive_full_sha256_locally_verified": False, "status": "ZIP 목록 확인 중", "started_at_utc": now(), "files": [], "limitations": ["원 논문은 Nasdaq 수집 자료라고 설명함; 개별 발행사 기사 권리는 별도이며 외부 재배포하지 않음", "데이터셋 라이선스 표기만으로 대회용 모든 원문 재사용 권한을 확정하지 않음", "실제 과거 배포 버전·시각과 전 종목 전 기간 완전성은 추가 확인 필요"]}
    output = ROOT / "metadata/news_finmultitime_collection.json"
    write_json(output, manifest)
    with zipfile.ZipFile(source) as archive:
        members = archive.infolist()
        write_json(root / "archive-members.json", [{"name": x.filename, "bytes": x.file_size, "compressed_bytes": x.compress_size, "crc32": x.CRC} for x in members])
        print("ZIP 파일 수", len(members), flush=True)
        selected = []
        for member in members:
            path = Path(member.filename)
            if member.is_dir() or path.is_absolute() or ".." in path.parts:
                continue
            tokens = re.split(r"[/_.\- ]+", member.filename.upper())
            matches = [t for t in tickers if t in tokens or (t == "META" and "FB" in tokens)]
            if matches:
                selected.append((member, matches))
        manifest["matching_member_count"] = len(selected)
        if not selected:
            manifest["status"] = "종목별 파일명 자동 연결 불가; 목록 확인 필요"
            write_json(output, manifest)
            print("예시 파일명", [x.filename for x in members[:12]], flush=True)
            return
        for member, matches in selected:
            target = root / "members" / member.filename
            if target.exists():
                raise ValueError("기존 뉴스 원본을 덮어쓰지 않습니다.")
            body = archive.read(member)  # zipfile가 CRC를 확인합니다.
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            manifest["files"].append({"path": str(target.relative_to(ROOT)), "archive_member": member.filename, "tickers_by_filename": matches, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "zip_crc_verified": True, "collected_at_utc": now()})
            manifest.update(status="선별 다운로드 중", downloaded_range_bytes=source.received)
            write_json(output, manifest)
            print(member.filename, len(body), flush=True)
    manifest.update(status="종목별 원본 선별 다운로드 완료", completed_at_utc=now(), downloaded_range_bytes=source.received, ranges=source.ranges)
    write_json(output, manifest)


if __name__ == "__main__":
    main()
