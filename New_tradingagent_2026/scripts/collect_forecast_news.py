"""공개 뉴스 아카이브의 제목·출처·날짜·URL만 선별 수집합니다."""
import argparse
import concurrent.futures
import fcntl
import gzip
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, PublicFetcher, now, write_json
from collect_news_archive import RemoteZip

REPO = "shash42/forecast-news"
REV = "d0aac8c2f01c20f696806ef1f1c64af68bcdaff8"
BASE = "https://huggingface.co/datasets/" + REPO + "/resolve/" + REV + "/"
RAW = ROOT / "data/raw/external/forecast_news" / REV[:12]
OUT = ROOT / "data/processed/news_forecast" / REV[:12]


def inventory():
    saved = RAW / "parquet-inventory.json"
    if saved.exists():
        return json.loads(saved.read_text())
    url = "https://huggingface.co/api/datasets/" + REPO + "/tree/" + REV + "?recursive=true&limit=1000"
    items = []
    page = 0
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
            links = response.headers.get("Link", "")
        entries = json.loads(body)
        write_json(RAW / ("tree-page-%03d.json" % page), entries)
        items.extend(x for x in entries if x["type"] == "file" and x["path"].endswith(".parquet"))
        following = re.search(r'<([^>]+)>;\s*rel="next"', links)
        url = following.group(1) if following else None
        page += 1
        time.sleep(0.3)
    write_json(saved, items)
    return items


def plain_date(value):
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    if value:
        try:
            return date.fromisoformat(str(value)[:10]).isoformat()
        except ValueError:
            return None
    return None


def work(entry, patterns, start, end):
    partition = entry["path"][:10]
    basename = Path(entry["path"]).stem
    destination = OUT / partition / (basename + ".jsonl.gz")
    record_path = OUT / partition / (basename + ".manifest.json")
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record.get("selection_start") != start or record.get("selection_end") != end:
            # 초기 수집본은 이 고정 범위로만 생성했습니다.
            if "selection_start" in record or (start, end) != ("2020-12-01", "2026-08-31"):
                raise ValueError("기존 뉴스 선별 기간과 요청 기간이 다릅니다.")
        if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == record["output_sha256"]:
            return record
        raise ValueError("기존 뉴스 산출물의 해시 불일치")
    capture = RAW / "ranges" / partition / basename
    source = RemoteZip(BASE + entry["path"], entry["size"], capture_dir=capture)
    file = pq.ParquetFile(source)
    columns = [x for x in ["id", "title", "source", "date", "date_publish", "date_modify", "url"] if x in file.schema_arrow.names]
    rows = file.read(columns=columns).to_pylist()
    selected = []
    counts = {}
    for original in rows:
        title = html.unescape(original.get("title") or "").strip()
        if not title:
            continue
        tickers = sorted({match.lastgroup for match in patterns.finditer(title)})
        if not tickers:
            continue
        published = plain_date(original.get("date_publish"))
        if published is None or not start <= published <= end:
            continue
        modified = plain_date(original.get("date_modify"))
        archive_day = partition.replace("/", "-")
        conservative_day = max(x for x in [published, modified, archive_day] if x)
        safe = datetime.combine(date.fromisoformat(conservative_day) + timedelta(days=2), datetime.min.time(), timezone.utc).isoformat()
        row = {"source_record_id": original.get("id"), "title": title, "source": original.get("source"), "url": original.get("url"), "published_date": published, "modified_date": modified, "archive_partition_date": archive_day, "tickers": tickers, "ticker_match_method": "제목의 회사명·명확한 별칭 매칭; 관련성 확정 아님", "published_at_utc": None, "timestamp_precision": "일", "asof_safe_at_utc": safe, "availability_policy": "발행·수정·아카이브 날짜 중 최댓값의 이틀 뒤 UTC 자정; 정확 공개 시각을 대신하는 보수적 가정", "point_in_time_verified": False, "training_eligible": False, "source_revision": REV}
        selected.append(row)
        for ticker in tickers:
            counts[ticker] = counts.get(ticker, 0) + 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with gzip.open(temporary, "wt", encoding="utf-8") as out:
        for row in selected:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, destination)
    record = {"status": "완료", "source_url": BASE + entry["path"], "source_path": entry["path"], "source_file_bytes": entry["size"], "source_lfs_sha256": entry.get("lfs", {}).get("oid"), "full_source_sha256_verified": False, "downloaded_bytes": source.received, "ranges": source.ranges, "rows_scanned": len(rows), "rows_selected": len(selected), "rows_by_ticker": counts, "output_path": str(destination.relative_to(ROOT)), "output_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "collected_at_utc": now()}
    record.update(selection_start=start, selection_end=end)
    write_json(record_path, record)
    return record


def main(args):
    fetcher = PublicFetcher(RAW, "NewTradingAgent2026/1.0")
    fetcher.fetch(BASE + "README.md", "README.upstream.md")
    aliases = json.loads((ROOT / "configs/news_company_aliases.json").read_text())
    patterns = re.compile(r"(?<!\w)(?:" + "|".join("(?P<" + ticker + ">" + "|".join(re.escape(x) for x in names) + ")" for ticker, names in aliases.items()) + r")(?!\w)", re.I)
    entries = [x for x in inventory() if args.start <= x["path"][:10].replace("/", "-") <= args.end]
    summary = {"source": "https://huggingface.co/datasets/" + REPO, "revision": REV, "license_label": "Apache-2.0", "requested_start": args.start, "requested_end": args.end, "status": "수집 중", "files_planned": len(entries), "files_completed": 0, "files_failed": [], "rows_scanned": 0, "rows_selected": 0, "downloaded_bytes": 0, "rows_by_ticker": {}, "rows_by_partition_year": {}, "started_at_utc": now(), "training_status": "미실행", "limitations": ["뉴스 제목과 URL 메타데이터만 수집; 기사 본문·AI 감성점수는 사용하지 않음", "발행 날짜만 있어 정확한 장중 공개 시각은 미확인", "회사명 제목 매칭에는 오탐과 누락이 있으며 전 뉴스의 완전한 수집을 뜻하지 않음", "데이터셋 라이선스와 개별 기사 권리는 구분하며 외부 재배포하지 않음", "후보 원자료 상태이며 모델 입력 적격성 검증 전 training_eligible=false"]}
    status = ROOT / "metadata/news_forecast_collection.json"
    write_json(status, summary)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, entry, patterns, args.start, args.end): entry for entry in entries}
        for future in concurrent.futures.as_completed(futures):
            entry = futures[future]
            try:
                result = future.result()
                summary["files_completed"] += 1
                for key in ["rows_scanned", "rows_selected", "downloaded_bytes"]:
                    summary[key] += result[key]
                year = entry["path"][:4]
                summary["rows_by_partition_year"][year] = summary["rows_by_partition_year"].get(year, 0) + result["rows_selected"]
                for ticker, count in result["rows_by_ticker"].items():
                    summary["rows_by_ticker"][ticker] = summary["rows_by_ticker"].get(ticker, 0) + count
            except Exception as error:
                summary["files_failed"].append({"path": entry["path"], "error_type": type(error).__name__, "http_status": getattr(error, "code", None)})
            if (summary["files_completed"] + len(summary["files_failed"])) % 50 == 0:
                print("뉴스 파일", summary["files_completed"], "/", len(entries), "실패", len(summary["files_failed"]), "선별 기사", summary["rows_selected"], flush=True)
            write_json(status, summary)
    summary.update(status="수집 완료" if not summary["files_failed"] else "부분 완료", completed_at_utc=now())
    write_json(status, summary)
    print(summary["status"], summary["files_completed"], "파일", summary["rows_selected"], "기사", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2020-12-01")
    parser.add_argument("--end", default="2026-08-31")
    parser.add_argument("--workers", type=int, choices=[1, 2, 3, 4, 8, 12], default=12)
    (ROOT / "metadata").mkdir(parents=True, exist_ok=True)
    with (ROOT / "metadata/news_collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("뉴스 수집기가 이미 실행 중입니다.")
        main(parser.parse_args())
