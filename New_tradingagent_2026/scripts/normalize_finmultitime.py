"""FinMultiTime 뉴스 본문 후보를 연도별로 보존하며 입력 적격성은 미승인으로 둡니다."""
import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, now, write_json


def main():
    source = json.loads((ROOT / "metadata/news_finmultitime_collection.json").read_text())
    base = ROOT / "data/processed/news_finmultitime" / source["revision"][:12]
    outputs = []
    excluded = Counter()
    for record in source["files"]:
        path = ROOT / record["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("뉴스 본문 원본의 해시 불일치")
        ticker = path.stem
        handles = {}
        counts = Counter()
        try:
            with path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    original = json.loads(line)
                    try:
                        published = date.fromisoformat(original["Date"])
                    except (ValueError, TypeError, KeyError):
                        excluded["날짜 해석 불가"] += 1
                        continue
                    if not date(2020, 1, 1) <= published <= date(2026, 10, 12):
                        excluded["요청 기간 밖"] += 1
                        continue
                    year = str(published.year)
                    output = base / ("year=" + year) / (ticker + ".jsonl.gz")
                    if year not in handles:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        handles[year] = gzip.open(output.with_suffix(".gz.part"), "wt", encoding="utf-8")
                    row = {"published_date": published.isoformat(), "published_at_utc": None, "asof_safe_at_utc": None, "timestamp_precision": "일", "title": original.get("Article_title"), "article": original.get("Article"), "url": original.get("Url"), "ticker_by_filename": ticker, "stock_symbol_from_source": original.get("Stock_symbol"), "ticker_relevance_verified": False, "point_in_time_verified": False, "training_eligible": False, "source_file": record["path"], "source_file_sha256": record["sha256"], "source_line_number": line_number, "source_revision": source["revision"]}
                    handles[year].write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[year] += 1
        finally:
            for handle in handles.values():
                handle.close()
        for year, count in counts.items():
            path = base / ("year=" + year) / (ticker + ".jsonl.gz")
            os.replace(path.with_suffix(".gz.part"), path)
            outputs.append({"path": str(path.relative_to(ROOT)), "ticker": ticker, "year": year, "rows": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    summary = {"status": "완료", "completed_at_utc": now(), "files": outputs, "rows": sum(x["rows"] for x in outputs), "excluded_from_normalization": excluded, "training_eligible": False, "limitation": "기사 날짜와 파일명 종목만 제공됨. 관련성·원문 공개 및 수정 시각을 확인하기 전 에이전트 입력으로 사용하지 않음."}
    write_json(ROOT / "metadata/news_finmultitime_normalization.json", summary)
    print("뉴스 본문 후보 연도별 정리", summary["rows"], "행", len(outputs), "파일")


if __name__ == "__main__":
    main()
