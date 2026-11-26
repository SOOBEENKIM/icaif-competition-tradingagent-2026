"""공시와 뉴스의 시점별 조회 데이터베이스 및 누락 보완 원장을 구축합니다."""
import gzip
import hashlib
import json
import lzma
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, now, write_json
from temporal_data import archived_availability, canonical_url, company_matches, content_id, day_upper_bound, make_matcher, utc_time

DEST = ROOT / "data/processed/competition_v1"


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    path = DEST / "temporal.sqlite"
    if path.exists():
        raise SystemExit("기존 완성 조회 저장소를 덮어쓰지 않습니다.")
    tmp = path.with_suffix(".building.sqlite")
    if tmp.exists():
        raise SystemExit("이전 미완료 저장소 확인 필요")
    db = sqlite3.connect(tmp)
    db.executescript('''
    CREATE TABLE news(id TEXT PRIMARY KEY, source TEXT, url TEXT, title TEXT, body TEXT,
      published_at INTEGER, published_date TEXT, captured_at INTEGER, available_at INTEGER,
      precision TEXT, strict_eligible INTEGER, evidence TEXT, source_ref TEXT);
    CREATE TABLE news_tickers(id TEXT, ticker TEXT, PRIMARY KEY(id,ticker));
    CREATE TABLE facts(id TEXT PRIMARY KEY,ticker TEXT,taxonomy TEXT,concept TEXT,unit TEXT,
      period_start TEXT,period_end TEXT,accession TEXT,filed TEXT,available_at INTEGER,value REAL,payload TEXT);
    CREATE TABLE filings(id TEXT PRIMARY KEY,ticker TEXT,form TEXT,report_date TEXT,
      filed TEXT,available_at INTEGER,url TEXT,accession TEXT);
    ''')
    aliases = json.loads((ROOT / "configs/news_company_aliases.json").read_text())
    universe = set(aliases)
    matcher = make_matcher(aliases)
    counts = Counter()
    rejected = Counter()
    days = defaultdict(lambda: defaultdict(set))
    sources = []

    def add_news(source, url, title, body, published, published_date, captured, available, strict, evidence, source_ref, tickers):
        if not tickers or not title or available is None:
            rejected[source + ":관련성 또는 시각 누락"] += 1
            return
        if not "2020-01-01" <= published_date <= "2026-10-12":
            rejected[source + ":기간 밖"] += 1
            return
        # 가용 시각이 다른 같은 기사는 버전으로 보존합니다. 조회에서 동일 URL/제목 중복을 제거합니다.
        identity = content_id(source, canonical_url(url), title, published_date, available.isoformat())
        inserted = db.execute("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (identity, source, canonical_url(url), title, body, int(published.timestamp()) if published else None, published_date, int(captured.timestamp()) if captured else None, int(available.timestamp()), "초" if strict else "일", int(strict), evidence, source_ref)).rowcount
        counts[source] += inserted
        for ticker in sorted(tickers):
            db.execute("INSERT OR IGNORE INTO news_tickers VALUES (?,?)", (identity, ticker))
            days[source][published_date].add(ticker)

    # 정밀 시각 자료: 원천에 저장된 발행 시각과 과거 수집 시각을 동시에 요구합니다.
    for source_path in sorted((ROOT / "data/raw/external/yahoo_drinkall/6d997eb7c829").glob("*.xz")):
        sources.append({"path": str(source_path.relative_to(ROOT)), "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest()})
        with lzma.open(source_path, "rt", encoding="utf-8") as stream:
            articles = json.load(stream)
        for index, row in enumerate(articles):
            text = (row.get("title") or "") + " " + (row.get("description") or "") + " " + (row.get("maintext") or "")[:2000]
            matches = company_matches(text, matcher)
            direct = {str(t).upper() for t in row.get("mentioned_companies", [])}
            direct = {"META" if t == "FB" else "GOOGL" if t == "GOOG" else t for t in direct}
            matches &= direct & universe
            try:
                pub = utc_time(row.get("date_publish"), naive_is_utc=True)
                captured = utc_time(row.get("date_download"))
                available = archived_availability(row.get("date_publish"), row.get("date_download"), row.get("date_modify"))
            except (ValueError, TypeError):
                rejected["yahoo_archive:시각 누락·모순"] += 1
                continue
            add_news("yahoo_archive", row.get("url"), row.get("title"), row.get("maintext") or row.get("description"), pub, pub.date().isoformat(), captured, available, True, "원천 저자가 UTC로 명시한 발행 시각 <= 과거 웹 수집 시각; 수집+60초 이후 조회. 독립 WARC 원본 재인증은 아님.", str(source_path.relative_to(ROOT)) + "#" + str(index), matches)
        db.commit()
        print("시각 근거 뉴스 정리", source_path.name, counts["yahoo_archive"], flush=True)

    # 날짜만 있는 자료는 정밀 시각 조회에 넣지 않고, 명시적으로 선택한 지연 뉴스 모드에만 제공합니다.
    for path in sorted((ROOT / "data/processed/news_forecast").rglob("*.jsonl.gz")):
        for index, row in enumerate(read_rows(path)):
            matches = company_matches(row["title"], matcher) & universe
            available = day_upper_bound(row["published_date"], row.get("modified_date"), row["archive_partition_date"])
            add_news("forecast_day", row["url"], row["title"], None, None, row["published_date"], None, available, False, "날짜 단위 원천. 발행·수정·파티션 날짜의 이틀 뒤 UTC 자정이라는 연구 가정; 장중 공개 시각 검증 아님.", str(path.relative_to(ROOT)) + "#" + str(index), matches)
        db.commit()
    print("기존 날짜 뉴스 정리", counts["forecast_day"], flush=True)

    path = ROOT / "data/raw/external/alfonso_news/6440e2333bfa/news.parquet"
    sources.append({"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    columns = ["hash", "ticker", "title", "pub_date", "rss_url", "from_date", "to_date"]
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=10000):
        for row in batch.to_pylist():
            # 원천의 검색 종목 라벨은 실제 제목과 자주 다르므로 제목에서 다시 연결합니다.
            matches = company_matches(row["title"], matcher) & universe
            try:
                available = day_upper_bound(row["pub_date"], row["to_date"])
            except (ValueError, TypeError):
                rejected["alfonso_day:잘못된 날짜"] += 1
                continue
            add_news("alfonso_day", row["rss_url"], row["title"], None, None, str(row["pub_date"])[:10], None, available, False, "발행일과 검색 종료일 중 늦은 날짜의 이틀 뒤; 검색 기간·AI 감성점수·추론을 현재 시점 피처로 사용하지 않음.", str(path.relative_to(ROOT)) + "#" + row["hash"], matches)
        db.commit()
    print("누락 구간 보완 후보", counts["alfonso_day"], flush=True)

    sec_counts = Counter()
    for path in sorted((ROOT / "data/processed/sec").rglob("*_facts.jsonl.gz")):
        for row in read_rows(path):
            if not row["asof_eligible"] or row["taxonomy"] not in {"us-gaap", "dei"}:
                rejected["SEC:시각 미상 또는 재무 입력 밖 taxonomy"] += 1
                continue
            identity = content_id(row)
            sec_counts["facts"] += db.execute("INSERT OR IGNORE INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (identity, row["ticker"], row["taxonomy"], row["concept"], row["unit"], row.get("start"), row.get("end"), row["accn"], row["filed"], int(utc_time(row["asof_safe_at_utc"]).timestamp()), row["val"], json.dumps(row, ensure_ascii=False))).rowcount
        db.commit()
    for path in sorted((ROOT / "data/processed/sec").rglob("*_filings.jsonl.gz")):
        for row in read_rows(path):
            if row["form"] not in {"10-K", "10-Q", "10-K/A", "10-Q/A", "8-K", "8-K/A"} or not row["asof_safe_at_utc"]:
                continue
            identity = content_id(row["cik"], row["accessionNumber"])
            sec_counts["filings"] += db.execute("INSERT OR IGNORE INTO filings VALUES (?,?,?,?,?,?,?,?)", (identity, row["ticker"], row["form"], row.get("reportDate"), row["filingDate"], int(utc_time(row["asof_safe_at_utc"]).timestamp()), row["source_url"], row["accessionNumber"])).rowcount
        db.commit()
    db.executescript('''CREATE INDEX news_available ON news(available_at,strict_eligible);
    CREATE INDEX news_by_ticker ON news_tickers(ticker,id);
    CREATE INDEX facts_available ON facts(ticker,available_at);
    CREATE INDEX filings_available ON filings(ticker,available_at);
    ''')
    db.commit()
    gap_dates = json.loads((ROOT / "metadata/collection_audit.json").read_text())["news_forecast"]["missing_2021_2025_archive_dates"]
    gap_report = []
    for day in gap_dates:
        strict = sorted(days["yahoo_archive"].get(day, set()))
        candidates = sorted(days["alfonso_day"].get(day, set()) | set(strict))
        gap_report.append({"date": day, "strict_supplement_tickers": strict, "supplement_candidate_tickers": candidates, "fully_restored": False, "status": "일부 기사 보완; 30종목 전체 뉴스 완전성은 미확인" if candidates else "보완 출처에서도 자료 미확보"})
    write_json(ROOT / "metadata/news_gap_resolution_v1.json", {"original_missing_dates": len(gap_dates), "dates_with_strict_supplement": sum(bool(x["strict_supplement_tickers"]) for x in gap_report), "dates_with_any_supplement": sum(bool(x["supplement_candidate_tickers"]) for x in gap_report), "days": gap_report})
    annual = db.execute("SELECT source,substr(published_date,1,4),count(*) FROM news GROUP BY 1,2").fetchall()
    db.close()
    tmp.replace(path := DEST / "temporal.sqlite")
    write_json(ROOT / "metadata/temporal_store_v1.json", {"status": "완료", "completed_at_utc": now(), "database": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "news_by_source": counts, "sec": sec_counts, "excluded": rejected, "news_by_source_year": annual, "new_source_hashes": sources, "mode_default": "strict", "mode_lagged": "날짜만 있는 자료를 지연 경계 가정으로 추가하는 별도 연구 모드; 정밀 시각 검증으로 표현하지 않음", "license_yahoo_archive": "CC-BY-NC-SA-4.0, 비상업 학술 연구용; 원문 재배포 또는 다른 용도 전환은 별도 조건 확인", "training_status": "미실행"})
    print("시점별 조회 저장소 완료", dict(counts), dict(sec_counts), flush=True)


if __name__ == "__main__":
    build()
