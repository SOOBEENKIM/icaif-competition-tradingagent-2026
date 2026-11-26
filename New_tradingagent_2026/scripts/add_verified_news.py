"""실제 발행사 시각 대조를 통과한 제목을 조회 저장소에 추가합니다."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, now, write_json
from temporal_data import canonical_url, content_id, company_matches, make_matcher, utc_time


def main():
    database = ROOT / "data/processed/competition_v1/temporal.sqlite"
    matcher = make_matcher(json.loads((ROOT / "configs/news_company_aliases.json").read_text()))
    db = sqlite3.connect(database)
    added = 0
    for path in sorted((ROOT / "metadata").glob("publisher_time_verification*_v1.json")):
        for row in json.loads(path.read_text())["results"]:
            if row["status"] != "발행사 메타데이터 확인":
                continue
            candidate = row["source_candidate"]
            matches = company_matches(candidate["title"], matcher)
            pub, available = utc_time(row["published_at"]), utc_time(row["available_at"])
            identity = content_id("publisher_metadata", candidate["url"], candidate["title"], available.isoformat())
            # strict는 날짜만 추정한 모드와 구분한 시각 근거 모드이며, 과거 원문 불변성 인증을 뜻하지 않습니다.
            added += db.execute("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (identity, "publisher_metadata", canonical_url(candidate["url"]), candidate["title"], None, int(pub.timestamp()), candidate["published_date"], None, int(available.timestamp()), "초", 1, "현재 발행사 페이지의 시간대 있는 발행·수정 시각과 보관 제목 대조; 과거 무수정 이력은 미인증. 늦은 시각+15분 사용.", "data/raw/external/publisher_times/20261012/" + row["id"] + ".json")).rowcount
            for ticker in matches:
                db.execute("INSERT OR IGNORE INTO news_tickers VALUES (?,?)", (identity, ticker))
    db.commit()
    db.execute("CREATE INDEX IF NOT EXISTS news_day ON news(published_date,strict_eligible)")
    db.commit()
    total = db.execute("SELECT count(*) FROM news WHERE source='publisher_metadata'").fetchone()[0]
    gap_path = ROOT / "metadata/news_gap_resolution_v1.json"
    gaps = json.loads(gap_path.read_text())
    for day in gaps["days"]:
        matches = [x[0] for x in db.execute("SELECT DISTINCT ticker FROM news JOIN news_tickers USING(id) WHERE strict_eligible=1 AND published_date=?", (day["date"],))]
        day["strict_supplement_tickers"] = sorted(matches)
    gaps["dates_with_strict_supplement"] = sum(bool(x["strict_supplement_tickers"]) for x in gaps["days"])
    write_json(gap_path, gaps)
    db.close()
    record = json.loads((ROOT / "metadata/temporal_store_v1.json").read_text())
    record.update(publisher_metadata_added=total, updated_at_utc=now(), sha256=hashlib.sha256(database.read_bytes()).hexdigest())
    write_json(ROOT / "metadata/temporal_store_v1.json", record)
    print("발행사 확인 기사 추가", added, "누적", total)


if __name__ == "__main__":
    main()
