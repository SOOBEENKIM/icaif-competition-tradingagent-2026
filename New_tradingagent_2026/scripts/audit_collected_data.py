"""수집 결과의 해시·공시 시점·종목별 연도 범위를 독립 검산합니다."""
import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, now, write_json


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def audit():
    errors = []
    hashes = []

    def check_hash(path, expected):
        actual = sha(path) if path.exists() else None
        hashes.append({"path": str(path.relative_to(ROOT)), "sha256": actual})
        if actual != expected:
            errors.append({"path": str(path.relative_to(ROOT)), "error": "해시 불일치 또는 누락"})

    universe = json.loads((ROOT / "starter-kit/universe.json").read_text())
    tickers = sorted(t for group in universe["sectors"].values() for t in group)
    official = json.loads((ROOT / "metadata/official_sources.json").read_text())
    for record in official["files"]:
        check_hash(ROOT / record["path"], record["sha256"])
    for manifest in (ROOT / "data/raw/external").rglob("download_manifest.json"):
        for record in json.loads(manifest.read_text()):
            if record["status"] == "완료":
                check_hash(manifest.parent / record["path"], record["sha256"])

    filings = {}
    sec_counts = {t: {"filings": Counter(), "facts": Counter(), "annual_quarterly_filings": Counter()} for t in tickers}
    sec_path = ROOT / "data/processed/sec"
    for path in sorted(sec_path.rglob("*_filings.jsonl.gz")):
        for row in rows(path):
            key = (row["cik"], row["accessionNumber"])
            if key in filings:
                errors.append({"error": "SEC 법인·공시 중복", "key": key})
            filings[key] = row
            year = row["filingDate"][:4]
            sec_counts[row["ticker"]]["filings"][year] += 1
            if row["form"] in ["10-K", "10-Q", "10-K/A", "10-Q/A"]:
                sec_counts[row["ticker"]]["annual_quarterly_filings"][year] += 1
            safe = row["asof_safe_at_utc"]
            accepted = row.get("acceptanceDateTime")
            if safe:
                accept_time = datetime.fromisoformat(accepted.replace("Z", "+00:00"))
                lower_bound = datetime.fromisoformat(row["filingDate"]) + timedelta(days=1)
                lower_bound = lower_bound.replace(tzinfo=ZoneInfo("America/New_York"))
                if datetime.fromisoformat(safe) < max(lower_bound, accept_time + timedelta(minutes=5)):
                    errors.append({"error": "공시 가용 시각이 보수적 경계보다 빠름", "key": key})

    checked_filings = set()
    for path in (ROOT / "data/raw/external/sec").rglob("submissions.json"):
        submission = json.loads(path.read_text())
        cik = int(submission["cik"])
        blocks = [submission["filings"]["recent"]]
        for historical in path.parent.glob("CIK*.json"):
            blocks.append(json.loads(historical.read_text()))
        for block in blocks:
            for i, accession in enumerate(block.get("accessionNumber", [])):
                filed = block["filingDate"][i]
                if not "2020-01-01" <= filed <= "2026-10-12":
                    continue
                key = (cik, accession)
                if key in checked_filings:
                    continue
                checked_filings.add(key)
                record = filings.get(key)
                fields = ["filingDate", "acceptanceDateTime", "reportDate", "form", "primaryDocument"]
                if record is None or any(record.get(field) != block[field][i] for field in fields if field in block):
                    errors.append({"error": "SEC 원자료의 공시 날짜·문서 연결 불일치", "key": key})
    if checked_filings != set(filings):
        errors.append({"error": "SEC 원자료와 정규화 공시 목록 불일치", "count": len(checked_filings.symmetric_difference(filings))})

    fact_count = 0
    missing_acceptance = 0
    fact_keys = Counter()
    actual_fact_by_entity = Counter()
    for path in sorted(sec_path.rglob("*_facts.jsonl.gz")):
        for row in rows(path):
            fact_count += 1
            actual_fact_by_entity[row["cik"]] += 1
            year = row["filed"][:4]
            sec_counts[row["ticker"]]["facts"][year] += 1
            filing = filings.get((row["cik"], row["accn"]))
            expected_safe = filing["asof_safe_at_utc"] if filing else None
            if row["asof_safe_at_utc"] != expected_safe or row["asof_eligible"] != (expected_safe is not None):
                errors.append({"error": "재무 사실의 공시 시점 연결 불일치", "path": str(path.relative_to(ROOT)), "accn": row["accn"]})
            if expected_safe is None:
                missing_acceptance += 1
            # 회사·항목·단위·기간·공시별 버전과 값이 원자료와 동일한지 대조합니다.
            key = (row["cik"], row["taxonomy"], row["concept"], row["unit"], row.get("start"), row.get("end"), row["accn"], row["filed"], str(row["val"]))
            fact_keys[key] += 1
    for path in (ROOT / "data/raw/external/sec").rglob("companyfacts.json"):
        source = json.loads(path.read_text())
        for taxonomy, concepts in source["facts"].items():
            for concept, definition in concepts.items():
                for unit, observations in definition["units"].items():
                    for obs in observations:
                        if "2020-01-01" <= obs.get("filed", "") <= "2026-10-12":
                            key = (int(source["cik"]), taxonomy, concept, unit, obs.get("start"), obs.get("end"), obs["accn"], obs["filed"], str(obs["val"]))
                            fact_keys[key] -= 1
    fact_mismatches = sum(abs(n) for n in fact_keys.values())
    if fact_mismatches:
        errors.append({"error": "SEC 원자료와 정규화 사실 불일치", "rows": fact_mismatches})
    sec = {"filing_metadata_rows": len(filings), "fact_observation_rows": fact_count, "legal_entities": len(actual_fact_by_entity), "facts_without_safe_availability": missing_acceptance, "source_normalized_fact_mismatches": fact_mismatches, "by_ticker_year": sec_counts, "missing_2021_2025_fact_coverage": [[t, str(y)] for t in tickers for y in range(2021, 2026) if not sec_counts[t]["facts"][str(y)]]}

    fin = json.loads((ROOT / "metadata/news_finmultitime_collection.json").read_text())
    fin_counts = {t: Counter() for t in tickers}
    fin_count = 0
    for record in fin["files"]:
        path = ROOT / record["path"]
        check_hash(path, record["sha256"])
        for row in rows(path):
            fin_count += 1
            for t in record["tickers_by_filename"]:
                fin_counts[t][str(row.get("Date", ""))[:4]] += 1
    fin_summary = {"files": len(fin["files"]), "candidate_fulltext_rows": fin_count, "by_ticker_year": fin_counts, "missing_2021_2025_coverage": [[t, str(y)] for t in tickers for y in range(2021, 2026) if not fin_counts[t][str(y)]], "training_eligible": False}
    normalization = json.loads((ROOT / "metadata/news_finmultitime_normalization.json").read_text())
    cached_source = None
    original_lines = []
    normalized_count = 0
    for record in normalization["files"]:
        output = ROOT / record["path"]
        check_hash(output, record["sha256"])
        count = 0
        for row in rows(output):
            if cached_source != row["source_file"]:
                cached_source = row["source_file"]
                original_lines = list(rows(ROOT / cached_source))
            original = original_lines[row["source_line_number"] - 1]
            fields = {"published_date": "Date", "title": "Article_title", "article": "Article", "url": "Url", "stock_symbol_from_source": "Stock_symbol"}
            if any(row[a] != original.get(b) for a, b in fields.items()) or row["training_eligible"] or row["asof_safe_at_utc"] is not None:
                errors.append({"error": "뉴스 본문의 원자료 연결 또는 입력 차단 오류", "path": record["path"]})
            count += 1
        normalized_count += count
        if count != record["rows"]:
            errors.append({"error": "뉴스 본문 정규화 행 수 오류", "path": record["path"]})
    if normalized_count != normalization["rows"]:
        errors.append({"error": "뉴스 본문 정규화 합계 오류"})
    fin_summary["normalized_2020_2026_rows"] = normalized_count
    fin_summary["normalized_files"] = len(normalization["files"])

    forecast_status = json.loads((ROOT / "metadata/news_forecast_collection.json").read_text())
    rev = forecast_status["revision"][:12]
    forecast_counts = {t: Counter() for t in tickers}
    partition_counts = Counter()
    unique = set()
    forecast_count = 0
    manifest_count = 0
    for path in sorted((ROOT / "data/processed/news_forecast" / rev).rglob("*.manifest.json")):
        manifest_count += 1
        record = json.loads(path.read_text())
        output = ROOT / record["output_path"]
        check_hash(output, record["output_sha256"])
        prefix = ROOT / "data/raw/external/forecast_news" / rev / "ranges" / record["source_path"][:10] / Path(record["source_path"]).stem
        for chunk in record["ranges"]:
            check_hash(prefix / ("%d-%d.bin" % (chunk["start"], chunk["end"])), chunk["sha256"])
        count = 0
        for row in rows(output):
            count += 1
            forecast_count += 1
            year = row["published_date"][:4]
            partition_counts[row["archive_partition_date"][:4]] += 1
            for t in row["tickers"]:
                forecast_counts[t][year] += 1
            identity = [row["url"], row["source_record_id"], row["title"], row["published_date"], row["modified_date"]]
            unique.add(hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).digest())
            boundary = max(row[x] for x in ["published_date", "modified_date", "archive_partition_date"] if row[x])
            expected = datetime.combine(date.fromisoformat(boundary) + timedelta(days=2), datetime.min.time(), timezone.utc)
            if row["training_eligible"] or row["point_in_time_verified"] or datetime.fromisoformat(row["asof_safe_at_utc"]) != expected:
                errors.append({"error": "뉴스 입력 차단 또는 날짜 경계 오류", "path": str(path.relative_to(ROOT))})
        if count != record["rows_selected"]:
            errors.append({"error": "뉴스 기록 행 수 불일치", "path": str(path.relative_to(ROOT))})
    inventory = json.loads((ROOT / "data/raw/external/forecast_news" / rev / "parquet-inventory.json").read_text())
    archive_dates = {r["path"][:10].replace("/", "-") for r in inventory}
    missing_dates = []
    day = date(2021, 1, 1)
    while day < date(2026, 1, 1):
        if day.isoformat() not in archive_dates:
            missing_dates.append(day.isoformat())
        day += timedelta(days=1)
    forecast = {"collection_status": forecast_status["status"], "planned_files": forecast_status["files_planned"], "verified_output_files": manifest_count, "selected_rows": forecast_count, "unique_article_versions": len(unique), "duplicate_version_rows": forecast_count - len(unique), "by_ticker_publication_year": forecast_counts, "by_partition_year": partition_counts, "missing_2021_2025_ticker_years": [[t, str(y)] for t in tickers for y in range(2021, 2026) if not forecast_counts[t][str(y)]], "missing_2021_2025_archive_dates": missing_dates, "training_eligible": False}
    if forecast_status["status"] == "수집 완료" and (manifest_count != forecast_status["files_planned"] or forecast_count != forecast_status["rows_selected"]):
        errors.append({"error": "뉴스 수집 완료 상태와 실제 파일·행 수 불일치"})

    price = json.loads((ROOT / "metadata/twelvedata_collection_20261012.json").read_text())
    for row in price["companies"]:
        ticker = row["ticker"]
        check_hash(ROOT / "data/raw/external/twelvedata/20261012" / (ticker + ".json"), row["raw_sha256"])
        check_hash(ROOT / "data/processed/twelvedata/20261012" / (ticker + ".jsonl.gz"), row["processed_sha256"])
    price_summary = {"status": price["status"], "companies": len(price["companies"]), "raw_rows": sum(x.get("raw_rows", x["rows"]) for x in price["companies"]), "accepted_rows": sum(x["rows"] for x in price["companies"]), "quarantined_rows": sum(x.get("quarantined_rows", 0) for x in price["companies"]), "by_ticker": price["companies"]}
    price30 = json.loads((ROOT / "metadata/twelvedata_collection_20261012_30min.json").read_text())
    for record in price30["companies"]:
        ticker = record["ticker"]
        check_hash(ROOT / "data/raw/external/twelvedata/20261012_30min" / (ticker + ".json"), record["raw_sha256"])
        output = ROOT / "data/processed/twelvedata/20261012_30min" / (ticker + ".jsonl.gz")
        check_hash(output, record["processed_sha256"])
    price_summary["30min"] = {"status": price30["status"], "companies": len(price30["companies"]), "raw_rows": sum(x["raw_rows"] for x in price30["companies"]), "accepted_rows": sum(x["rows"] for x in price30["companies"]), "quarantined_rows": sum(x["quarantined_rows"] for x in price30["companies"]), "by_ticker": price30["companies"]}
    for snapshot, state in [("20261012", price), ("20261012_30min", price30)]:
        for company in state["companies"]:
            t = company["ticker"]
            raw = json.loads((ROOT / "data/raw/external/twelvedata" / snapshot / (t + ".json")).read_text())
            expected = Counter(json.dumps(row, sort_keys=True) for row in raw["values"])
            output = ROOT / "data/processed/twelvedata" / snapshot / (t + ".jsonl.gz")
            seen = set()
            for row in rows(output):
                original = {k: row[k] for k in ["datetime", "open", "high", "low", "close", "volume"] if k in row}
                expected[json.dumps(original, sort_keys=True)] -= 1
                values = [Decimal(row[x]) for x in ["open", "high", "low", "close"]]
                valid = all(x.is_finite() and x > 0 for x in values)
                if not valid or values[1] != max(values) or values[2] != min(values) or row["datetime"] in seen:
                    errors.append({"error": "가공 가격 품질·중복 오류", "ticker": t, "snapshot": snapshot})
                seen.add(row["datetime"])
            quarantine = json.loads(output.with_name(t + "_quarantine.json").read_text())
            for row in quarantine:
                expected[json.dumps(row["row"], sort_keys=True)] -= 1
            if any(expected.values()) or len(seen) != company["rows"] or len(quarantine) != company["quarantined_rows"]:
                errors.append({"error": "원본·가공·격리 가격 대조 불일치", "ticker": t, "snapshot": snapshot})
    result = {"audited_at_utc": now(), "status": "통과" if not errors else "실패", "scope": "원자료 해시·정규화·날짜 경계·범위 검산; 대회 적격성과 성능 검증은 아님", "hashes_checked": len(hashes), "errors": errors, "sec": sec, "news_finmultitime": fin_summary, "news_forecast": forecast, "twelvedata": price_summary, "training_status": "미실행", "evaluation_status": "미실행"}
    write_json(ROOT / "metadata/collection_audit.json", result)
    write_json(ROOT / "metadata/collection_verified_hashes.json", hashes)
    print(json.dumps({"status": result["status"], "hashes_checked": len(hashes), "errors": errors[:10], "SEC_filings": len(filings), "SEC_facts": fact_count, "news_rows": forecast_count, "price_rows": price_summary["accepted_rows"]}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    audit()
