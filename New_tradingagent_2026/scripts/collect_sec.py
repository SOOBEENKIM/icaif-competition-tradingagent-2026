"""SEC 공시 메타데이터와 XBRL 사실을 공시 버전별로 수집합니다."""
import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, PublicFetcher, now, write_json


def columnar_rows(data):
    count = len(data.get("accessionNumber", []))
    for index in range(count):
        yield {key: values[index] for key, values in data.items() if isinstance(values, list) and len(values) == count}


def conservative_available_at(filing):
    """접수 시각과 실제 전파 시각을 혼동하지 않도록 다음날부터 허용합니다."""
    accepted = filing.get("acceptanceDateTime")
    filed = filing.get("filingDate")
    if not accepted or not filed:
        return None
    accepted = datetime.fromisoformat(accepted.replace("Z", "+00:00"))
    if accepted.tzinfo is None:
        return None
    following_day = datetime.fromisoformat(filed) + timedelta(days=1)
    next_midnight_et = following_day.replace(tzinfo=ZoneInfo("America/New_York"))
    return max(next_midnight_et, accepted + timedelta(minutes=5)).astimezone(timezone.utc).isoformat()


def collect(args):
    contact = os.environ.get("SEC_CONTACT_EMAIL", "")
    if "@" not in contact or any(x in contact for x in "\r\n"):
        raise SystemExit("SEC_CONTACT_EMAIL 환경변수에 사용자가 제공한 연락용 이메일을 설정해야 합니다.")
    snapshot = ROOT / "data/raw/external/sec" / args.snapshot
    processed = ROOT / "data/processed/sec" / args.snapshot
    processed.mkdir(parents=True, exist_ok=True)
    fetcher = PublicFetcher(snapshot, "NewTradingAgent2026 research " + contact)
    universe = json.loads((ROOT / "starter-kit/universe.json").read_text())
    tickers = [x for group in universe["sectors"].values() for x in group]
    if args.ticker:
        if args.ticker not in tickers:
            raise ValueError("대회 종목이 아닙니다.")
        tickers = [args.ticker]
    if args.cik and (not args.ticker or not args.entity_evidence_url.startswith("https://www.sec.gov/Archives/")):
        raise ValueError("과거 CIK 지정에는 단일 종목과 SEC 원문 근거가 필요합니다.")
    if args.cik:
        fetcher.fetch(args.entity_evidence_url, "entity_history_evidence.html", 10_000_000)
    mapping = fetcher.json("https://www.sec.gov/files/company_tickers.json", "company_tickers.json")
    index = {x["ticker"]: x for x in mapping.values()}
    summary = {"started_at_utc": now(), "status": "수집 중", "requested_filing_start": args.start, "requested_filing_end": args.end, "warmup_purpose": "2021년 초 입력과 전년 대비 계산을 위한 2020년 공시 포함", "availability_policy": "filingDate 다음날 ET 자정과 acceptanceDateTime + 5분 중 늦은 시각; 실제 과거 배포 시각 인증은 아님", "limitations": ["현재 SEC Company Facts는 표준 taxonomy의 회사 전체 사실만 제공하며 전체 공시 본문을 대체하지 않음", "공시 접수·공시일과 자료 수집일을 별도로 보존", "수정 공시와 비교 연도 값은 accession별로 보존; 최신 수정값으로 과거를 덮어쓰지 않음", "SEC의 사후 정정·삭제에 따른 원자료 수정 버전 전체 복원은 보장하지 않음"], "companies": []}
    status_path = ROOT / "metadata" / ("sec_collection_" + args.snapshot + ".json")
    write_json(status_path, summary)
    for ticker in tickers:
        entry = index[ticker]
        cik = args.cik or int(entry["cik_str"])
        prefix = "CIK%010d" % cik
        submissions = fetcher.json("https://data.sec.gov/submissions/" + prefix + ".json", ticker + "/submissions.json")
        if not args.cik and ticker not in submissions.get("tickers", []):
            raise ValueError("SEC CIK와 종목 연결 불일치: " + ticker)
        filings = list(columnar_rows(submissions["filings"]["recent"]))
        for older in submissions["filings"].get("files", []):
            if older["filingTo"] < args.start or older["filingFrom"] > args.end:
                continue
            history = fetcher.json("https://data.sec.gov/submissions/" + older["name"], ticker + "/" + older["name"])
            filings.extend(columnar_rows(history))
        filings = {x["accessionNumber"]: x for x in filings if args.start <= x.get("filingDate", "") <= args.end}
        facts = fetcher.json("https://data.sec.gov/api/xbrl/companyfacts/" + prefix + ".json", ticker + "/companyfacts.json")
        if int(facts["cik"]) != cik:
            raise ValueError("Company Facts CIK 불일치")
        counters = {"ticker": ticker, "cik": cik, "company_name": submissions["name"], "entity_history_evidence_url": args.entity_evidence_url or None, "filings": len(filings), "filings_by_year": {}, "facts_by_filing_year": {}, "facts_without_acceptance_timestamp": 0}
        handles = {}
        try:
            def output(kind, year, row):
                key = (kind, year)
                if key not in handles:
                    path = processed / ("year=" + year) / (ticker + "_" + kind + ".jsonl.gz")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handles[key] = gzip.open(path.with_suffix(path.suffix + ".part"), "wt", encoding="utf-8")
                handles[key].write(json.dumps(row, ensure_ascii=False) + "\n")
            for accession, filing in sorted(filings.items()):
                year = filing["filingDate"][:4]
                counters["filings_by_year"][year] = counters["filings_by_year"].get(year, 0) + 1
                output("filings", year, {"ticker": ticker, "cik": cik, **filing, "asof_safe_at_utc": conservative_available_at(filing), "source_url": "https://www.sec.gov/Archives/edgar/data/%d/%s/%s" % (cik, accession.replace("-", ""), filing.get("primaryDocument", ""))})
            for taxonomy, concepts in facts.get("facts", {}).items():
                for concept, definition in concepts.items():
                    for unit, observations in definition.get("units", {}).items():
                        for observation in observations:
                            filed = observation.get("filed", "")
                            if not args.start <= filed <= args.end:
                                continue
                            filing = filings.get(observation.get("accn"), {})
                            safe_at = conservative_available_at(filing)
                            counters["facts_without_acceptance_timestamp"] += safe_at is None
                            year = filed[:4]
                            counters["facts_by_filing_year"][year] = counters["facts_by_filing_year"].get(year, 0) + 1
                            output("facts", year, {"ticker": ticker, "cik": cik, "taxonomy": taxonomy, "concept": concept, "unit": unit, **observation, "acceptance_at_source": filing.get("acceptanceDateTime"), "asof_safe_at_utc": safe_at, "asof_eligible": safe_at is not None})
        finally:
            for handle in handles.values():
                handle.close()
        for kind, year in handles:
            path = processed / ("year=" + year) / (ticker + "_" + kind + ".jsonl.gz")
            os.replace(path.with_suffix(path.suffix + ".part"), path)
        summary["companies"].append(counters)
        write_json(status_path, summary)
        print(ticker, "공시", len(filings), "재무 사실", sum(counters["facts_by_filing_year"].values()), flush=True)
    summary.update(status=str(len(tickers)) + "종목 수집 완료", completed_at_utc=now(), training_status="미실행", evaluation_status="미실행", paid_api_calls=0)
    write_json(status_path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default="20261012")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-10-12")
    parser.add_argument("--ticker")
    parser.add_argument("--cik", type=int)
    parser.add_argument("--entity-evidence-url", default="")
    collect(parser.parse_args())
