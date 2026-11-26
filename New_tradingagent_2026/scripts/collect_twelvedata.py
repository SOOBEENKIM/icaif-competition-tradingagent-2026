"""무료 time_series 범위에서 대회 종목의 지정 기간 가격을 수집합니다."""
import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, now, write_json


def validate_bar(row):
    prices = {field: Decimal(row[field]) for field in ["open", "high", "low", "close"]}
    if any(not value.is_finite() or value <= 0 for value in prices.values()):
        raise ValueError("유효하지 않은 가격")
    if prices["high"] < max(prices.values()) or prices["low"] > min(prices.values()):
        raise ValueError("OHLC 관계 오류")
    if "volume" in row:
        volume = Decimal(row["volume"])
        if not volume.is_finite() or volume < 0:
            raise ValueError("유효하지 않은 거래량")


def read_key():
    value = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    if not value:
        path = ROOT / ".env.local"
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip().startswith("TWELVEDATA_API_KEY="):
                    value = line.split("=", 1)[1].strip().strip("\"'")
    if not value or any(x in value for x in "\r\n "):
        return None
    return value


def main(args):
    key = read_key()
    if args.check_config:
        print("무료 API 키 설정됨" if key else "무료 API 키 입력 대기")
        return
    if not key:
        raise SystemExit(".env.local의 TWELVEDATA_API_KEY 입력 대기")
    universe = json.loads((ROOT / "starter-kit/universe.json").read_text())
    tickers = [x for group in universe["sectors"].values() for x in group]
    if getattr(args, "tickers", None):
        if not set(args.tickers) <= set(tickers):
            raise ValueError("대회 밖 종목 요청")
        tickers = args.tickers
    raw = ROOT / "data/raw/external/twelvedata" / args.snapshot
    out = ROOT / "data/processed/twelvedata" / args.snapshot
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    status = ROOT / "metadata" / ("twelvedata_collection_" + args.snapshot + ".json")
    summary = {"status": "수집 중", "started_at_utc": now(), "interval": args.interval, "start": args.start, "end": args.end, "request_interval_seconds": 8.5, "request_budget": 30, "companies": [], "paid_upgrade_performed": False, "limitations": ["무료 time_series 접근만 시도하며 유료 플랜·endpoint로 전환하지 않음", "봉 시각 의미·수정주가·주최 체결가와의 정합성 확인 전 원자료 단계", "현재 내려받은 과거 값이 당시 수신된 수정 전 버전임을 증명하지 않음"]}
    write_json(status, summary)
    previous_request = 0.0
    for ticker in tickers:
        params = {"symbol": ticker, "interval": args.interval, "start_date": args.start, "end_date": args.end, "timezone": "America/New_York", "prepost": "false", "outputsize": "5000", "order": "ASC", "format": "JSON"}
        if getattr(args, "adjust", None):
            params["adjust"] = args.adjust
        url = "https://api.twelvedata.com/time_series?" + urllib.parse.urlencode(params)
        path = raw / (ticker + ".json")
        receipt = raw / (ticker + ".manifest.json")
        if path.exists() and receipt.exists():
            metadata = json.loads(receipt.read_text())
            body = path.read_bytes()
            if metadata["url"] != url or metadata["sha256"] != hashlib.sha256(body).hexdigest():
                raise ValueError("기존 가격 파일의 출처 또는 해시 불일치")
        else:
            time.sleep(max(0, 8.5 - (time.monotonic() - previous_request)))
            previous_request = time.monotonic()
            request = urllib.request.Request(url, headers={"Authorization": "apikey " + key, "User-Agent": "NewTradingAgent2026/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    body = response.read(10_000_001)
                if len(body) > 10_000_000 or key.encode() in body:
                    raise ValueError("응답 크기 또는 비밀값 검사 실패")
                data = json.loads(body)
                if data.get("status") != "ok":
                    summary.update(status="제공자 제한으로 중지", stopped_ticker=ticker, error_code=data.get("code"))
                    write_json(status, summary)
                    print("제공자 오류로 중지", ticker, data.get("code"), flush=True)
                    return
                temporary = path.with_suffix(".part")
                temporary.write_bytes(body)
                os.replace(temporary, path)
                metadata = {"url": url, "params": params, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body), "collected_at_utc": now(), "auth_storage": "인증 헤더와 키는 저장하지 않음"}
                write_json(receipt, metadata)
            except Exception as error:
                summary.update(status="요청 실패로 중지", stopped_ticker=ticker, error_type=type(error).__name__, http_status=getattr(error, "code", None))
                write_json(status, summary)
                print("요청 실패", ticker, type(error).__name__, flush=True)
                return
        data = json.loads(body)
        if data.get("meta", {}).get("symbol") != ticker:
            raise ValueError("응답 종목 불일치")
        rows = data.get("values", [])
        if len(rows) >= 5000:
            raise ValueError("페이지 상한에 도달하여 전체 기간 수집 여부 확인 필요")
        seen = set()
        prepared = []
        rejected = []
        for row in rows:
            timestamp = row["datetime"]
            if timestamp in seen:
                raise ValueError("시간 중복")
            seen.add(timestamp)
            try:
                validate_bar(row)
            except (ValueError, ArithmeticError, KeyError) as error:
                rejected.append({"ticker": ticker, "row": row, "reason": str(error), "source_response_sha256": metadata["sha256"], "training_eligible": False})
                continue
            source_time = datetime.fromisoformat(timestamp).replace(tzinfo=ZoneInfo("America/New_York"))
            prepared.append({"ticker": ticker, **row, "timestamp_with_timezone": source_time.isoformat(), "source": "Twelve Data", "source_response_sha256": metadata["sha256"]})
        output = out / (ticker + ".jsonl.gz")
        with gzip.open(output, "wt", encoding="utf-8") as stream:
            for row in prepared:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(out / (ticker + "_quarantine.json"), rejected)
        summary["companies"].append({"ticker": ticker, "raw_rows": len(rows), "rows": len(prepared), "quarantined_rows": len(rejected), "first_timestamp": min(seen) if seen else None, "last_timestamp": max(seen) if seen else None, "raw_sha256": metadata["sha256"], "processed_sha256": hashlib.sha256(output.read_bytes()).hexdigest()})
        write_json(status, summary)
        print(ticker, args.interval, len(prepared), "가격 행", "격리", len(rejected), flush=True)
    summary.update(status=str(len(tickers)) + "종목 요청 완료", completed_at_utc=now(), training_status="미실행", evaluation_status="미실행")
    write_json(status, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default="20261012")
    parser.add_argument("--interval", choices=["1h", "30min"], default="1h")
    parser.add_argument("--start", default="2026-01-01 00:00:00")
    parser.add_argument("--end", default="2026-10-12 00:00:00")
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--tickers", nargs="+")
    parser.add_argument("--adjust", choices=["none", "splits", "dividends", "all"])
    main(parser.parse_args())
