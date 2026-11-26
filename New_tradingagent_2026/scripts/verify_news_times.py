"""연도·종목·분기별 공개 기사 페이지의 발행·수정 시각을 실제 확인합니다."""
import concurrent.futures
import argparse
import gzip
import hashlib
import html
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import Counter
from datetime import timedelta
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, now, write_json
from temporal_data import company_matches, content_id, make_matcher, utc_time

RAW = ROOT / "data/raw/external/publisher_times/20261012"
AGENT = "NewTradingAgent2026/1.0"
ALLOWED = {"finance.yahoo.com", "www.cbsnews.com", "www.theverge.com", "www.engadget.com", "techcrunch.com", "www.nasdaq.com", "www.globenewswire.com", "www.prnewswire.com", "www.apple.com", "news.microsoft.com", "www.cnbc.com"}
LOCK = threading.Lock()
ROBOTS = {}
LAST = {}


def fetch(url):
    host = urllib.parse.urlsplit(url).netloc.lower()
    with LOCK:
        time.sleep(max(0, LAST.get(host, 0) + 1 - time.monotonic()))
        LAST[host] = time.monotonic()
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=20) as response:
        data = response.read(4_000_001)
        if len(data) > 4_000_000:
            raise ValueError("응답 크기 상한")
        return data, response.geturl()


def verify(row):
    identity = content_id(row["url"])
    receipt = RAW / (identity + ".json")
    if receipt.exists():
        return json.loads(receipt.read_text())
    result = {"id": identity, "url": row["url"], "source_candidate": row, "checked_at_utc": now(), "status": "미확인"}
    host = urllib.parse.urlsplit(row["url"]).netloc.lower()
    robot = ROBOTS[host]
    if robot is None or not robot.can_fetch(AGENT, row["url"]):
        result["status"] = "robots 정책 또는 확인 실패로 제외"
    else:
        try:
            body, final_url = fetch(row["url"])
            if urllib.parse.urlsplit(final_url).netloc.lower() not in ALLOWED:
                raise ValueError("확인 범위 밖 리디렉션")
            with gzip.open(RAW / (identity + ".html.gz"), "wb") as stream:
                stream.write(body)
            result["html_sha256"] = hashlib.sha256(body).hexdigest()
            result["final_url"] = final_url
            soup = BeautifulSoup(body, "html.parser")
            published, modified, titles = [], [], []
            for tag in soup.find_all("meta"):
                name = (tag.get("property") or tag.get("name") or tag.get("itemprop") or "").lower()
                value = tag.get("content")
                if value and name in {"article:published_time", "datepublished", "pubdate"}:
                    published.append(value)
                if value and name in {"article:modified_time", "datemodified"}:
                    modified.append(value)
                if value and name in {"og:title", "twitter:title"}:
                    titles.append(value)
            def walk(value):
                if isinstance(value, list):
                    for item in value: walk(item)
                if isinstance(value, dict):
                    if "datePublished" in value: published.append(value["datePublished"])
                    if "dateModified" in value: modified.append(value["dateModified"])
                    if "headline" in value: titles.append(value["headline"])
                    for item in value.values():
                        if isinstance(item, (dict, list)): walk(item)
            for tag in soup.find_all("script", type="application/ld+json"):
                try: walk(json.loads(tag.string or tag.get_text()))
                except (ValueError, TypeError): pass
            p = [utc_time(x) for x in published if isinstance(x, str)]
            m = [utc_time(x) for x in modified if isinstance(x, str)]
            if not p or len({x.timestamp() for x in p}) != 1:
                raise ValueError("발행 시각 누락 또는 원문 내 상충")
            original_words = set(re.findall(r"\w+", html.unescape(row["title"]).lower()))
            overlap = max((len(original_words & set(re.findall(r"\w+", html.unescape(t).lower()))) / max(1, len(original_words)) for t in titles if isinstance(t, str)), default=0)
            if overlap < 0.8:
                raise ValueError("원문과 보관 제목의 불일치")
            if abs((p[0].date() - utc_time(row["published_date"] + "T00:00:00+00:00").date()).days) > 1:
                raise ValueError("아카이브 발행일과 원문 시각 불일치")
            effective = max(p + m)
            if effective > utc_time(now()):
                raise ValueError("미래 공개·수정 시각")
            result.update(status="발행사 메타데이터 확인", published_at=p[0].isoformat(), modified_at=max(m).isoformat() if m else None, available_at=(effective + timedelta(minutes=15)).isoformat(), title_overlap=overlap, verification_scope="현재 공개 페이지의 발행·수정 시각과 보관 제목 대조; 과거 원문 무수정 이력의 인증은 아님")
        except Exception as error:
            result.update(status="검증 실패로 제외", error_type=type(error).__name__, reason=str(error) if isinstance(error, ValueError) else None, http_status=getattr(error, "code", None))
    write_json(receipt, result)
    return result


def main(gaps_only=False):
    RAW.mkdir(parents=True, exist_ok=True)
    matcher = make_matcher(json.loads((ROOT / "configs/news_company_aliases.json").read_text()))
    candidates, selected = {}, {}
    paths = [] if gaps_only else sorted((ROOT / "data/processed/news_forecast").rglob("*.jsonl.gz"))
    for path in paths:
        with gzip.open(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                year = int(row["published_date"][:4])
                if year < 2024 or urllib.parse.urlsplit(row["url"]).netloc.lower() not in ALLOWED:
                    continue
                quarter = (int(row["published_date"][5:7]) - 1) // 3
                for ticker in company_matches(row["title"], matcher):
                    key = (ticker, year, quarter)
                    if key not in selected:
                        selected[key] = row["url"]
                        candidates[row["url"]] = row
    if gaps_only:
        gaps = {x["date"] for x in json.loads((ROOT / "metadata/news_gap_resolution_v1.json").read_text())["days"] if not x["strict_supplement_tickers"]}
        for path in sorted((ROOT / "data/processed/news_finmultitime").rglob("*.jsonl.gz")):
            with gzip.open(path, "rt") as stream:
                for line in stream:
                    row = json.loads(line)
                    day = row["published_date"]
                    if day in gaps and day not in selected and urllib.parse.urlsplit(row["url"] or "").netloc.lower() in ALLOWED:
                        tickers = company_matches(row["title"], matcher)
                        if tickers:
                            row = {"title": row["title"], "url": row["url"], "published_date": day, "tickers": sorted(tickers)}
                            selected[day] = row["url"]
                            candidates[row["url"]] = row
    suffix = "_gaps" if gaps_only else ""
    write_json(RAW / ("candidate_selection" + suffix + ".json"), {"policy": "수익률과 무관한 종목·연도·분기 또는 미보완 날짜별 첫 공개 기사; 허용 도메인 및 robots 확인", "slots": len(selected), "urls": len(candidates)})
    for host in sorted({urllib.parse.urlsplit(u).netloc for u in candidates}):
        try:
            body, _ = fetch("https://" + host + "/robots.txt")
            (RAW / (host + ".robots.txt")).write_bytes(body)
            parser = urllib.robotparser.RobotFileParser()
            parser.parse(body.decode(errors="replace").splitlines())
            ROBOTS[host] = parser
        except Exception:
            ROBOTS[host] = None
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for result in pool.map(verify, candidates.values()):
            results.append(result)
            if len(results) % 25 == 0:
                print("발행사 시각 확인", len(results), "/", len(candidates), flush=True)
    write_json(ROOT / ("metadata/publisher_time_verification" + suffix + "_v1.json"), {"status": "완료", "completed_at_utc": now(), "counts": Counter(x["status"] for x in results), "results": results})
    print("발행사 시각 검증 완료", dict(Counter(x["status"] for x in results)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gaps-only", action="store_true")
    main(parser.parse_args().gaps_only)
