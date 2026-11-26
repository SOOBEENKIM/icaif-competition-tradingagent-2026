"""공개 RSS를 한 번 수집해 실제 수신 시각부터 사용 가능한 뉴스로 보관합니다."""
import argparse
import hashlib
import json
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime,timedelta,timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from public_data import ROOT,now,write_json
from temporal_data import canonical_url,company_matches,content_id,make_matcher,utc_time

SOURCES=[
    ("Apple 공식 발표","https://www.apple.com/newsroom/rss-feed.rss","AAPL"),
    ("NVIDIA 공식 발표","https://nvidianews.nvidia.com/releases.xml","NVDA"),
    ("BBC Business","https://feeds.bbci.co.uk/news/business/rss.xml",None),
]


def main(snapshot,start="2021-01-01",end=None):
    end=end or datetime.now(timezone.utc).date().isoformat()
    if start>end:
        raise ValueError("수집 시작일이 종료일보다 늦음")
    dest=ROOT/"data/raw/external/public_rss"/snapshot
    dest.mkdir(parents=True,exist_ok=True)
    status=ROOT/"metadata"/("public_rss_"+snapshot+".json")
    if status.exists():
        raise SystemExit("완료 수집은 새 snapshot으로 분리합니다.")
    session=requests.Session()
    session.headers["User-Agent"]="NewTradingAgent2026/1.0 (public research metadata)"
    matcher=make_matcher(json.loads((ROOT/"configs/news_company_aliases.json").read_text()))
    records,accepted=[],[]
    for name,url,issuer in SOURCES:
        parts=urlsplit(url)
        robot_url=parts.scheme+"://"+parts.netloc+"/robots.txt"
        receipt={"source":name,"url":url,"robots_url":robot_url}
        identity=content_id(url)
        try:
            robots=session.get(robot_url,timeout=20)
            (dest/(identity+".robots.txt")).write_bytes(robots.content)
            allowed=robots.status_code in (404,410)
            if robots.status_code==200:
                parser=RobotFileParser();parser.parse(robots.text.splitlines())
                allowed=parser.can_fetch("NewTradingAgent2026",url)
            receipt["robots_status"]=robots.status_code
            if not allowed:
                receipt["status"]="robots 또는 접근 상태에 따라 수집 제외"
                records.append(receipt)
                continue
            time.sleep(1)
            response=session.get(url,timeout=25)
            receipt["http_status"]=response.status_code
            response.raise_for_status()
            if len(response.content)>8_000_000:
                raise ValueError("응답 크기 상한")
            path=dest/(identity+".xml")
            path.write_bytes(response.content)
            captured=datetime.now(timezone.utc)
            receipt.update(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(response.content).hexdigest(),captured_at=captured.isoformat())
            root=ET.fromstring(response.content)
            items=root.findall(".//item") or root.findall("{http://www.w3.org/2005/Atom}entry")
            count=0
            for item in items:
                title=item.findtext("title") or item.findtext("{http://www.w3.org/2005/Atom}title")
                link=item.findtext("link")
                if not link:
                    node=item.find("{http://www.w3.org/2005/Atom}link")
                    link=node.attrib.get("href") if node is not None else None
                published=item.findtext("pubDate") or item.findtext("{http://www.w3.org/2005/Atom}published")
                if not title or not link or not published:
                    continue
                try:
                    pub=parsedate_to_datetime(published) if item.findtext("pubDate") else utc_time(published)
                    if pub.tzinfo is None:
                        continue
                    pub=pub.astimezone(timezone.utc)
                except (ValueError,TypeError):
                    continue
                if pub>captured or not start<=pub.date().isoformat()<=end:
                    continue
                tickers=company_matches(title,matcher)
                if issuer:
                    tickers.add(issuer)
                if not tickers:
                    continue
                # 현재 RSS를 과거에 수신한 것으로 취급하지 않습니다.
                available=max(captured,pub+timedelta(minutes=15))
                accepted.append({"source":"public_rss_observed","publisher":name,"url":canonical_url(link),"title":title,
                    "published_at":pub.isoformat(),"published_date":pub.date().isoformat(),"captured_at":captured.isoformat(),"available_at":available.isoformat(),
                    "tickers":sorted(tickers),"source_ref":str(path.relative_to(ROOT)),"evidence":"공개 RSS를 이 시각에 실제로 수신. 과거 라운드에 소급하지 않음. 기업 공식 발표와 제3자 보도를 구분."})
                count+=1
            receipt.update(status="수집 완료",items=len(items),matched_window_items=count)
        except Exception as error:
            receipt.update(status="수집 실패",error_type=type(error).__name__)
        records.append(receipt)
    output=ROOT/"data/processed/public_rss"/(snapshot+".jsonl")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in accepted))
    db_path=ROOT/"data/processed/competition_v1/temporal.sqlite"
    db=sqlite3.connect(db_path)
    added=0
    for row in accepted:
        identity=content_id(row["source"],row["url"],row["title"],row["captured_at"])
        pub,captured,available=[int(utc_time(row[k]).timestamp()) for k in ["published_at","captured_at","available_at"]]
        added+=db.execute("INSERT OR IGNORE INTO news VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",(identity,row["source"],row["url"],row["title"],None,pub,row["published_date"],captured,available,"초",1,row["evidence"],row["source_ref"])).rowcount
        for ticker in row["tickers"]:
            db.execute("INSERT OR IGNORE INTO news_tickers VALUES (?,?)",(identity,ticker))
    db.commit();db.close()
    report={"status":"일회 수집 완료","at_utc":now(),"target_start_date":start,"target_end_date":end,"historical_range_query_supported":False,"sources":records,"added":added,"latest_published_at":max((x["published_at"] for x in accepted),default=None),
        "use_scope":"실제 수신 이후 판단용. 2026년 9~10월 과거 뉴스 공백을 복원한 것으로 계산하지 않음",
        "license_scope":"공개 피드의 제목·발행 시각·링크만 연구용 보관. 원문 재배포 허가를 주장하지 않음",
        "full_universe_coverage":False,"automatic_refresh_enabled":False,"paid_api_used":False}
    write_json(status,report)
    record=json.loads((ROOT/"metadata/temporal_store_v1.json").read_text())
    record.update(public_rss_added=added,updated_at_utc=now(),sha256=hashlib.sha256(db_path.read_bytes()).hexdigest())
    write_json(ROOT/"metadata/temporal_store_v1.json",record)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",required=True)
    parser.add_argument("--start",default="2021-01-01")
    parser.add_argument("--end",default=None)
    args=parser.parse_args()
    main(args.snapshot,args.start,args.end)
