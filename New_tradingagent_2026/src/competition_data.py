"""대회 라운드 생성과 과거 시점의 읽기 전용 뉴스·공시 조회."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import exchange_calendars as xcals
import pandas as pd

from public_data import ROOT
from temporal_data import utc_time

STORE = ROOT / "data/processed/competition_v1"
PRICE_DELAY_MINUTES = 15


def universe():
    value = json.loads((ROOT / "starter-kit/universe.json").read_text())
    return [ticker for group in value["sectors"].values() for ticker in group]


def calendar_tables(start="2021-01-01", end="2026-10-09"):
    cal = xcals.get_calendar("XNYS", start="2020-01-01", end="2026-12-31")
    full = cal.schedule
    sessions, rounds = [], []
    for label, row in full.loc[start:end].iterrows():
        day = label.strftime("%Y-%m-%d")
        op, cl = row["open"], row["close"]
        previous = full.loc[full.index < label].iloc[-1]
        previous_exec = previous["open"] + pd.Timedelta(hours=int((previous["close"]-previous["open"]).total_seconds()//3600))
        if previous_exec >= previous["close"]:
            previous_exec -= pd.Timedelta(hours=1)
        sessions.append({"session":day,"market_open":op,"market_close":cl,
                         "early_close":(cl-op)<pd.Timedelta(hours=6.5)})
        for index in range(7):
            execution = op + pd.Timedelta(hours=index)
            if execution >= cl:
                continue
            rounds.append({"round_id":f"historical-{day}-r{index+1}","session":day,"number":index+1,
                "opens_at":previous_exec+pd.Timedelta(minutes=10) if index==0 else execution-pd.Timedelta(minutes=50),
                "deadline":execution-pd.Timedelta(minutes=20 if index==0 else 5),
                "execution_time":execution,"close_time":cl,
                "data_partition":"historical_2021_2025" if day[:4]<"2026" else "separate_2026"})
    return pd.DataFrame(sessions),pd.DataFrame(rounds)


def connect_readonly(path=None):
    db = sqlite3.connect((path or STORE/"temporal.sqlite").resolve().as_uri()+"?mode=ro",uri=True)
    db.row_factory = sqlite3.Row
    return db


def news_asof(db, ticker, cutoff, mode="strict", hours=72, limit=20):
    if mode not in {"strict","lagged"}:
        raise ValueError("뉴스 조회 모드는 strict 또는 lagged")
    boundary = int(utc_time(cutoff).timestamp())
    rows = db.execute('''SELECT n.* FROM news n JOIN news_tickers t USING(id)
       WHERE t.ticker=? AND n.available_at < ? AND n.available_at >= ?
       AND (?='lagged' OR n.strict_eligible=1)
       ORDER BY n.available_at DESC,n.id''',(ticker,boundary,boundary-hours*3600,mode))
    selected,seen = [],set()
    for row in rows:
        item = dict(row)
        # 미래 버전의 제목·본문을 과거 버전에 합치지 않습니다.
        key = (item["url"] or item["title"],item["title"].casefold())
        if key in seen:
            continue
        seen.add(key)
        for name in ("published_at","captured_at","available_at"):
            if item[name] is not None:
                item[name] = datetime.fromtimestamp(item[name],timezone.utc).isoformat()
        selected.append(item)
        if len(selected)>=limit:
            break
    return selected


def facts_asof(db,ticker,cutoff,limit=200):
    boundary = int(utc_time(cutoff).timestamp())
    # 기간·단위별로 그때까지 공개된 최신 버전만 선택합니다. 미래 정정 공시 제외.
    rows = db.execute('''SELECT ticker,taxonomy,concept,unit,period_start,period_end,
       accession,filed,available_at,value FROM (
       SELECT *,ROW_NUMBER() OVER(PARTITION BY taxonomy,concept,unit,period_start,period_end
           ORDER BY available_at DESC,accession DESC,id DESC) AS rn
       FROM facts WHERE ticker=? AND available_at < ?)
       WHERE rn=1 ORDER BY period_end DESC,available_at DESC,concept,unit LIMIT ?''',
       (ticker,boundary,limit))
    result=[]
    for row in rows:
        item=dict(row)
        item["available_at"]=datetime.fromtimestamp(item["available_at"],timezone.utc).isoformat()
        result.append(item)
    return result


def filings_asof(db,ticker,cutoff,limit=20):
    boundary=int(utc_time(cutoff).timestamp())
    rows=db.execute("SELECT * FROM filings WHERE ticker=? AND available_at < ? ORDER BY available_at DESC,id LIMIT ?",(ticker,boundary,limit))
    result=[]
    for row in rows:
        item=dict(row)
        item["available_at"]=datetime.fromtimestamp(item["available_at"],timezone.utc).isoformat()
        result.append(item)
    return result


class RoundData:
    """도구 호출자가 미래 시각을 지정하지 못하도록 라운드 마감에 고정합니다."""
    def __init__(self,round_id,mode="strict"):
        if mode not in {"strict","lagged"}:
            raise ValueError("뉴스 조회 모드는 strict 또는 lagged")
        rounds=pd.read_parquet(STORE/"rounds.parquet")
        row=rounds.loc[rounds.round_id.eq(round_id)]
        if len(row)!=1:
            raise ValueError("알 수 없는 라운드")
        self.round_id=round_id
        self.cutoff=row.iloc[0].deadline.isoformat()
        self.mode=mode

    def snapshot(self,ticker):
        if ticker not in universe():
            raise ValueError("대회 밖 종목")
        frame=pd.read_parquet(STORE/"round_features.parquet",filters=[("round_id","=",self.round_id),("ticker","=",ticker)])
        row=frame.iloc[0].to_dict()
        # 미래의 거래 시각·평가 종가를 가격 관측으로 전달하지 않습니다.
        for key in ["execution_time","close_time","opens_at"]:
            row.pop(key,None)
        if self.mode=="strict":
            row.pop("news_lagged_records_72h",None)
        bars=pd.read_parquet(STORE/"bars_30min.parquet",filters=[("ticker","=",ticker)])
        bars=bars.loc[(bars.available_at<pd.Timestamp(self.cutoff))&~bars.price_missing].sort_values("bar_start").tail(65)
        prices=[]
        if len(bars):
            base=float(bars.iloc[0].close)
            for bar in bars.itertuples():
                prices.append({"bar_start":bar.bar_start.isoformat(),"bar_end":bar.bar_end.isoformat(),"available_at":bar.available_at.isoformat(),
                    **{name+"_normalized":float(getattr(bar,name))/base*100 for name in ["open","high","low","close"]},
                    "source_response_sha256":bar.source_response_sha256})
        with connect_readonly() as db:
            news=news_asof(db,ticker,self.cutoff,mode=self.mode)
            facts=facts_asof(db,ticker,self.cutoff)
            filings=filings_asof(db,ticker,self.cutoff)
        return {"round_id":self.round_id,"ticker":ticker,"cutoff_exclusive":self.cutoff,"news_mode":self.mode,
            "features":row,"price_history":prices,"news":news,"financial_facts":facts,"filing_events":filings,
            "status":{"news_observed":bool(news),"news_collection_complete":False,"financials_observed":bool(facts),
            "empty_news_policy":"관측 기사 없음. 중립 감성이나 모든 뉴스 부재로 해석하지 않고 다른 입력으로 판단 가능",
            "price_units":"조회창 첫 종가=100인 상대 가격. 현재 스냅샷 가격의 비율이며 당시 명목 주가 미인증",
            "timestamp_evidence":"출처 시각과 경계 검사. 모든 원문의 과거 불변성 또는 당시 실제 수신 시각 인증은 아님"}}
