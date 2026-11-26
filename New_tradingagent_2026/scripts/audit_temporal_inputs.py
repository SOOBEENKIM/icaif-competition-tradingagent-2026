"""전처리 산출물을 다시 읽어 시각·결측·원본 보존을 검산합니다. 학습 미실행."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from public_data import ROOT,now,write_json
from competition_data import STORE,RoundData,universe


def sha(path):
    value=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1048576),b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    metadata=json.loads((ROOT/"metadata/competition_inputs_v1.json").read_text())
    checks={}
    def check(name,condition):
        checks[name]=bool(condition)
        if not condition:
            raise AssertionError(name)
    for name,item in metadata["files"].items():
        check("산출물 해시:"+name,sha(ROOT/item["path"])==item["sha256"])
    temporal=json.loads((ROOT/"metadata/temporal_store_v1.json").read_text())
    check("시점 조회 저장소 해시",sha(STORE/"temporal.sqlite")==temporal["sha256"])
    for item in metadata["inputs"]:
        check("가공 가격 해시:"+item["path"],sha(ROOT/item["path"])==item["sha256"])
        check("원본 가격 해시:"+item["raw_path"],sha(ROOT/item["raw_path"])==item["raw_sha256"])
    check("공식 원본 ZIP 보존",sha(ROOT/"data/raw/official/hourly_data_2021_2026.zip")=="396a36e86d5db7447a645276a299177413a86157ddf38e9c2b71134788051652")
    check("공식 원본 가격 보존",sha(ROOT/"data/raw/official/hourly_market_data_2021_2026.parquet")=="d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a")
    f=pd.read_parquet(STORE/"round_features.parquet")
    b=pd.read_parquet(STORE/"bars_30min.parquet")
    t=pd.read_parquet(STORE/"round_targets.parquet")
    r=pd.read_parquet(STORE/"rounds.parquet")
    check("모든 라운드 30종목",f.groupby("round_id").ticker.nunique().eq(30).all())
    check("종목 집합",set(f.ticker)==set(universe()))
    check("라운드 종목 중복 없음",not f.duplicated(["round_id","ticker"]).any())
    check("입력 가격은 마감 이전",(f.available_at.isna()|(f.available_at<f.deadline)).all())
    check("완료 봉만 사용",(f.bar_end.isna()|(f.bar_end<f.deadline)).all())
    check("15분 수신 지연 가정",(f.available_at-f.bar_end).dropna().eq(pd.Timedelta(minutes=15)).all())
    check("공시 입력은 마감 이전",(f.financials_latest_available_at.isna()|(f.financials_latest_available_at<f.deadline)).all())
    check("미래 목표 입력 격리",not {"forward_return","execution_open","label_price","next_execution_open","final_close","label_end"}&set(f.columns))
    check("뉴스 완전성 과장 없음",not f.news_collection_complete.any())
    check("가격 결측 보존",b.loc[b.price_missing,["open","high","low","close","volume"]].isna().all().all())
    valid=b.loc[~b.price_missing]
    check("OHLC 검산",((valid.high>=valid[["open","close","low"]].max(axis=1))&(valid.low<=valid[["open","close","high"]].min(axis=1))&(valid.low>0)).all())
    check("모든 봉 30분",(b.bar_end-b.bar_start).eq(pd.Timedelta(minutes=30)).all())
    check("체결 이전 마감",(r.deadline<r.execution_time).all())
    check("폐장 후 라운드 없음",(r.execution_time<r.close_time).all())
    check("목표 시간 순서",(t.execution_time<t.label_end).all())
    check("기업행동 경계 미검증 목표 제외",t.loc[t.corporate_adjustment_crossed,"forward_return"].isna().all())
    check("결측 목표 보간 없음",t.loc[~t.target_valid,"forward_return"].isna().all())
    # 전처리 코드의 asof 결과를 원래 봉 표에서 독립적으로 다시 찾습니다.
    sample=f.iloc[::997]
    for row in sample.itertuples():
        eligible=b.loc[(b.ticker==row.ticker)&~b.price_missing&(b.available_at<row.deadline)]
        if len(eligible):
            check("가격 과거 조회:"+row.round_id+row.ticker,eligible.bar_start.max()==row.bar_start)
        else:
            check("초기 가격 공백:"+row.round_id+row.ticker,pd.isna(row.bar_start))
    with sqlite3.connect((STORE/"temporal.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        check("뉴스 발행 이후 가용",db.execute("SELECT count(*) FROM news WHERE published_at IS NOT NULL AND published_at>available_at").fetchone()[0]==0)
        check("뉴스 수집 이후 가용",db.execute("SELECT count(*) FROM news WHERE captured_at IS NOT NULL AND captured_at>available_at").fetchone()[0]==0)
        check("날짜 뉴스 기본 모드 제외",db.execute("SELECT count(*) FROM news WHERE precision='일' AND strict_eligible=1").fetchone()[0]==0)
        check("재무 공개 시각 보존",db.execute("SELECT count(*) FROM facts WHERE available_at IS NULL").fetchone()[0]==0)
        rss=db.execute("SELECT min(available_at) FROM news WHERE source='public_rss_observed'").fetchone()[0]
        check("최신 RSS를 과거 입력에 소급하지 않음",rss is None or rss>int(f.deadline.max().timestamp()))
    observed=[]
    for round_id,ticker in [("historical-2021-01-04-r1","AAPL"),("historical-2024-11-29-r4","NVDA"),("historical-2026-10-09-r7","MSFT")]:
        result=RoundData(round_id).snapshot(ticker)
        cutoff=pd.Timestamp(result["cutoff_exclusive"])
        for field in ["price_history","news","financial_facts","filing_events"]:
            check("도구 시각:"+round_id+field,all(pd.Timestamp(x["available_at"])<cutoff for x in result[field]))
        observed.append({"round_id":round_id,"ticker":ticker,"price_bars":len(result["price_history"]),"news":len(result["news"]),"facts":len(result["financial_facts"]),"status":"조회와 시각 검사 통과"})
    annual=[]
    for year,group in f.groupby(f.session.str[:4]):
        annual.append({"year":year,"rows":len(group),"rounds":group.round_id.nunique(),"price_missing":int(group.price_missing.sum()),"price_stale":int(group.price_stale.sum()),"strict_news_observed":int((~group.news_missing).sum()),"strict_news_observed_fraction":float((~group.news_missing).mean()),"lagged_news_observed":int(group.news_lagged_records_72h.gt(0).sum()),"financials_missing":int(group.financials_missing.sum())})
    report={"status":"통과","checked_at_utc":now(),"checks":checks,"check_count":len(checks),"sample_queries":observed,"annual_input_coverage":annual,
       "timestamp_scope":"기록된 시각과 데이터 경계의 검산. 원천 발행 시각 자체의 절대적 진실성·과거 원문 불변성까지 인증하지 않음",
       "training_status":"미실행","performance_evaluation":"미실행"}
    write_json(ROOT/"metadata/temporal_inputs_audit_v1.json",report)
    metadata["status"]="전처리와 시각·원본 보존 검산 완료"
    metadata["audit"]=str((ROOT/"metadata/temporal_inputs_audit_v1.json").relative_to(ROOT))
    write_json(ROOT/"metadata/competition_inputs_v1.json",metadata)
    print(json.dumps({k:v for k,v in report.items() if k!="checks"},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
