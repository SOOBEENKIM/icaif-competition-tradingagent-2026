"""30분봉을 대회 마감에 맞춰 정렬하고 입력과 미래 목표를 별도 저장합니다."""
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from public_data import ROOT,now,write_json
from competition_data import STORE,PRICE_DELAY_MINUTES,calendar_tables,connect_readonly,universe


def digest(path):
    value=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            value.update(block)
    return value.hexdigest()


def main():
    if (ROOT/"metadata/competition_inputs_v1.json").exists():
        raise SystemExit("완성된 전처리는 덮어쓰지 않습니다.")
    symbols=universe()
    snapshots=[f"{year}_30min_v1" for year in range(2021,2026)]+["20261012_30min"]
    sources,frames,quarantine=[],[],[]
    for snapshot in snapshots:
        record=json.loads((ROOT/f"metadata/twelvedata_collection_{snapshot}.json").read_text())
        if len(record["companies"])!=30 or record["status"]!="30종목 요청 완료":
            raise SystemExit("30종목 수집 완료 대기: "+snapshot)
        for company in record["companies"]:
            ticker=company["ticker"]
            path=ROOT/f"data/processed/twelvedata/{snapshot}/{ticker}.jsonl.gz"
            raw=ROOT/f"data/raw/external/twelvedata/{snapshot}/{ticker}.json"
            if digest(path)!=company["processed_sha256"] or digest(raw)!=company["raw_sha256"]:
                raise ValueError("가격 입력 해시 불일치: "+str(path))
            sources.append({"path":str(path.relative_to(ROOT)),"sha256":company["processed_sha256"],"raw_path":str(raw.relative_to(ROOT)),"raw_sha256":company["raw_sha256"]})
            with gzip.open(path,"rt") as stream:
                rows=[json.loads(line) for line in stream]
            f=pd.DataFrame(rows)
            f["bar_start"]=pd.to_datetime(f["timestamp_with_timezone"],utc=True)
            for col in ["open","high","low","close","volume"]:
                f[col]=pd.to_numeric(f[col],errors="raise")
            f["snapshot"]=snapshot
            frames.append(f[["ticker","bar_start","open","high","low","close","volume","snapshot","source_response_sha256"]])
            for item in json.loads(path.with_name(ticker+"_quarantine.json").read_text()):
                quarantine.append({"snapshot":snapshot,**item})
    bars=pd.concat(frames,ignore_index=True).sort_values(["bar_start","ticker"])
    if bars.duplicated(["ticker","bar_start"]).any():
        raise ValueError("서로 다른 연도 수집본의 가격 시각 중복")
    sessions,rounds=calendar_tables()
    bar_times=[]
    for session in sessions.itertuples():
        for start in pd.date_range(session.market_open,session.market_close-pd.Timedelta(minutes=30),freq="30min"):
            bar_times.append({"session":session.session,"bar_start":start,"bar_end":start+pd.Timedelta(minutes=30)})
    times=pd.DataFrame(bar_times)
    times["available_at"]=times.bar_end+pd.Timedelta(minutes=PRICE_DELAY_MINUTES)
    excluded=bars.loc[~bars.bar_start.isin(times.bar_start)].copy()
    bars=bars.loc[bars.bar_start.isin(times.bar_start)].merge(times,on="bar_start",validate="many_to_one")
    grid=times.merge(pd.DataFrame({"ticker":symbols}),how="cross").merge(bars.drop(columns=["session","bar_end","available_at"]),on=["ticker","bar_start"],how="left",validate="one_to_one")
    grid["price_missing"]=grid.close.isna()
    grid["price_basis"]="현재 제공자 스냅샷의 수정 기준; 당시 명목 주가로 미인증"
    # 과거 기업행동 경계를 표시하지만 주식 수를 임의로 곱하지 않습니다.
    events=[]
    for ticker in symbols:
        path=ROOT/f"data/raw/external/yahoo_corporate_actions/20261012/{ticker}.json"
        raw=json.loads(path.read_text())["chart"]["result"][0]
        if raw["meta"]["symbol"]!=ticker:
            raise ValueError("기업행동 종목 불일치")
        for kind,items in raw.get("events",{}).items():
            for item in items.values():
                timestamp=pd.Timestamp(item["date"],unit="s",tz="UTC")
                events.append({"ticker":ticker,"event_time":timestamp,"session":timestamp.tz_convert("America/New_York").strftime("%Y-%m-%d"),"provider_kind":kind,"details":json.dumps(item,ensure_ascii=False),"source_sha256":digest(path)})
    events=pd.DataFrame(events)
    corporate_days=set(zip(events.loc[events.provider_kind=="splits","ticker"],events.loc[events.provider_kind=="splits","session"]))
    grid["corporate_adjustment_day"]=[(t,d) in corporate_days for t,d in zip(grid.ticker,grid.session)]
    # 경계를 엄격하게 제외합니다. 10:00~10:30 봉은 10:25 판단에 들어갈 수 없습니다.
    expected=pd.merge_asof(rounds.sort_values("deadline"),times[["bar_start","available_at"]].sort_values("available_at").rename(columns={"bar_start":"expected_bar_start","available_at":"expected_available_at"}),left_on="deadline",right_on="expected_available_at",direction="backward",allow_exact_matches=False)
    features=[]
    db=connect_readonly()
    gap_dates={row["date"] for row in json.loads((ROOT/"metadata/news_gap_resolution_v1.json").read_text())["days"]}
    for ticker in symbols:
        sequence=grid.loc[grid.ticker==ticker].sort_values("bar_start").copy()
        for lag in (1,13,65):
            sequence[f"return_{lag}bars"]=sequence.close/sequence.close.shift(lag)-1
            valid=sequence.close.notna().rolling(lag+1,min_periods=lag+1).sum().eq(lag+1)
            sequence.loc[~valid,f"return_{lag}bars"]=np.nan
        sequence["intrabar_return"]=sequence.close/sequence.open-1
        sequence["intrabar_range"]=sequence.high/sequence.low-1
        usable=sequence.loc[~sequence.price_missing]
        cols=["bar_start","bar_end","available_at","return_1bars","return_13bars","return_65bars","intrabar_return","intrabar_range","snapshot","source_response_sha256"]
        f=pd.merge_asof(expected.sort_values("deadline"),usable[cols].sort_values("available_at"),left_on="deadline",right_on="available_at",direction="backward",allow_exact_matches=False)
        f["ticker"]=ticker
        f["price_missing"]=f.bar_start.isna()
        f["price_stale"]=f.bar_start.ne(f.expected_bar_start)|f.price_missing
        f["price_age_seconds"]=(f.deadline-f.bar_end).dt.total_seconds()
        cutoff=f.deadline.astype("int64").to_numpy()//10**9
        for mode in ("strict","lagged"):
            q="SELECT n.available_at FROM news n JOIN news_tickers t USING(id) WHERE t.ticker=?"
            if mode=="strict":
                q+=" AND strict_eligible=1"
            stamps=np.sort(np.array([x[0] for x in db.execute(q,(ticker,))],dtype=np.int64))
            f[f"news_{mode}_records_72h"]=np.searchsorted(stamps,cutoff,side="left")-np.searchsorted(stamps,cutoff-72*3600,side="left")
        f["news_missing"]=f.news_strict_records_72h.eq(0)
        f["news_collection_complete"]=False
        f["known_archive_gap_72h"]=[any((stamp-pd.Timedelta(days=k)).strftime("%Y-%m-%d") in gap_dates for k in range(4)) for stamp in f.deadline]
        stamps=np.sort(np.array([x[0] for x in db.execute("SELECT DISTINCT available_at FROM facts WHERE ticker=?",(ticker,))],dtype=np.int64))
        idx=np.searchsorted(stamps,cutoff,side="left")-1
        available=np.where(idx>=0,stamps[np.maximum(idx,0)],-1) if len(stamps) else np.full(len(idx),-1)
        f["financials_missing"]=available<0
        f["financials_latest_available_at"]=pd.to_datetime(np.where(available>=0,available,np.nan),unit="s",utc=True)
        features.append(f)
    db.close()
    features=pd.concat(features,ignore_index=True).sort_values(["deadline","ticker"])
    # 2026 별도 자료 경계를 넘는 목표를 만들지 않고 각 연도 마지막은 종가 평가로 종료합니다.
    targets=rounds.copy()
    targets["label_end"]=targets.execution_time.shift(-1)
    end_of_year=targets.session.str[:4].ne(targets.session.shift(-1).str[:4])
    targets.loc[end_of_year,"label_end"]=targets.loc[end_of_year,"close_time"]
    targets["label_end_kind"]=np.where(end_of_year,"연도 마지막 종가","다음 라운드 시가")
    targets=targets.merge(pd.DataFrame({"ticker":symbols}),how="cross")
    targets=targets.merge(bars[["ticker","bar_start","open"]].rename(columns={"bar_start":"execution_time","open":"execution_open"}),on=["ticker","execution_time"],how="left",validate="many_to_one")
    targets=targets.merge(bars[["ticker","bar_start","open"]].rename(columns={"bar_start":"label_end","open":"next_execution_open"}),on=["ticker","label_end"],how="left",validate="many_to_one")
    targets=targets.merge(bars[["ticker","bar_end","close"]].rename(columns={"bar_end":"label_end","close":"final_close"}),on=["ticker","label_end"],how="left",validate="many_to_one")
    targets["label_price"]=np.where(targets.label_end_kind.eq("연도 마지막 종가"),targets.final_close,targets.next_execution_open)
    targets["corporate_adjustment_crossed"]=False
    for event in events.loc[events.provider_kind=="splits"].itertuples():
        mask=targets.ticker.eq(event.ticker)&targets.execution_time.lt(event.event_time)&targets.label_end.ge(event.event_time)
        targets.loc[mask,"corporate_adjustment_crossed"]=True
    targets["target_valid"]=targets.execution_open.notna()&targets.label_price.notna()&~targets.corporate_adjustment_crossed
    targets["forward_return"]=targets.label_price/targets.execution_open-1
    targets.loc[~targets.target_valid,"forward_return"]=np.nan
    targets["label_available_at"]=targets.label_end+pd.Timedelta(minutes=PRICE_DELAY_MINUTES)
    # 원본 공식 스케줄과 공통 날짜의 네 시각을 대조합니다.
    schedule=json.loads((ROOT/"starter-kit/schedule.json").read_text())
    checked=0
    for official in schedule["rounds"]:
        matched=rounds.loc[rounds.session.eq(official["day"])&rounds.number.eq(official["number"])]
        if not len(matched):
            continue
        for name in ["opens_at","deadline","execution_time","close_time"]:
            if matched.iloc[0][name]!=pd.Timestamp(official[name]):
                raise ValueError("공식 스케줄 불일치: "+official["id"]+" "+name)
        checked+=1
    outputs={"sessions":sessions,"rounds":rounds,"bars_30min":grid,"round_features":features,"round_targets":targets,"corporate_actions":events,"off_session_bars":excluded}
    files={}
    for name,frame in outputs.items():
        path=STORE/(name+".parquet")
        frame.to_parquet(path,index=False)
        files[name]={"path":str(path.relative_to(ROOT)),"rows":len(frame),"sha256":digest(path)}
    missing=grid.loc[grid.price_missing].groupby([grid.session.str[:4],"ticker"]).size()
    report={"status":"전처리 생성 완료; 독립 검산 대기","created_at_utc":now(),"files":files,"inputs":sources,"official_schedule_rounds_checked":checked,
       "sessions":len(sessions),"rounds":len(rounds),"ticker_count":len(symbols),"price_missing_rows":int(grid.price_missing.sum()),"price_expected_rows":len(grid),"off_session_rows":len(excluded),"ohlc_quarantine_rows":len(quarantine),
       "feature_price_missing":int(features.price_missing.sum()),"feature_price_stale":int(features.price_stale.sum()),"strict_news_empty_feature_rows":int(features.news_missing.sum()),"target_invalid_rows":int((~targets.target_valid).sum()),
       "missing_by_year_ticker":[{"year":y,"ticker":t,"rows":int(n)} for (y,t),n in missing.items()],
       "price_delay_minutes":PRICE_DELAY_MINUTES,"price_delay_basis":"연구용 15분 지연 가정; 당시 실제 수신 시각의 증명 아님",
       "price_basis":"현재 제공자 스냅샷. 모델 수치 입력은 가격 비율; 절대 주가·주식 수는 당시 단위로 미인증. 기업행동 경계의 목표는 제외",
       "news_policy":"정밀 시각 근거 모드가 기본; 날짜 자료는 선택적 지연 모드. 기사 없음과 완전 수집을 구분",
       "historical_exposure":"2025년 이전 프로젝트 노출 유지. 2026년 분리는 새로운 미관측 최종 시험의 보장이 아님",
       "label_policy":"각 연도 마지막 거래일 종가로 자료 목표 종료. 실제 백테스트 구간의 마지막은 해당 구간 공식 종가로 다시 정의; 체결가는 외부 시가 대용",
       "training_status":"미실행","evaluation_status":"미실행","official_submission":"미실행"}
    write_json(STORE/"price_quarantine.json",quarantine)
    write_json(ROOT/"metadata/competition_inputs_v1.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ["files","inputs","missing_by_year_ticker"]},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
