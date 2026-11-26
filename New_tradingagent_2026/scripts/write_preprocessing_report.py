"""공통 수집 기간과 실제 확보 범위, 전처리 사용법을 기록합니다."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from public_data import ROOT,now,write_json


def main():
    metadata=ROOT/"metadata"
    price=json.loads((metadata/"competition_inputs_v1.json").read_text())
    audit=json.loads((metadata/"temporal_inputs_audit_v1.json").read_text())
    gaps=json.loads((metadata/"news_gap_resolution_v1.json").read_text())
    rss=json.loads((metadata/"public_rss_20261012_v1.json").read_text())
    dest=ROOT/"data/processed/competition_v1"
    with sqlite3.connect((dest/"temporal.sqlite").resolve().as_uri()+"?mode=ro",uri=True) as db:
        sources=pd.read_sql_query("SELECT source,min(published_date) AS first_date,max(published_date) AS last_date,count(*) AS records FROM news GROUP BY source",db).to_dict("records")
        # 본문은 원본과 SQLite에 보존합니다. 공개 시각·제목·출처 목록만 별도로 내보냅니다.
        catalog=pd.read_sql_query("""SELECT n.id,n.source,n.title,n.url,n.published_date,n.published_at,n.captured_at,n.available_at,
          n.precision,n.strict_eligible,n.evidence,n.source_ref,GROUP_CONCAT(t.ticker) AS tickers
          FROM news n JOIN news_tickers t USING(id)
          WHERE n.published_date BETWEEN '2021-01-01' AND '2026-10-12'
          GROUP BY n.id""",db)
        latest_filing=db.execute("SELECT max(filed) FROM filings").fetchone()[0]
        fact_count=db.execute("SELECT count(*) FROM facts").fetchone()[0]
    catalog.to_parquet(dest/"news_catalog_2021_2026.parquet",index=False)
    report={"status":"공통 기간 정리 완료; 출처별 공백은 결측 유지","snapshot_at_utc":now(),
      "target_start_date":"2021-01-01","target_end_date":"2026-10-12","end_policy":"수집 시점까지 실제 공개·수신된 자료만 포함. 향후 시각으로 채우지 않음",
      "price_actual_start":"2021-01-04","price_actual_end":"2026-10-09","price_end_reason":"현재 미국 10월 12일 개장 전이므로 최근 완료 거래일은 10월 9일",
      "news_sources":sources,"news_in_target_window":len(catalog),"latest_filing_date":latest_filing,"financial_fact_versions":fact_count,
      "warmup_policy":"2020년 뉴스·공시는 초기 2021년 판단에 당시 이미 알려진 상태를 제공하기 위한 보조 보관. 공통 기간 뉴스 목록은 2021년 이후만 포함",
      "missing_policy":"기사·종목·날짜 공백 허용. 빈 뉴스와 수집 완전성은 별개. 미래 기사·중립 감성·가상 기사로 채우지 않음",
      "recent_news_limit":"기존 날짜 뉴스 아카이브는 2026-08-31까지. 9~10월 과거 뉴스의 전 기간 복원은 미완료이며 결측으로 유지. 현재 RSS는 실제 수신 이후 조회용",
      "start_end_meaning":"출처마다 요청 가능한 기간·실제 자료가 다름. 공통 목표 범위를 적용한 것이며 각 출처의 첫날·마지막날 기사 존재를 보장하지 않음",
      "model_training":"미실행","performance_evaluation":"미실행","automatic_refresh":"미설정"}
    write_json(metadata/"collection_window_v1.json",report)
    lines=["데이터 전처리 결과 — 2026-10-12", "", "1. 완료 범위",
      "사용자 요청에 따라 공통 목표 기간을 2021-01-01~2026-10-12 현재 수집 시점으로 정리했다.",
      "가격·뉴스·공시는 학습뿐 아니라 2026년 평가와 추론에도 필요한 입력이다. 공개되지 않은 미래 자료를 채우지 않는다.",
      "출처가 제공하지 않는 뉴스 공백은 허용하고 표시한다. 모든 뉴스를 수집해야 실험할 수 있다는 조건은 두지 않는다.",
      "이번 완료는 수집된 자료를 명시한 시각 가정 아래 연구 입력으로 조회할 수 있게 정리한 범위다.",
      "모델 학습, 성능 백테스트, 공식 체결 재현, 제출, 주문, 자동 수집 서비스는 실행하지 않았다.","",
      "2. 가격과 라운드",
      f"30종목, {price['sessions']:,}거래일, {price['rounds']:,}라운드, {price['rounds']*30:,}개 종목-라운드 입력.",
      "Twelve Data 30분봉: 2021-01-04~2026-10-09. 현재 미국 10월 12일 개장 전이므로 마지막 완료 거래일은 10월 9일이다.",
      "공식 과거 1시간봉은 원본으로 별도 보존했다. 공식 자료와 외부 30분봉의 봉 시작 위치 차이를 감추어 이어 붙이지 않았다.",
      "ET 09:30~15:30 1시간 간격 7라운드, 마감 09:10 및 이후 매시 25분. 저장은 UTC, 달력은 America/New_York/XNYS.",
      "DST·휴일·조기폐장을 반영했다. 공식 schedule.json의 공통 날짜 14라운드에서 개시·마감·체결·폐장 시각이 일치했다.",
      "가격 봉의 시각은 시작 시각이다. 종가·고가·저가 등은 봉 종료+15분 이후부터 사용한다. 15분은 연구용 보수적 지연 가정이다.",
      f"기대 30분봉 {price['price_expected_rows']:,}행 중 {price['price_missing_rows']:,}행은 결측이다. 장외·폐장 후 {price['off_session_rows']:,}행을 정규장 입력에서 제외하고 OHLC 이상 {price['ohlc_quarantine_rows']:,}행을 원본과 함께 격리했다.",
      f"라운드 입력의 가격 완전 공백 {price['feature_price_missing']}행, 최신 기대 봉보다 오래된 관측 {price['feature_price_stale']}행을 표시했다. 가격을 보간하지 않았다.",
      "미래 수익 목표는 round_targets.parquet로 격리했다. 그 파일은 agent 조회 도구에서 열지 않는다.",
      f"체결 대용 가격 결측 또는 기업행동 경계로 {price['target_invalid_rows']}개 목표를 제외했다.",
      "연도 마지막 목표는 종가로 종료한다. 추후 백테스트의 실제 종료일이 다르면 해당 구간 마지막 목표를 공식 폐장 경계로 정의해야 한다.",
      "주의: 주최 체결은 예정 시각의 공식 1분봉 시가다. 외부 30분봉 시가는 연구용 대용이며 동일 체결가를 보장하지 않는다.",
      "주의: adjust=none 추가 요청으로 기본 API의 NVDA·AMZN·GE 과거 값이 수정 기준임을 확인했다. 기본 스냅샷에 Yahoo 분할을 다시 곱하지 않았다.",
      "모델 수치 입력은 수익 비율 및 상대 가격이다. 현재 과거 스냅샷이 당시 명목가격·실제 수신 버전이라는 인증은 아니다.","",
      "3. 뉴스·공시",
      f"뉴스 공통 기간 목록 {len(catalog):,}건. 원래 누락된 {gaps['original_missing_dates']}일 중 후보 기사가 있는 날짜 {gaps['dates_with_any_supplement']}일, 정밀 시각 근거 보완이 있는 날짜 {gaps['dates_with_strict_supplement']}일.",
      "이 수치는 날짜별 일부 기사 보완이며 30종목의 모든 기사 복원을 뜻하지 않는다.",
      "strict 기본 모드: 원천의 발행·과거 수집 시각을 대조한 보관 자료 및 현재 발행사 시각·보관 제목을 대조한 자료.",
      "발행사 제목·시각 확인 160건. 현재 메타데이터 대조가 과거 원문 불변성 인증을 뜻하지 않는다.",
      "lagged 선택 모드: 날짜만 있는 자료의 발행·수정·파티션/검색 종료일 중 늦은 날짜에서 이틀 뒤 UTC 자정부터 허용한다.",
      "이는 명시적 연구 가정이며 원래 장중 발행 시각을 복원한 것이 아니다. 기본 strict 결과와 섞어서 주장하지 않는다.",
      f"현재 공개 RSS 추가 {rss['added']}건. 발행 시각과 실제 수신 시각을 기록하며, 이번 수신 이전 과거 라운드에 소급 입력하지 않는다.",
      "Apple RSS는 발행 시각 없이 수정 시각만 있어 이번 기본 수집에서 제외했다. NVIDIA 발표와 BBC 보도는 출처를 구분해 보관했다.",
      "현재 2026년 9~10월 과거 뉴스 구간은 충분히 복원되지 않았다. 이 공백은 허용된 결측으로 남겼다.",
      f"SEC 시점별 재무 관측 {fact_count:,}개 버전. 공시 이벤트의 가장 늦은 filingDate {latest_filing}.",
      "결산일을 공시일로 쓰지 않는다. 실제 접수 시각과 신고일 다음 날 ET 자정 중 보수적인 경계를 사용한다.",
      "해당 판단 시점까지 공개된 accession별 재무 버전만 조회하고, 뒤에 나온 정정 공시를 과거로 가져오지 않는다.",
      "공시 메타데이터 및 XBRL 사실이며 전체 공시 본문 수집은 아니다. 공시를 뉴스 기사로 바꿔 세지 않는다.","",
      "4. 연도별 관측 범위 — 최근 72시간 strict 기사 최소 1개가 조회되는 종목-라운드 비율",
    ]
    for row in audit["annual_input_coverage"]:
        lines.append(f"{row['year']}: {row['strict_news_observed_fraction']:.2%}; 지연 모드 기사 관측 {row['lagged_news_observed']:,}/{row['rows']:,}행.")
    lines += ["이 비율은 뉴스 완전성·성능 점수가 아니다. 최근 연도의 정밀 시각 뉴스가 적으므로 뉴스 효과의 평가 시 구간별 차이를 함께 봐야 한다.","",
      "5. 검산과 재현",
      f"원본·가공 파일 해시, 마감 이전 입력, 미래 목표 격리, 시점별 조회 등 {audit['check_count']}개 검산 항목 통과.",
      "별도 시간 경계 회귀 검사 12개 통과: DST, 휴일·조기폐장, 정확한 마감 제외, 뉴스 공백, 재무 정정, 잘못된 OHLC 등.",
      "이전 수집 단계의 6,363개 해시 검산 기록은 metadata/collection_audit.json에 별도 보존했다.",
      "대표 조회: .venv/bin/python scripts/query_competition_data.py --round-id historical-2026-10-09-r7 --ticker MSFT",
      "날짜 뉴스 포함 별도 모드: 같은 명령에 --news-mode lagged 추가.",
      "검산: .venv/bin/python scripts/audit_temporal_inputs.py",
      "환경: 새 작업 공간의 .venv. 설치 버전은 requirements-preprocessing.lock.txt. 기존 프로젝트 환경은 변경하지 않았다.","",
      "6. 주요 산출물",
      "data/processed/competition_v1/round_features.parquet: 라운드별 입력과 결측 표시",
      "data/processed/competition_v1/round_targets.parquet: 분리된 미래 목표; 입력으로 사용 금지",
      "data/processed/competition_v1/bars_30min.parquet: 정규장 기대 격자와 원시 가격 관측·결측",
      "data/processed/competition_v1/temporal.sqlite: 뉴스·공시·재무의 시점별 읽기 전용 조회",
      "data/processed/competition_v1/news_catalog_2021_2026.parquet: 공통 기간 뉴스 목록",
      "metadata/collection_window_v1.json: 요청 기간과 출처별 실제 확보 범위",
      "metadata/temporal_inputs_audit_v1.json: 실제 검산과 연도별 입력 관측 비율",
      "metadata/price_adjustment_probe_v1.json: 수정 기준을 확인한 104봉 비교",
      "reports/NEXT_MODEL_BASIS_KO.txt: AlphaQuanter/EvolveTrade 역할과 미확정 백본 후보",
      "reports/query_example_2026_MSFT.json: 실제 조회 예시, 미래 목표 없음", "",
      "7. 사용 범위와 남은 사항",
      "완전 뉴스가 아닌 관측 가능한 자료와 결측 처리로 연구 입력을 준비했다. 아직 모델 성능 개선을 주장할 결과는 없다.",
      "Yahoo 과거 보관 자료는 CC-BY-NC-SA-4.0 비상업 학술 연구 조건이다. 최종 재현 자료 공유 시 원문 재배포 조건을 별도로 적용해야 한다.",
      "2025년의 이전 연구 노출 이력을 유지한다. 2026년 분리만으로 새로운 미관측 최종 시험이라고 주장하지 않는다.",
      "뉴스·재무의 2026년 자료는 추론에도 사용한다. 이후 실제 대회 운영에는 새로운 자료 수집을 라운드마다 갱신할 실행기가 필요하며 현재 자동 서비스는 설치·시작하지 않았다.",
      "기존 후보·공식 원본·과거 결과 보존. 유료 API 비용 0원. 인증 정보를 보고서에 복사하지 않았다.","",
      "출처별 실제 뉴스 발행일 범위:"]
    for source in sources:
        lines.append(f"{source['source']}: {source['first_date']}~{source['last_date']}, {source['records']:,}건 (2020 보조 자료 포함)")
    (ROOT/"reports/PREPROCESSING_KO.txt").write_text("\n".join(lines)+"\n")
    print("전처리 보고서 작성 완료",len(catalog),"개 공통 기간 뉴스 목록")


if __name__=="__main__":
    main()
