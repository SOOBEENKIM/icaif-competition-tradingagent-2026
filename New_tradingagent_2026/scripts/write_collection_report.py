"""완료된 수집·검산 기록에서 한국어 인계 보고서를 작성합니다."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from public_data import ROOT, now, write_json


def main():
    audit = json.loads((ROOT / "metadata/collection_audit.json").read_text())
    sec, news, body, price = [audit[k] for k in ["sec", "news_forecast", "news_finmultitime", "twelvedata"]]
    if audit["status"] != "통과" or news["collection_status"] != "수집 완료" or any(price[k] != 30 for k in ["companies"]) or price["30min"]["companies"] != 30:
        raise SystemExit("최종 수집과 검산이 완료된 뒤 보고서를 작성해야 합니다.")
    fact_years = {str(y): sum(x["facts"].get(str(y), 0) for x in sec["by_ticker_year"].values()) for y in range(2020, 2027)}
    summary = {"prepared_at_utc": now(), "collection_status": "계획한 공개 원자료 수집 완료; 원천 아카이브 공백과 입력 적격성 검증은 남아 있음", "official_price_rows": 263001, "sec_filing_metadata_rows": sec["filing_metadata_rows"], "sec_fact_observation_rows": sec["fact_observation_rows"], "news_headline_rows": news["selected_rows"], "news_unique_article_versions": news["unique_article_versions"], "news_body_candidate_rows_2020_2026": body["normalized_2020_2026_rows"], "price_2026_1h_accepted_rows": price["accepted_rows"], "price_2026_30min_accepted_rows": price["30min"]["accepted_rows"], "audit_status": audit["status"], "training_status": "미실행", "evaluation_status": "미실행", "submission_status": "미실행", "paid_upgrade_performed": False, "limitations": ["뉴스 제목 원천은 2026-08-31까지이며 2026-09-01 이후 보완이 필요함", "뉴스 원천의 2021~2025년 일부 날짜 파일 부재와 본문의 종목·연도 공백", "뉴스 제목 관련성과 과거 원문·공개 시각 확인 전 training_eligible=false", "공식 과거 가격과 API 시간봉의 구간 및 수정주가 차이 검증 필요", "2026년을 미래 시험으로 사용하는 구체적인 모델 동결·평가 계약은 미설정"]}
    write_json(ROOT / "metadata/data_collection_summary.json", summary)
    report = f'''공개 데이터 수집 결과 — New_tradingagent_2026
기록 시각: {summary['prepared_at_utc']}

1. 현재 결과
새 프로젝트 폴더에서 실제 원자료 다운로드와 가공, 검산을 수행했습니다.
계획한 공개 아카이브의 수집 요청은 완료했습니다. 모든 뉴스가 빠짐없이 모였거나
학습·시험 입력의 적격성까지 확정됐다는 뜻은 아닙니다.

공식 가격: 30종목 263,001행, 2021-01-04~2025-12-31.
2026년 Twelve Data 가격: 30종목, 2026-01-02~2026-10-09, 194일.
  1시간봉 원본 {price['raw_rows']:,}행 / 정상 {price['accepted_rows']:,}행 / 격리 {price['quarantined_rows']}행.
  30분봉 원본 {price['30min']['raw_rows']:,}행 / 정상 {price['30min']['accepted_rows']:,}행 / 격리 {price['30min']['quarantined_rows']}행.
SEC: 30종목, 법인 {sec['legal_entities']}개, 공시 목록 {sec['filing_metadata_rows']:,}건,
  XBRL 관측값 {sec['fact_observation_rows']:,}행. 접수 시각 연결이 없는 {sec['facts_without_safe_availability']}행은 asof_eligible=false.
뉴스 제목: {news['verified_output_files']:,}개 날짜별 파일에서 후보 {news['selected_rows']:,}행,
  동일 URL·ID·제목·발행일·수정일을 기준으로 고유 버전 {news['unique_article_versions']:,}개.
뉴스 본문: FinMultiTime 원본 23개 종목 파일 {body['candidate_fulltext_rows']:,}행 중
  2020년 이후 {body['normalized_2020_2026_rows']:,}행을 {body['normalized_files']}개 연도별 파일로 정리.
제목과 본문은 서로 다른 출처입니다. 두 자료를 연결하거나 중복 제거한 최종 기사 수로 합산하지 않습니다.

2. SEC 자료 범위와 시점
공시일 기준 2020-01-01~2026-10-12를 요청했습니다. 2020년은 2021년 초의
과거 공시 조회와 비교용 준비 구간입니다. 2026년은 별도 연도 폴더입니다.
공시 연도별 XBRL 관측값: {json.dumps(fact_years, ensure_ascii=False)}
30종목 모두 2021~2025년의 각 연도에 XBRL 자료가 있습니다.
다만 모든 표준·사용자 정의 항목이 완비됐다는 뜻은 아닙니다.
관측값은 항목·기간·단위·accession별이며 비교연도와 수정 공시를 포함합니다.
행 수는 독립된 기업 사건 또는 완전한 재무제표의 개수가 아닙니다.
submissions와 companyfacts를 받았으며, 10-K/10-Q/8-K 전체 본문을 받지는 않았습니다.

결산일 end와 공시일 filed, acceptance_at_source를 구분했습니다.
asof_safe_at_utc는 공시일 다음날 뉴욕 자정과 접수 시각+5분 중 늦은 시각입니다.
이는 보수적 조회 규칙이며 실제 과거 전파 지연의 인증은 아닙니다.
현재 SEC 자료의 사후 수정·삭제 이력을 모두 복원했다고 주장하지 않습니다.
XOM은 2026년 지주회사 승계에 따라 기존 CIK 34088과 신규 CIK 2115436을
분리 수집했습니다. 과거 CIK 연결의 SEC 원문 근거를 함께 저장했습니다.

3. 뉴스의 실제 범위
forecast-news의 고정 리비전에서 2020-12-01~2026-08-31 파티션을 대상으로
제목·URL·출처·발행일·수정일을 받았습니다. 전체 기사 본문은 이 출처에서 받지 않았습니다.
회사명·별칭을 제목에서 찾아 선별했으므로 기업 관련성에 오탐과 누락이 있습니다.
발행 날짜만 있고 장중 공개 시각은 없습니다. 발행일·수정일·아카이브 날짜 중
늦은 날짜의 이틀 뒤 UTC 자정을 보수적 가정으로 기록했으며,
point_in_time_verified=false, training_eligible=false로 두었습니다.
2021~2025년 원천에 날짜 파일이 없는 날은 {len(news['missing_2021_2025_archive_dates'])}일입니다.
빠진 날짜에 뉴스가 없었다는 뜻은 아닙니다. 날짜 목록과 종목별 연도 건수는
metadata/collection_audit.json에 있습니다.
2021~2025년 종목·연도 조합 중 제목이 한 건도 없는 조합:
{json.dumps(news['missing_2021_2025_ticker_years'], ensure_ascii=False)}
2026-09-01 이후 뉴스는 이 아카이브에서 확보하지 못했습니다.

FinMultiTime은 본문 자료를 제공하지만 30종목 중 파일이 있는 종목은 23개이며,
같은 종목에서도 일부 연도가 없습니다. 파일명 종목과 기사 관련성이 확정된 것은 아닙니다.
현재 원문이 과거의 동일 버전인지, 언제 수정됐는지도 확인 전이므로
asof_safe_at_utc=null 및 training_eligible=false입니다.
이를 30종목의 5년치 뉴스 본문 완성본으로 사용하면 안 됩니다.

4. 가격 시각과 품질
Twelve Data 문서상 datetime은 봉 시작 시각이며 장중 가격은 미조정입니다.
공식 과거 AAPL 자료는 09:30, 10:00, 11:00, ..., 15:00 시각이고,
API 1시간봉은 09:30, 10:30, ..., 15:30 시각입니다.
최신 starter kit의 실제 체결은 09:30~15:30의 1시간 간격, 하루 최대 7회입니다.
제출 마감은 첫 회 09:10, 이후 각 체결 5분 전입니다. 조기 폐장 시 일부 회차가 취소됩니다.
30분봉은 과거 봉 구간과 마감 전에 완료된 봉을 맞추기 위한 보충 원자료입니다.
아직 공식 과거 자료와 결합하거나 체결 평가를 수행하지 않았습니다.
봉 시작 시각에 그 봉의 종가·고가·저가를 알고 있다고 취급하면 미래 정보 누수가 발생합니다.

UNH 2026-07-01 1시간봉 11:30 및 30분봉 12:00에서 종가가 고가보다 0.005달러 높았습니다.
각 1행을 원본 그대로 보존하고 가공 가격에서 격리했습니다. 자동 보정·보간하지 않았습니다.

5. 검산과 실행 범위
최종 검산: {audit['status']}, 파일 해시 {audit['hashes_checked']:,}개 대조, 오류 {len(audit['errors'])}개.
공식 원본 해시, SEC 공시 날짜·본문 URL 및 사실 값 연결, 가격 원본/정상/격리 행,
뉴스 부분 다운로드 청크 및 가공 파일 해시, 뉴스 본문의 원본 행 연결을 확인했습니다.
SEC 날짜 경계·서머타임·시각 누락·실제 OHLC 오류 관련 회귀 검사 5개가 통과했습니다.
부분 다운로드한 뉴스 전체 ZIP/Parquet의 전체 파일 SHA를 검증한 것은 아닙니다.
FinMultiTime의 개별 ZIP 멤버 CRC와 선별 파일 SHA,
forecast-news의 내려받은 바이트 구간 SHA와 결과 파일 SHA를 검사했습니다.
뉴스 수집 중 중복 실행으로 생긴 불일치 5개는 원본을 recovery에 보존하고 재수집했습니다.
중복 방지 배타 잠금을 추가했고, 최종 검산에서 불일치는 해소됐습니다.
SEC 원본 CIK 문자열/정수 차이로 발생한 최초 감사 오류와 수정 근거도 recovery에 남겼습니다.

기존 모델·후보와 공식 원본을 변경하지 않았습니다.
학습·백테스트·공식 제출·주문·연구 서비스 재시작은 미실행입니다.
유료 플랜 구매·전환은 하지 않았습니다. Twelve Data 키는 .env.local에서만 읽고
요청 헤더로 전달했으며 데이터·보고서·URL에 복사하지 않았습니다.
새 가상환경은 만들지 않고 상위 프로젝트의 기존 Python 환경을 수집에 사용했습니다.
이전 2025년 노출 이력은 유지됩니다. 2026년 최종 시험의 동결·평가 계약도 아직 정하지 않았습니다.

6. 파일 위치와 재현
data/raw/official/                         공식 가격 원본
data/raw/external/sec/                     SEC 원본·다운로드 영수증
data/processed/sec/                        법인 스냅샷/연도별 공시·XBRL
data/raw/external/twelvedata/               1h·30min API 원본·영수증
data/processed/twelvedata/                 정상 가격과 격리 JSON
data/raw/external/forecast_news/            고정 리비전의 뉴스 부분 바이트 원본
data/processed/news_forecast/              날짜별 제목 후보와 해시 영수증
data/raw/external/finmultitime/             기사 본문 원본
data/processed/news_finmultitime/           연도별 기사 본문 후보
metadata/collection_audit.json              검산·범위·누락 상세
metadata/collection_verified_hashes.json    검산한 파일 해시
metadata/price_time_contract.json           봉 시각과 라운드 구분
metadata/recovery/                         중단·실패와 복구 이력

프로젝트 루트에서 사용하는 검산 명령:
../.venv/bin/python scripts/audit_collected_data.py
../.venv/bin/python scripts/test_data_boundaries.py
SEC 재수집 시 SEC_CONTACT_EMAIL 환경변수가 필요하며 연락처는 요청 헤더에만 사용합니다.
뉴스 제목 수집은 같은 범위·리비전에서 완료된 파일의 해시를 확인하여 재사용합니다.

7. 출처와 이용 조건
공식 규정: starter-kit/docs/llm_and_external_data.md
외부 자료는 공개무료·마감 전 이용 가능·출처/접근 방법 기록·이용약관 준수가 필요합니다.
다운로드 성공이나 아카이브의 라이선스 표기만으로 모든 개별 기사 이용 권한과
대회 입력 적격성까지 확정하지 않습니다. 기사 원문을 외부에 재배포하지 않았습니다.
SEC: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
XOM 승계: https://www.sec.gov/Archives/edgar/data/2115436/000119312526291990/d71068d8k12b.htm
가격: https://twelvedata.com/docs/mcp
장중 수정주가: https://support.twelvedata.com/en/articles/5179064-are-the-prices-adjusted
뉴스 제목: https://huggingface.co/datasets/shash42/forecast-news
  리비전 d0aac8c2f01c20f696806ef1f1c64af68bcdaff8, 데이터셋 표기 Apache-2.0.
뉴스 본문: https://huggingface.co/datasets/Wenyan0110/Multimodal-Dataset-Image_Text_Table_TimeSeries-for-Financial-Time-Series-Forecasting
  리비전 72d4e97b9acb92651949b8efb22c55676ff633ff, 데이터셋 표기 MIT.

8. 다음 작업에 필요한 사항
뉴스의 종목 관련성·과거 공개 및 수정 시각을 검증하고 부족한 본문/기간을 보완합니다.
가격의 구간·기업행동·실제 거래일과 제출 마감까지의 가용성을 맞춥니다.
그 다음 학습 구간·검증 구간과 조회 도구의 시점 필터를 고정할 수 있습니다.
이번 수집 결과만으로 AlphaQuanter형 학습 데이터가 완성되거나 성능 향상이 검증된 것은 아닙니다.
'''
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/DATA_COLLECTION_KO.txt").write_text(report, encoding="utf-8")
    print("수집 보고서 작성 완료")


if __name__ == "__main__":
    main()
