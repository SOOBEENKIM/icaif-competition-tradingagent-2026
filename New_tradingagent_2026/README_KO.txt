New_tradingagent_2026 — 새 작업 공간
준비일: 2026-10-12

최신 상태 — 전처리 완료
공통 목표 기간: 2021-01-01~2026-10-12 현재. 출처별 뉴스 누락은 결측으로 유지합니다.
가격 실제 범위: 2021-01-04~2026-10-09 (현재 미국 10월 12일 개장 전).
뉴스·재무도 2026년 평가·추론용 자료를 포함합니다. 현재 RSS를 과거 라운드로 소급하지 않습니다.
시점 정렬·결측·제약·조회 사용법: reports/PREPROCESSING_KO.txt
요청 기간과 실제 확보 범위: metadata/collection_window_v1.json
실제 검산: metadata/temporal_inputs_audit_v1.json
이후 모델 설계 제안: reports/NEXT_MODEL_BASIS_KO.txt
새 전처리 환경: 이 폴더의 .venv, 버전 고정 requirements-preprocessing.lock.txt
모델 학습·성능 평가·공식 제출·자동 서비스 시작은 하지 않았습니다.

1. 현재 준비한 내용
사용자가 만든 이 폴더에서 새 구현을 진행합니다. 기존 프로젝트의 모델·후보·결과·인증 자료는 가져오지 않았습니다.
공식 starter kit와 공식 history data는 공개 배포처에서 새로 다운로드했습니다.
SEC 재무·공시, 2026년 Twelve Data 가격, 공개 뉴스 아카이브도 수집했습니다.
외부 수집의 최종 범위·검산·누락: reports/DATA_COLLECTION_KO.txt
기계 판독 요약: metadata/data_collection_summary.json

starter-kit/
  주최 측 공식 코드·문서·예제 45개 파일입니다. 원본을 수정하지 않았습니다.
  저장소: https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition
  고정 커밋: 39cc9acfa2f1c33c3213086b83847c07bd7493bb
  GitHub의 45개 blob 해시와 다운로드 파일을 대조했습니다.

data/raw/official/hourly_data_2021_2026.zip
data/raw/official/hourly_market_data_2021_2026.parquet
  배포 페이지: https://hackathon2.deepintomlf.ai/datasets/1833/
  공개 다운로드: https://hackathon2.deepintomlf.ai/datasets/download/id/1833/
  페이지의 라이선스 표기: MIT
  ZIP SHA256: 396a36e86d5db7447a645276a299177413a86157ddf38e9c2b71134788051652
  Parquet SHA256: d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a
  새로 받은 ZIP과 Parquet의 해시는 이전 공식 자료 기록과 같습니다.

2. history data의 실제 구조
30종목, 263,001행, 10개 열, 1,255개 거래일입니다.
timestamp_et의 실제 최솟값: 2021-01-04 09:30:00
timestamp_et의 실제 최댓값: 2025-12-31 15:00:00
열: timestamp_et, trading_date, ticker, open, high, low, close, adj_close, volume, sector_group
저장된 행의 null은 없고 ticker와 timestamp_et의 중복도 없습니다.
다만 timestamp별 종목 수는 1~30개로 다르므로, 전체 기대 행이 빠짐없이 있다는 뜻은 아닙니다.
timestamp_et에는 명시적인 timezone 메타데이터가 없습니다. bar 시작/종료 의미, 조기 폐장, 상장 시점, 수정주가 규칙을 먼저 확인해야 합니다.
파일명에 2026이 포함돼 있지만 실제 수록 가격은 2025-12-31까지입니다.

3. 외부 자료와 이후 순서
SEC는 2020년부터 2026-10-12까지의 공시 목록과 XBRL 사실을 받았습니다. 결산일과 공시 시각을 구분하고 accession별 버전을 보존합니다. 전체 공시 본문 수집은 아닙니다.
Twelve Data는 2021~2025년의 30분봉과 2026년의 1시간봉·30분봉을 받았습니다. 공식 과거 가격과 봉 구간이 달라 바로 이어 붙이지 않았습니다.
뉴스는 시각 근거 모드 strict와 날짜 자료의 지연 가정 모드 lagged로 구분했습니다. 전체 뉴스 완전성이나 과거 원문 불변성을 인증한 것은 아닙니다.
라운드 마감에 고정된 가격·뉴스·공시 조회와 입력/미래 목표 분리를 완료했습니다. 명시된 연구 가정과 결측 범위에서 실험 입력으로 사용할 수 있습니다.
후속 학습 경계·비용·계좌 규칙의 평가기와 모델·agent는 이후 구현 대상입니다.

4. 폴더 용도
starter-kit/       공식 원본
data/raw/official/ 공식 원자료와 배포 ZIP
data/raw/external/ 외부 원자료·출처·다운로드 영수증
data/processed/    연도·출처별 가공 후보와 이상 가격 격리
src/              공개 자료 수집 공통 도구
configs/          비밀값 없는 뉴스 회사명 설정
scripts/          수집·정리·검산·보고 도구
runs/             새 실행 결과 예정
reports/          수집 결과와 한계
metadata/         출처, 커밋, 파일 해시, 원자료 구조 확인 기록

5. 현재 상태와 이후 검증 범위
외부 가격·재무 API와 공개 뉴스 수집을 실행했습니다. 유료 플랜 구매·전환은 하지 않았습니다.
새 작업 폴더에 전처리용 .venv를 만들었습니다. 모델 실행·학습, 백테스트, 공식 등록·제출·주문, 자동화·연구 서비스 시작은 미실행입니다.
초기 수집은 기존 Python 환경을 사용했고, 후속 시점 전처리는 새 .venv를 사용합니다. 기존 환경 패키지는 변경하지 않았습니다.
공식 starter kit의 실행·업로드 명령은 다운로드 과정에서 실행하지 않았습니다.
이전 프로젝트에서 이미 검토한 2025년 등의 자료 노출 이력은 유지됩니다. 새 폴더 또는 새 다운로드를 새 미관측 시험으로 취급하지 않습니다.

6. 로컬 설정과 검산
Twelve Data 키: .env.local의 TWELVEDATA_API_KEY. 이 파일은 소유자만 읽고 쓰는 권한으로 두고 공유하지 않습니다.
SEC 요청: 실행 환경의 SEC_CONTACT_EMAIL을 요청 헤더에만 사용합니다.
이 폴더에서 이전 수집 검산: .venv/bin/python scripts/audit_collected_data.py
날짜·가격 경계 검사: .venv/bin/python scripts/test_data_boundaries.py
라운드·뉴스·정정 공시 검사: .venv/bin/python scripts/test_temporal_inputs.py
최종 전처리 검산: .venv/bin/python scripts/audit_temporal_inputs.py
시점별 조회: .venv/bin/python scripts/query_competition_data.py --round-id historical-2026-10-09-r7 --ticker MSFT
초기 metadata/setup_verification.json과 official_sources.json은 공식 자료 다운로드 당시의 기록입니다.
현재 외부 수집 상태는 metadata/data_collection_summary.json과 collection_audit.json을 확인합니다.

공식 외부 데이터 규정:
https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/39cc9acfa2f1c33c3213086b83847c07bd7493bb/starter-kit/docs/llm_and_external_data.md
Twelve Data 무료 범위 확인 자료:
https://twelvedata.com/pricing
SEC EDGAR API 문서:
https://www.sec.gov/search-filings/edgar-application-programming-interfaces
