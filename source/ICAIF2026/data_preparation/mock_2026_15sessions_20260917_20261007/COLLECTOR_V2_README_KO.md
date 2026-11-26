# Twelve Data 2호출 일봉 진단 — 수집기 v2

확정 평가 구간은 2026-09-17~2026-10-07의 NYSE 연속 15거래일입니다. 이 변경은 일봉 날짜 경계 진단용이며 전체 가격 수집 완료를 의미하지 않습니다. 기존 연구·기존 실행 원본·기존 정규화 결과는 수정하지 않았습니다.

## 사용자 로컬 실행

```bash
cd /Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007
python3 collect_twelvedata_manual.py --stage daily-diagnostic --remaining-credits 2
```

무료 잔여 quota를 직접 확인하고 숨김 API 키 입력 후 `SEND`를 입력합니다. 에이전트는 키를 읽거나 인증 호출을 실행하지 않았습니다. 키는 메모리의 Authorization 헤더에만 사용하고 URL·환경변수·파일·로그에 저장하지 않습니다. HTTPS `api.twelvedata.com` 고정, 프록시 미사용, 리다이렉트 전부 거부, 단일 요청, 요청 사이 8.5초, 재시도 0입니다. HTTP429·HTTP/API 오류는 중단합니다. HTTP200이면서 날짜 결측인 응답은 보존하고 B 요청까지 수행합니다. 계정 등급·실제 quota는 코드가 인증하지 않습니다.

A: `/time_series` AAPL `interval=1day&date=2026-10-07`, start/end 없음.
B: `/time_series` AAPL `interval=1day&start_date=2026-10-06&end_date=2026-10-08`, date 없음.
공통: `country=United States`, `timezone=America/New_York`, `prepost=false`, `adjust=none`, `order=asc`, `outputsize=5000`, `format=JSON`.
정확한 전체 파라미터는 `twelvedata_daily_diagnostic_plan.json`에 있습니다. 공급자 date 처리 가능 여부도 실제 응답으로 검증하며 성공을 미리 가정하지 않습니다.

## 결과 경로·스키마

새 디렉터리 `twelvedata_user_runs/<UTC 실행시각>_daily-diagnostic/` 안에 다음을 저장합니다.

- `AAPL_daily_date_20261007.body`, 동명의 `.metadata.json`
- `AAPL_daily_range_20261006_20261008.body`, 동명의 `.metadata.json`
- `request_plan.json`, `collection_log.jsonl`, `raw_integrity_manifest.json`
- `raw_validation_result.json`, `stage_result.json`
- `inputstore/daily_diagnostic_candidates.jsonl`, `excluded_diagnostic_daily_labels.jsonl`

원본 응답은 그대로 보존합니다(키가 응답에 반사될 경우 해당 바이트만 REDACTED 표시하고 시장 증거로 통과시키지 않습니다). 메타데이터는 요청 파라미터·HTTP 상태·현재 요청/수신 시각·body SHA256를 포함합니다. 과거 봉의 당시 published_at/received_at은 현재 수신 시각과 다르며 알 수 없으므로 null입니다.
일봉 후보 스키마는 원본 date-only datetime, 날짜 해석, 원본 OHLCV 문자열, response/row index, adjustment 요청, 구조 검증 상태, `available_at_verified=false`, `evaluation_use_approved=false`, `organizer_feed_match=unknown`을 포함합니다. date-only 라벨을 epoch 또는 특정 장중 시작 시각으로 강제하지 않습니다. Oct8 등 목표 밖 날짜는 후보에서 제외하고 별도 기록하며 원본에서 삭제하지 않습니다. 미래 평가 가격 저장소에 자동 병합하지 않습니다.

## 통과와 차단 조건

`diagnostic_data_verified=true`는 HTTP200만으로 설정되지 않습니다. 요청/메타데이터/원본 해시를 재확인하고 AAPL·1day·USD·America/New_York·상장 메타데이터, 정확한 요청 파라미터, 날짜순서·중복 없음, 양의 유한 OHLC·OHLC 관계·정수 비음수 volume을 검사합니다. A는 Oct7 한 날짜, B는 Oct6/Oct7의 실제 날짜 라벨을 요구하며, 두 요청의 Oct7 close는 Decimal로 같아야 합니다. 현재 확보한 Oct6 일봉을 Oct7에 대용하지 않습니다.

`execution_access_verified_AAPL_sample`은 실제 분봉 전체 시각 격자 검증을 통과한 AAPL 표본에만 해당합니다. 일봉 진단 stage는 분봉을 요청하지 않으므로 이 값은 false입니다. 일봉 날짜 커버리지 통과가 공식 auction 가격·주최 피드·30종목 접근권한·당시 입력 가용성을 인증하지 않습니다. EOD 후보의 원본 epoch는 그대로 보존하고 공개 스키마상 의미 불명/날짜 충돌 때문에 평가 사용 false로 격리합니다. 마지막 분봉 종가 대용은 없습니다.

`--stage collect`는 진단 통과 여부와 관계없이 키 입력 전에 exit3으로 차단합니다. 기존 stage_result의 summary boolean을 바꿔도 원본 재검사를 건너뛸 수 없습니다. 진단의 실제 응답 검토와 후속 준비 판단 전에는 bulk를 해제하지 않습니다. 수집 직후 생성한 해시 manifest는 로컬 파일 일관성 증거이며 공급자의 전자서명은 아닙니다.

## 변경·검증

기존 버전은 `versions/20261008_before_daily_diag/`에 SHA256와 함께 보존했습니다. collector의 2호출 stage/raw gate, pure validator, 최소 정규화 변경(EOD 격리·일봉 라벨 보존)만 추가했습니다. 기존 v1 오프라인 gate 감사는 보관 v1 코드를 읽도록 고정했습니다.
검증: 안전성·계획 26개, 실제 원본과 오류 거부 32개 PASS. 새 진단 인증 runtime은 아직 실행되지 않았습니다. 테스트는 네트워크 0·자격증명 접근 0이며 실제 기존 응답의 메모리 변형과 자동 삭제 임시 사본만 사용했습니다. 실제 계정·quota·신규 Oct7 일봉은 테스트로 만들어내지 않았습니다.

무료 정책/필드 정의 근거: https://twelvedata.com/pricing , https://twelvedata.com/terms , https://twelvedata.com/docs , https://support.twelvedata.com/en/articles/9935903-us-equities-market-data , https://support.twelvedata.com/en/articles/6374888-why-close-and-ohlc-prices-can-differ . 공개 설명과 실제 계정 entitlement 검증은 구분합니다.
