최신 실제 수집·검증 결과: [FINAL_DATA_PREPARATION_REPORT_KO.md](FINAL_DATA_PREPARATION_REPORT_KO.md). 사용자90호출실행완료;GS체결1칸·분봉54개결측을유지합니다. 아래수집준비문서는과거상태입니다.

최신 사용자 전체 수집 준비/명령: [BULK_V3_READY_KO.md](BULK_V3_READY_KO.md). 이전 bulk차단 보고서는 당시상태입니다.

# 모의대회 가격·입력 수집 증거 — 부분 확보 / 전체 수집 미완료

확정 폴더: `/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007`

평가 기간은 **2026-09-17~2026-10-07 연속 15거래일**이다. 성과나 결측을 보고 선택·변경하지 않았다. NYSE 공식 예정 달력과 규정에 따라 모두 09:30~16:00 EDT(UTC−04:00), 조기폐장 없음. 이 달력은 예기치 않은 휴장 사건을 독립 인증한 기록은 아니다. 공식 대회 schedule.json은 10월 실제 대회 일정이며, 여기서는 rules.md의 시간을 과거 모의 세션에 적용했다.

기대 평가 셀은 체결가 **3,150 = 15×7×30**, 종가 **450 = 15×30**이다. 기대 그리드를 만든 사실은 가격 수집 성공을 뜻하지 않는다.

| 자료 | success | unverified | missing |
|---|---:|---:|---:|
| exact 1분봉 OPEN 체결가 | 0 | 14 | 3,136 |
| 공급자 정의 정규 세션 종가 | 0 | 0 | 450 |
| 최소 60거래일 일봉 예열 | 0 | 0 | 1,800 |

AAPL 10월 6~7일 시험 요청만 HTTP 200으로 실제 확보했다. 원본 timestamp 781개 중 정규장 timestamp 780개, 유효 OHLCV 후보 **779개**, OHLCV 전부 null인 **10월 7일 12:42 ET 1개**, 정규장 밖/마감 경계 표본 **10월 7일 16:00 ET 1개**다. 원본은 보존했고 null을 채우지 않았다. 14개 라운드 OPEN은 정확 symbol+minute timestamp로 일치한다. bar-start 해석은 응답 grid와 client 구현에서 도출한 것이며 경매가·주최 피드 동일성을 인증하지 않는다. 16:00 표본은 거래소 공식 종가나 정상 정규 분봉으로 사용하지 않았다.

Yahoo 약관은 **2026-10-08 06:13:04.598216 UTC**에 실제 조회했다. `1. Using the Services / Member conduct`의 자동 접근·수집 조항에서 사전 명시적 허가를 요구한다. 시험 후 이 제한을 확인하여 추가 chart 요청·보존 기간 경계 시험·전체 수집을 중단했다. 시험 응답은 개인 폴더에 격리 보존하며 대회 허용 피드로 인증하지 않는다. 가격을 다른 종목·시각·기존 시간봉에서 대체한 건수는 **0**이다. Yahoo 원본 데이터는 외부 공개하지 않는다.

## 파일과 스키마

JSONL은 한 줄에 한 JSON 객체, null은 미확보/미관측, CSV는 헤더 포함 UTF-8이다. `schema.json`에 타입·필수 필드·기본키가 있다.

- `rawresponses/*.body`, `*.metadata.json`: 원본 bytes, 요청 URL·무인증 접근 방식·HTTP 상태·UTC 수신시각·헤더. 가격은 시험 요청 한 건이다. 나머지는 공식 문서·정책 증거다.
- `evaluation_future_pricestore/exactexecutionpanel.jsonl`: PK `(symbol, execution_utc)`, `price_open_1m`, original epoch, ET/UTC, decision cutoff, exact match, status, feed/adjustment/policy, source row. 3,150행. 입력으로 사용 금지.
- `evaluation_future_pricestore/sessionclosepanel.jsonl`: PK `(symbol, session_date)`, 공식 세션 마감 ET/UTC, `vendor_session_close`, `vendor_daily_close`, 날짜·close 시각 mapping, `primary_exchange_auction_verified`, `organizer_feed_match` 별도. 450행, 가격 모두 null. 공급자가 정의한 세션 종가와 경매 인증을 혼동하지 않는다.
- `inputstore/minute/unverified_probe_ohlcv.jsonl`: PK `(symbol, original_timestamp)`, 780행, OHLCV·bar start/end·수정 상태·원본 row·현재 receipt·과거 availability. null행을 status missing으로 보존.
- `inputstore/daily/STATUS.json`, `missing_report.csv`: 예열 **2026-06-23~09-16 60세션** 미확보. 매 라운드 60일을 지원할 합집합은 06-23~10-06 74세션, 2,220셀 미확보. 빈 일봉 파일을 확보 데이터로 만들지 않았다.
- `inputstore/asofmanifest.jsonl`: 105라운드×30종목 = 3,150행. 매 symbol-round에 정확한 지난 30완료분봉 목표와 60완료일봉 날짜, 후보 ID, 누락, cutoff 및 verified 여부. 분봉 목표 참조 94,500개 중 실제 후보 참조 390개, 누락 94,110개. 30분봉 후보가 완비된 symbol-round는 AAPL 13개이나 실제 가용 인증은 0개.
- `tradingcalendar.csv`, `calendar_basis.json`, `round_schedule.jsonl`: 세션·예열 범위와 09:10 / 이후 매시25분의 배타적 deadline, 09:30~15:30 execution. cutoff와 같은 시각에 끝나는 봉도 입력 후보에서 제외한다.
- `source_metadata/`: 공급자 원본 metadata, div/splits 응답 범위, 정책 URL·상태, 보존 범위 실험 한계, 기존 read-only manifest 참조 및 SHA256.
- `validation/missing_report.csv`, `input_lookback_missing_report.csv`, `validation_result.json`: 모든 미확보/미인증 평가 셀과 입력 부족, 독립 검증 결과.
- `collection_log.jsonl`, `errors.jsonl`: 요청·DNS 실패·정책 제한·미인증 원인.
- `sha256_manifest.json`, `SHA256SUMS`: 원본·정규화·문서·스크립트 SHA256. 자체 hash 순환, Python bytecode, 이후 사용자 수집 run은 제외한다.

수정주가: client 가격 조정·repair·반올림·보간 없음. Yahoo가 이미 적용한 split/dividend 조정까지 없다고 단정하지 않는다. 이벤트는 시험 요청 범위의 원본만 보존한다. 기존 2021~2025 시간봉 파일 및 원장은 수정·재사용하지 않았다. 기존 parquet hash는 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`이고 종료일은 2025-12-31이다.

## 실제 과거 가용성의 한계

현재 collection receipt는 observed, UTC↔ET 및 `bar_end=bar_start+1m`와 완료 순서는 derived, provider delay 가정은 적용하지 않음, 원래 published_at/received_at·안전한 최초 cutoff는 unknown이다. 모든 `available_at_verified=false`, `safe_earliest_cutoff=null`. bar_end가 cutoff보다 앞선다는 사실만으로 당시 제공을 인증하지 않는다. 원래 대회 피드가 제공되지 않아 주최 피드 일치는 모두 unknown. primary-exchange closing auction 인증도 0개이다.

## Twelve Data: 사용자 직접 실행용 준비, 아직 인증 요청 없음

`source_metadata/twelvedata_review.json`과 원본 공식 문서에 근거를 보존했다. Basic 문서상 8 credits/min·800/day, time_series 1 credit/symbol, outputsize 최대 5,000. datetime은 봉을 연 시각, intraday timezone은 America/New_York, daily timezone은 exchange-local이며 timezone 파라미터를 무시한다. 요청은 `prepost=false`, `adjust=none`으로 고정하지만 공급자 조정/이벤트를 독립 확인한 것은 아니다. 기본 adjust는 splits다.

공식 도움말은 일봉 close가 exchange official EOD를 사용한다고 설명한다. 이를 **vendor_session_close**로 공식 calendar close에 mapping하며 경매 인증과 주최 feed 검증은 별도 유지한다. 마지막 분봉이나 16:00 봉을 대용하지 않는다. 과거/EOD가 다음 거래일 자정 ET 이후 제공된다는 일반 정책은 개별 봉의 당시 실수신 증거가 아니다. default 실시간 feed와 과거 product를 같다고 가정하지 않는다. 무료 개인 내부 연구 이용 근거와 대회 허용 여부는 별도이며, 실제 계정 entitlement·잔여 quota·30종목 과거권한·retention은 아직 미검증이다. 계정 생성/변경, 유료 플랜, 로그인, 연락은 하지 않았다.

**이 스크립트는 사용자만 Mac 터미널에서 직접 실행한다.** 키를 채팅·스크린샷·파일·환경변수·shell 명령에 넣지 않는다. `getpass`가 화면에 표시하지 않고 메모리로 입력받는다. fallback echo는 오류로 중단한다. 범위를 읽고 사용자가 `SEND`를 입력해야 전송한다. 인증은 `Authorization` 헤더만 사용하며 저장하지 않는다. HTTPS 목적지는 `api.twelvedata.com` 고정, 모든 redirect 거부, 예외 상세/traceback 미출력, 응답의 키 echo 제거, request headers 미저장. Python 메모리 문자열의 안전한 zeroization을 보장하는 것은 아니며 프로세스가 종료하면 지속 저장된 키는 없다.

먼저 **최대 4호출** probe만 실행한다: AAPL 2일 1분봉·2일 일봉·날짜별 EOD 2회. 키는 프롬프트에 직접 입력한다.

```sh
cd /Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007
python3 collect_twelvedata_manual.py --stage probe --remaining-credits 4
```

출력은 `twelvedata_user_runs/<UTC시간>_probe/` 개인 폴더에 저장된다. 키 원문이나 전체 터미널 화면은 공유하지 않는다. `stage_result.json`과 정규화/누락 결과를 먼저 검토한다. probe는 이후 단계를 자동 실행하지 않는다. 현재 계정 quota는 사용자가 계정 화면에서 직접 확인해야 한다. 오류·403·429가 나면 중단하며 우회/자동 재시도하지 않는다.

다음 별도 **최대 1호출** boundary probe는 09-16~17 AAPL로 가장 오래된 필요한 분봉 범위를 점검한다.

```sh
python3 collect_twelvedata_manual.py --stage boundary-probe --remaining-credits 1
```

두 probe 접근검증을 통과하고 실제 무료 quota를 확인한 뒤 사용자가 별도로 선택하는 전체 단계는 **최대 90호출**(30종목×2개 8세션 분봉 요청 + 30종목 일봉 요청)이다. initial input30분 예열용 직전 09-16 세션을 포함한다. 분봉 각 block 최대 3,120행으로 5,000행보다 작다. 각 실행 단일 요청·8.5초 간격·재시도0, 예상 최소 12.6분+네트워크 시간. 별도 probe를 포함한 총 최대는 95호출이며 계정의 다른 사용량은 모르므로 실제 남은 quota로 제한한다.

```sh
python3 collect_twelvedata_manual.py --stage collect --remaining-credits 90 --probe-run twelvedata_user_runs/<probe폴더> --boundary-run twelvedata_user_runs/<boundary폴더>
```

위 `<...>`는 실제 생성 폴더명으로 대체한다. 해당 단계는 별도 run의 inputstore와 evaluation_future_pricestore로 정규화하며 기존 증거·가격 패널을 덮어쓰지 않는다. 실제 미래 응답이 오기 전에는 이 명령의 계정 접근·수집 완성을 주장하지 않는다. `--plan`은 무인증·무네트워크다. 기본 Python 표준 라이브러리만 필요하다.

## 검증 재현

```sh
python3 validate_independent.py
python3 security_validate_adapter.py
python3 seal_manifest.py --check
```

독립 검증은 수집/생성 코드를 import하지 않는다. 구조·schema·원본 일치·timestamp 단조성·DST·중복·OHLCV/null 보존·cutoff 순서·정확15일/30종목/0대체·기존 참조 파일 hash를 확인한다. 구조 26개 PASS와 `collection_complete=false`, `data_readiness_status=BLOCKED_INCOMPLETE`를 따로 반환한다. `--require-data-ready`는 현재 exit2로 실패한다. 검증 재실행은 결과 파일 시각을 바꾸므로 그 뒤 `python3 seal_manifest.py`로 새로 봉인해야 한다. 구조 통과를 가격 수집 완료로 해석하면 안 된다.


수집기 v2의 사용자 2호출 진단·차단 조건·결과 스키마: [COLLECTOR_V2_README_KO.md](COLLECTOR_V2_README_KO.md). 기존 baseline 및 user-run 원본 상태는 이 안내와 구분합니다.


최신 실제 일봉 진단 및 현재 확보 데이터/계획: [DAILY_DIAGNOSTIC_REVIEW_KO.md](DAILY_DIAGNOSTIC_REVIEW_KO.md). authoritative current counts는 manifest.current_acquisition에 있습니다.
