# 모의대회 데이터 준비 — 실제 수집 검증 결과

**원본·정규화·발행 검증 완료. 전체 가격 완전성은 미완료입니다.** OPEN3,149/3,150, 공급자 sessionclose450/450, 초기warmup1,800/1,800. GS의2026-09-22 13:30ET 체결가1칸과 전체분봉54개가 결측입니다. 가격대체·보간·재시도0. 당시입력가용성·주최피드/auction일치는 미인증입니다.

## 확정 범위

성과·결측 확인 전에 고정한 연속15거래일: 2026-09-17, 2026-09-18, 2026-09-21, 2026-09-22, 2026-09-23, 2026-09-24, 2026-09-25, 2026-09-28, 2026-09-29, 2026-09-30, 2026-10-01, 2026-10-02, 2026-10-05, 2026-10-06, 2026-10-07.

공식30종목은 `universe.json`/`manifest.json.symbols`에 있습니다. 매일09:30~15:30ET 매시반7round, cutoff09:10 및 이후매시25분exclusive. NYSE 일정상 해당15일 모두16:00ETclose이며 조기폐장일0. 이 구간America/New_York는EDT(-04:00), executionUTC13:30~19:30, closeUTC20:00입니다. calendar는 공식예정휴장일 기반이며 예기치않은시장중단 별도인증은 없습니다.

사용자실행90request(30종목×2분봉+1일봉), agent인증요청/키조회/외부재수집0. 원본run:
`twelvedata_user_runs/20261008T081847404121Z_collect/`.
수신시각UTC 2026-10-08T08:18:48.698747+00:00~2026-10-08T08:33:44.585943+00:00. 이 시각은 현재수집 관측이며 과거봉의 당시수신시각이 아닙니다.

## 실제 확보·제외

| 항목 | 실제/목표 | 상태 |
|---|---:|---|
|정확한symbol+minute 1m OPEN|3,149/3,150|GS Sep22 13:30ET(17:30UTC) 한칸missing|
|공급자일봉 session close|450/450|원본date-only label→calendar16:00ET매핑|
|전체1m원천범위|187,146/187,200|16세션Sep16~Oct7,54분missing|
|전체일봉원천범위|2,250/2,250|75세션Jun23~Oct7|
|최초60일warmup|1,800/1,800|Jun23~Sep16,30종목×60|
|최초Sep16완료30분lookback|900/900|15:30~15:59ET,30종목×30|
|각round 완료30분lookback|3,132/3,150records|18records불완전,26missingreferences|
|각round 과거60일lookback|3,150/3,150records|평가당일일봉0개입력|
|당시가용성 검증|0|available_at_verified=false|

90응답HTTP200이지만77request만전체범위성공,13request는결측-only partial. 반환행의OHLCV·종목·timezone·timestamp는유효하며 malformed/null/중복/범위밖행0입니다. 결측은원본에아예없는분봉이며 다른시각으로채우지 않았습니다. 일봉endOct8 요청에서Jun23~Oct7의75labels만확인됐고Oct8반환행0입니다. adjust=none/prepost=false는정확히요청했지만 실제수정주가처리·원래vintage는독립인증하지 않았습니다.

분봉결측 종목별(미기재19종목은0): CAT 25, CVX 1, DIS 1, GS 4, JNJ 1, LLY 6, NEE 2, NKE 2, PYPL 1, TMO 10, XOM 1.
분봉결측 날짜별(미기재Sep16/Sep24/Oct5는0): 2026-09-17 2, 2026-09-18 4, 2026-09-21 1, 2026-09-22 1, 2026-09-23 1, 2026-09-25 3, 2026-09-28 2, 2026-09-29 3, 2026-09-30 27, 2026-10-01 1, 2026-10-02 4, 2026-10-06 4, 2026-10-07 1.
정확한54개symbol/date/minute/request목록은 `validation/bulk_actual/missing_minute_cells.csv`, 모든30×16symbol-date coverage는 `minute_coverage_by_symbol_date.csv`에 있습니다.13실패범위request는 `request_coverage.json`,18불완전input은 `asof_missing_records.json`. GS 체결1칸은 `evaluation_future_pricestore/verified_bulk_excluded_execution_targets.jsonl`에제외표시했습니다. 날짜·종목domain은줄이지 않았습니다.

## 확정 경로·스키마

독립루트: `/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007`.

- 체결패널: `evaluation_future_pricestore/verified_bulk_executionpanel.jsonl` —3150칸,success3149/missing1.
- 종가패널: `evaluation_future_pricestore/verified_bulk_sessionclosepanel.jsonl` —450칸,source success450.
- 입력분봉: `inputstore/verified_bulk/minute_ohlcv.jsonl` —각asof 허용target의union94,474실제행만 포함.
- 입력일봉: `inputstore/verified_bulk/daily_ohlcv.jsonl` —Jun23~Oct6의과거세션union2,220행. Oct7일봉은이입력파일에없음.
- 초기warmup: `inputstore/verified_bulk/warmup_daily_60sessions.jsonl` —1800행.
- 초기분봉lookback: `inputstore/verified_bulk/initial_lookback_20260916.jsonl` —900행.
- round-asof: `inputstore/verified_bulk/asofmanifest.jsonl` —3150symbol-rounds,정확last30/prior60allowlist. 소비자는반드시해당roundallowlist를적용해야함.
- 전체1m/1day역사정규화자료는원본run의 `inputstore/minute_ohlcv.jsonl`/`daily_ohlcv.jsonl`에보존. 여기에있는전체봉을모델에그대로입력하지않음.
- 공식JSONschema: `validation/bulk_actual/schema_verified_bulk.json`의 `$defs/minute,daily,execution,sessionclose,asof`. 스키마·source/status설명은 `SCHEMA_BULK_README_KO.md`.
- 최신 `manifest.json.counts/current_acquisition/data_stores`가위데이터를가리킴. 기존Yahoo baseline과과거run은별도보존하며 최신가격으로재사용하지않음.

원본가격문자열·source_response/row_index·원본datetime·source_meta·현재received_at·ET/UTC변환을보존했습니다. source검증success와organizerfeedunknown을별도flags로둡니다. minuteOPEN은공급자bar-start라벨에정확히매칭되지만 openingauction/주최feed와같다는주장이아닙니다. 일봉datetime은날짜라벨이며16:00timestamp관측이아닙니다.16:00은calendar에서derivedmapping하고, 공급자가설명하는daily EOD close필드를사용했습니다. closingauction·주최pricefeed 일치는unknown입니다. 마지막분봉/16:00bar close대용0. 과거EOD2응답은원래폴더에격리유지하고 bulk종가에사용하지않았습니다.

입력봉완료와cutoff순서는derived검증(`bar_end<cutoff`)입니다. original published_at/received_at은unknown(null),safeearliestcutoff=null,추정지연으로당시가용을인증하지않았습니다. verifiedeligible0/model_point_in_time_ready=false. 평가당일일봉·미래체결패널을asof입력에사용하지않습니다.

## 검증·해시·미완료조건

독립원본/정규화검증27개 PASS,발행본전수schema/provenance/asof검증11개 PASS. 보안26·bulk오류거부40·이전자료회귀32/16/26 PASS. 기존프로젝트parquet/manifest/reference/checkpoint/실험원장은수정하지 않았으며 referencehash회귀도통과했습니다. 모델·학습·추론·가상계좌·제출0.

- 실제raw manifest SHA256: `5f9304ae566de934c12b694552948a478587d2e82976b9b5e6d89005af442303`
- 실제run delivery manifest SHA256: `7babaa110e586de60a1b6fb610e931a22955ad4535afe51b5738bb51a51d84bf` (199파일검증;manifest자신제외)
- 루트전달파일은 `sha256_manifest.json`/`SHA256SUMS`로봉인하며원본run은별도deliverymanifest가봉인합니다. 이는로컬무결성증거이며공급자의전자서명은아닙니다.

**남은조건:** full3150평가에는GS exactOPEN1칸이없고,모든round의최소30분lookback에는18records가불완전합니다. 주최피드/공식auction동일성과실제당시전달은확인불가상태입니다. 따라서fullmock_evaluation_ready=false/model_point_in_time_ready=false를유지했습니다. 허용된이번작업에서추가인증·외부수집·대체를하지 않았습니다.

공식/정책근거(원본문서스냅샷은rawresponses에보존): [대회starter-kit](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/tree/main/starter-kit), [NYSE일정](https://www.nyse.com/trade/hours-calendars), [무료한도](https://twelvedata.com/pricing), [약관](https://twelvedata.com/terms), [API/bar시각정의](https://twelvedata.com/docs), [US equity데이터정책](https://support.twelvedata.com/en/articles/9935903-us-equities-market-data), [daily close정의](https://support.twelvedata.com/en/articles/6374888-why-close-and-ohlc-prices-can-differ). 사용자Basic계정선언과실제30종목자료반환은기록하되계정요금등급/지속권한을별도로인증하지않았습니다. 본데이터는개인작업폴더에저장했고공개배포하지않았습니다.
