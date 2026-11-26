# Oct7 실제 일봉 진단 검토 결과

검토 run: `twelvedata_user_runs/20261008T072646172447Z_daily-diagnostic`.
원본·메타데이터·저장된 raw_validation_result/stage_result를 새 계산과 대조: 16개 검사 PASS. 원본 파일은 수정하지 않았습니다. 인증요청·키조회·shellhistory 조회 0건.

| 날짜 | OPEN | HIGH | LOW | CLOSE | VOLUME |
|---|---:|---:|---:|---:|---:|
|2026-10-06|332.28000|334.38000|330.62000|333.63000|30449000|
|2026-10-07|336.95999|338.67001|332.78000|336.67001|34128200|

A는 Oct7 한 날짜, B는 Oct6/Oct7 두 날짜. Oct7 모든 필드와 원본 문자열이 일치하고 Oct6 모든 필드는 이전 원본과 일치합니다. symbol AAPL, interval1day, timezone America/New_York, currencyUSD, NASDAQ/XNGS. 정확한 날짜 범위·날짜순·중복0·결측0·유한 양의 OHLC·OHLC관계·정수 비음수 volume 검사 통과. date-only 라벨을 epoch로 강제하지 않았습니다.

이전 range end=Oct7 요청 시각06:51:42.877UTC에서는 Oct6만 반환했고, 새 date=Oct7 요청07:26:46.175UTC 및 range end=Oct8 요청07:26:55.122UTC에서 Oct7이 반환됐습니다. 종료일 경계 제외 해석과 일치하는 증거입니다. 그러나 약35분 시각 차이, 기존 range의 동시 재요청 부재 때문에 캐시/업데이트 영향을 배제하지 못하며 원인으로 확정하지 않습니다. 추가 원인증명 호출 없이 운영상 일봉 upperbound Oct8 + exactlabel검증을 사용하도록 계획했습니다. 평가 날짜는 Oct7까지 고정합니다.

새 일봉 close는 공급자가 설명하는 daily session-close 필드이며 실제 날짜 라벨을 공식 일정16:00ET에 매핑할 수 있습니다. 이 범위의 source-reported sessionclose 후보로는 적격입니다. 원본에는16:00 epoch가 없으므로 날짜 라벨·calendar16:00 mapping은 파생 근거입니다. 공식 auction·주최피드 일치·adjustnone 실제반영은 별도 미인증입니다. status는 unverified를 유지합니다. 이전 EOD 두 후보는 epoch 의미unknown 및 날짜 충돌 이슈 때문에 여전히 평가사용false로 격리합니다. 새 일봉과 수치가 같은 것은 epoch 의미의 증명이 아닙니다.

실제 `main()`을 mocked TTY·getpass·input으로 실행: `ㄴSEND`,`SENDㄴ`,`send`,빈문자열,`S END` 모두 취소하며 opener도 생성하지 않습니다. `SEND`와 앞뒤공백의 ` SEND `만 `.strip()==SEND`로 승인분기에 도달합니다. 승인 mock은 opener 생성 직전 sentinel로 중단하여 요청0건입니다. 실제 키/입력 이력을 읽지 않았습니다. 붙여넣은 `ㄴSEND` 표시의 원인은unknown이며 현재 스크립트가 이를 허용하는 버그는 발견하지 않았고 코드변경도 하지 않았습니다.

## 실제 확보 상태와 스키마

기존 Yahoo baseline 및 모든 saved user-run 파일은 보존했습니다. `manifest.json.current_acquisition`과 `source_metadata/current_acquisition_snapshot.json`이 최신 실제 확보 상태입니다. manifest의 기존 `counts`는 명시적으로 legacy Yahoo baseline snapshot 범위입니다. 기존 `validate_independent.py`는 해당 baseline을 검증하며 최신 실제 상태의 별도 검증은 `validation/current_acquisition_result.json`입니다.

최신 파일:
- `evaluation_future_pricestore/current_source_executionpanel.jsonl`:3150칸, observed exact OPEN21/unverified21, missing3129, success0.
- `evaluation_future_pricestore/current_source_sessionclosepanel.jsonl`:450칸, source daily close2/unverified2, missing448, success0.
- `inputstore/twelvedata_current/minute_ohlcv.jsonl`:1560 실제 분봉(Sep16/17,Oct6/7 AAPL).
- `inputstore/twelvedata_current/daily_ohlcv.jsonl`:2 distinct 실제 일봉(Oct6/7 AAPL). A/B 동일봉은 중복확보 출처로 보존하고 가격 행은 하나.
- `inputstore/twelvedata_current/asofmanifest.jsonl`:3150symbol-rounds; last30완료분봉 후보 완비21records/총630references. daily는 cutoff에 앞선 세션만 포함.

현재 스키마는 원본 문자열 가격, source response+row index, 원본 datetime, observed source semantics와 derived ET/UTC/calendar mapping을 구분합니다. 결측은 null이며 다른시각 대체0. 입력은 published_at/당시received_at/safeearliest null, available_at_verified=false, availability evidence unknown입니다. 현재 수집 수신시각은 별도 기록합니다. 실제 당시 가용 인증0, 모델입력ready=false. 미래평가가격 저장소는 input asof에서 사용금지입니다.

최초60일 warmup1800칸은 아직0확보. 29종목·평가12세션이 미확보. 주최피드·공식auction 일치0. 전체 수집은 실행하지 않았습니다.

## 다음 단계 계획

`next_collection_plan_after_daily_diagnostic.json`: 제안하는 최소 추가 표본은 MSFT1min Sep16 09:30~Sep17 15:59(780분)과 MSFT1day Jun23~endOct8(완료날짜75개) 두 호출입니다. 이는 두번째종목과 전체warmup span을 검증할 제안이며 실행stage/권한확인은 별도 준비 후 수행합니다. 이 표본도30종목 접근을 인증하지 않습니다.

전체계획은 종목당1min 두chunk(Sep16 09:30~Sep25 15:59,Sep28 09:30~Oct7 15:59), 1day Jun23~endOct8 한request로90호출입니다. 일봉은 완료라벨Jun23~Oct7만 target(75일×30=2250)이며Oct8라벨이 있으면 제외·원본보존합니다. 초기warmup60일=1800, asofdailyunionJun23~Oct6=74일=2220입니다. `collect`는 여전히 키입력전에 차단됩니다. 체결gate는exactsymbol+minuteOPEN, 종가gate는date-only daily.close+source정의+calendar mapping으로 구분하고 EOD격리를 해제하지 않습니다.
