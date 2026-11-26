# Bulk 수집 결과 스키마 — v3

모든 파일은 새 `twelvedata_user_runs/<UTC>_collect/` 안에 저장합니다. 과거 실행·기존 연구와 합치지 않습니다.

- `*.body`/`*.metadata.json`: 실제 응답, 정확한 요청, 원본 source 시각·문자열, 현재 수신시각, body SHA256. 메타데이터에는 인증 헤더가 없습니다.
- `raw_integrity_manifest.json`: 원본/요청 메타데이터/계획의 로컬 SHA256. 공급자 전자서명은 아닙니다.
- `raw_validation_result.json`: 각 응답의 symbol/interval/timezone/정확한 시간·날짜 범위/OHLCV/중복/결측 검사. HTTP200과 semantic성공을 구분합니다.
- `request_status.jsonl`, `errors.jsonl`:90예정 요청 각각 success/partial_missing/missing/invalid_or_error, 범위 완전성, 오류·결측 라벨. 중단 시 미시도 요청도 missing으로 기록합니다.
- `inputstore/minute_ohlcv.jsonl`, `daily_ohlcv.jsonl`: 검증된 실제 입력 후보 OHLCV. source 문자열/row index/meta 보존. 일봉은 date-only 라벨이며 bar_start ET/UTC=null, bar_end는 calendar mapping derived입니다. Oct8 등 완료목표 밖 일봉은 excluded_rows에 기록하고 원본 보존합니다.
- `inputstore/asofmanifest.jsonl`:3150symbol-rounds, exact last30 completedminute target 및60완료일 target, 확보/결측 개수. `bar_end<cutoff`만 사용하는 구조 검사이며, original published_at/received_at 및 safe_earliest_cutoff는 unknown/null, actual_available_at_verified=false, verifiedeligible0입니다. 현재 수집시각은 과거 당시 수신시각이 아닙니다.
- `evaluation_future_pricestore/exactexecutionpanel.jsonl`:3150칸. source_validation_status success/missing, exact_symbol_minute_match, source_symbol_timezone_OHLCV_verified, source_range_complete, source_request_hash_verified, source_original_OPEN_string, source_row_index, source_exact_minute_OPEN_eligible를 분리합니다. 숫자 price_open_1m과 원본 문자열을 함께 보존합니다. organizer_feed_match=unknown/verified=false, auction_verified=false는 별도 필드입니다.
- `evaluation_future_pricestore/sessionclosepanel.jsonl`:450칸. 공식 calendar closeET/UTC, 원본 date-only 라벨 및 close 문자열, source_sessionclose_eligible, sessiondate mapping, raw/source/rangeflags를 분리합니다. 공급자 daily close정의를 매핑하며 official_close_verified/primaryauction/organizerfeed는 false/unknown입니다. 마지막 분봉 또는16:00bar로 대체하지 않습니다.
- `evaluation_future_pricestore/quarantined_EOD_candidates.jsonl`: bulk는 EOD를 요청하지 않으므로 빈 목록입니다. 과거 두 EOD 응답은 원래 실행 폴더에 보존·격리하며 사용하지 않습니다. EOD epoch 의미unknown을 일봉 성공으로 해제하지 않습니다.
- `missing_report.csv`: 정확한 미래 체결칸/종가칸의 missing 목록. 원인 및 정확한 target을 기록합니다.
- `normalization_summary.json`, `bulk_manifest.json`, `stage_result.json`: source_status_counts success/missing와 source/request완전성, all30symbol_access_observed/full_scope를 구분합니다. source_collection_complete가true여도 competition_evaluation_certified=false이며 주최피드/공식auction/당시가용성 인증이 아닙니다. collection_complete=false는 이 포괄적 인증의 미완료를 뜻합니다.
- `delivery_SHA256.json`: 실행 종료 후 모든 결과파일의 SHA256. 자신과 bytecode만 제외합니다. 로컬 일관성 증거입니다.

`status=success`는 공급자 응답/정확한 source cell검증 성공이라는 범위입니다. 공식·주최피드 일치unknown 또는 당시가용unknown을 source성공과 섞어 모두unverified로 합치지 않습니다. 없는 가격은 null/missing이고 가격대체는0입니다. OHLCV양의 유한값/관계, volume정수 비음수, 종목/시각/날짜 오류·중복이 있으면 해당 요청의 자료를 정규화에서 제외하며 원본을 남깁니다. **결측만 있는 부분 응답**은 기존 실제·정확·유효 행을 보존하고 source_range_complete=false로 표시합니다. 결측을 보간/이웃시각/기존 데이터로 보완하지 않습니다. 마지막30분이 결측이어도 더 오래된 봉으로 대체하지 않습니다.

HTTP/API 인증·quota 오류, 불명확403, 연결/리다이렉트/서버오류는 안전중단합니다. API400/404 및 명확한 종목/plan entitlement오류는 해당요청 실패로 기록하고 잔여요청을 진행합니다. APIkey/auth/quota 키워드는 plan문구보다 우선하여 중단합니다. semantic범위/자료오류도 원본·ledger보존 후 계속합니다. 재시도0, 8.5초간격, 계정/유료경로 우회0입니다.
