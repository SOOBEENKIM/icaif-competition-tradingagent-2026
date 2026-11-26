# 거래 agent 및 제한 LLM risk-mode 제안

상태: 실행·통합·승격 전 제안. 입력 식별자: `04a0ef6bcb2489259080975a77dda01a84973814a5d08692ffbf816fbdb59c55` (사용자 제공 immutable digest; 별도 재계산 인증 아님).

## 범위와 보존 계약

`inputs/packet.txt`, `inputs/mock_agent.py`, `inputs/dependencies/contract_audit/execution.json`을 자료로 정적 열람했다. mock의 PASS 문자열은 실행 증거가 아니다. dependency 보고서는 계약 근거이며 여기에 없는 clock.py/daily.py 원본을 열람했다고 주장하지 않는다. API, submit, fit, 예측, backtest, 계좌 생성, 실험, 외부 검색을 수행하지 않았다. provider SDK나 live-project 모듈을 import하지 않는다.

30종목 순서, 완료 시간봉 140개, 기존 horizon·가격필드·일별 R1 실행을 보존한다. R1 cutoff는 ET 09:09, R2~7은 실행 6분 전이며 실제 거래일/휴장/조기폐장 schedule을 읽는 계약이다. 이 제안은 schedule을 생성하거나 변경하지 않는다. 시간대가 있는 시각을 UTC instant로 비교하고 ET/KST는 로그 표시에만 사용한다. 각 봉의 완료시각과 available_at, 계좌 asof와 available_at은 cutoff 이하여야 한다. 최신성은 승인된 clock의 expected_latest_completed_bar 및 account freshness 정책으로 판단한다. 임의 TTL을 도입하지 않는다. 검증 정책/필수 시각 부재도 HOLD로 처리한다. 미래 실행가격은 결정 입력에서 제외하고 사후 체결/NAV에만 사용한다. old ET barstart+60min은 확인 전 개발 가정이다.

라벨은 R1 실제 open→다음 실제 거래일 R1 open, 블록 최종일은 당일 최종 close로 구분한다. 신규 학습 계약 2021~2022Sep / 2022Q4 내부 검증 / 2023H1 보정 / 2023H2 진단 및 label endpoint 경계 purge를 유지한다. 2024/2025는 이미 본 구간이다. 순누적수익·Sharpe·MDD·평균회전율의 공통 NAV 격자와 연율화, raw IC/MAE, 선택−시장, 노출·현금, 비용 분리를 변경하지 않는다. 비용은 실제 거래명목액×0.001이며 결정 시 비용 추정과 사후 실제 비용을 별도 기록한다. holdout/stress 기반 수정 및 수동 거래 비중은 금지한다.

## 흐름과 책임

1. model adapter는 `center_score`, `calibrated_expected_return`, `joint_return_samples` 의미와 revision/config/input/asof/horizon/seed cache key를 명시한다. 가격 중앙값 비율을 기대수익으로, 주변 분위수 비율을 수익률 분위수로 바꾸지 않는다. adapter 오류·누락은 HOLD다.
2. 위험 특징과 base portfolio는 기존 승인 숫자 정책에서 생성한다. 종목 식별자는 S00~S29로 익명화한다. 뉴스·브라우저·자유문·자격증명·미래 가격은 LLM 입력에 없다.
3. 숫자 risk rule은 `normal/cautious/defensive`와 검증 상태, 고정 정책 digest를 반환한다. 임계값은 여기서 발명하지 않는다. 검증된 기존 rule/portfolio/clock 계약이 없으면 HOLD이며 LLM이 이를 보완할 수 없다.
4. 선택적 LLM은 schema의 risk_mode와 고정 reason_codes만 제안한다. 공식 허용 후보 GPT5mini의 실제 model ID/provider 지원은 미확인이다. 향후 별도 승인된 adapter가 raw UTF-8 응답 또는 실패 상태를 반환해야 한다. 특정 SDK, JSON-mode 인자, reasoning 인자 등의 지원을 가정하지 않는다. timeout 30초, retry 0; 본 제안에는 transport가 없다.
5. 숫자와 LLM cap 중 작은 값으로 base portfolio를 제한한 후 기존 비용 게이트·payload 검증을 통과한 결정만 TARGET 후보가 된다. 어느 단계의 계약 위반도 HOLD다. 제출 기능은 이 제안에 없다.

## 결정적 parser/cap/fallback 명세

다음은 구현용 의사코드이며 실행된 코드가 아니다.

- 먼저 clock, schedule, account, adapter 및 숫자 정책의 검증 상태를 검사한다. stale/누락/미래시각/순서 불일치/비유한 값이면 `HOLD_SHARES`, LLM 호출 요청도 만들지 않는다.
- raw 응답은 UTF-8 byte 길이 ≤4096, 전체 문자열이 하나의 JSON object여야 한다. 앞뒤 JSON whitespace만 허용한다. markdown fence, prose, 중복 key(모든 깊이), trailing content, NaN/Infinity, unknown key, coercion은 거절한다. schema `risk-output.schema.json`으로 검사한다. reason_codes는 비어 있지 않은 중복 없는 집합이고 감사 로그에는 고정 enum 순서로 정렬한다. 응답에서 cap/weight를 읽지 않는다.
- 고정 표: normal=1, cautious=0.5, defensive=0.25. `numeric_cap=table[validated_numeric_mode]`. 유효 LLM이면 `effective_cap=min(numeric_cap,table[llm_mode])`; LLM off/timeout/invalid/provider_error이면 `effective_cap=numeric_cap`와 명시적 fallback reason을 기록한다. 숫자 fallback 검증 불가이면 HOLD다. LLM 실패만으로 전량 매도하지 않는다.
- base weight 30개는 bool/string/null을 거절하고 유한 JSON number, 각각 0≤w≤0.3, 합≤1을 요구한다. 잘못된 base를 clip/normalize해 숨기지 않고 HOLD한다. 합 S=0이면 그대로 전량 현금 TARGET 후보; S>0이면 factor=min(1,effective_cap/S), 각 w에 factor를 곱한다. 이는 cap이 바인딩할 때만 비례 축소하며 선택/배분 정책을 새로 만들지 않는다. LLM은 숫자-only 비교군의 비중을 늘리지 못한다.
- 합/곱은 decimal exact arithmetic으로 계산하고 전송 precision은 종목별 소수 12자리 내림으로 고정한다. 마지막 종목에 잔여분을 추가하지 않는다. implicit cash=1−sum(w). 내림 후 각 한도와 총합을 다시 검사한다. 이 precision은 proposal 내부 규약이며 실제 kit 요구와 대조 전 통합 불가다.
- 축소 후 알려진 cutoff 가격·보유 주식으로 기존 비용 게이트를 재평가한다. 게이트 거절은 HOLD다. 허용된 TARGET도 실제 kit schema/schedule 검증 전에는 제출 가능하다고 표시하지 않는다. fee-inclusive 실제 체결은 기존 검증된 executor의 책임이며 새 rebalance를 정의하지 않는다.

## HOLD와 TARGET의 구분 및 로그

`action.schema.json`은 내부 action 계약이다. HOLD에는 weights가 존재하지 않으며 주식 수와 현금을 유지하고 의도적으로 미제출한다. 보유비중은 가격에 따라 변할 수 있다. TARGET은 30개 명시적 비중이며 all-zero는 전량 현금으로의 리밸런싱 의도이고 매도 비용이 발생할 수 있다. HOLD를 zero TARGET으로 인코딩하지 않는다. R2~7은 모니터링만 계속하고 HOLD(reason=NON_R1)다. R1에도 데이터/모델 오류, 비용 게이트, 마감 이후, 중복/이미 consumed이면 HOLD다.

로그는 decision_id, phase/round_id, cutoff/decision_at, source/available/account 시각, input/model/config/policy/schema digest, base/effective exposure, numeric/LLM mode, raw response digest(응답이 있을 때), parser/fallback status, action/reason, 비용 추정, 검증 상태를 기록한다. action log와 실제 체결·receipt·NAV 로그는 구분한다. proposal에는 실제 receipt를 만들지 않는다. 향후 단일 writer가 round_id와 attempt intent를 내구 저장하며 restart 시 중복을 억제한다. 마감은 opens_at≤now<deadline, equal deadline은 거절한다. invalid 첫 in-window 제출은 consumed일 수 있으므로 retry하지 않는다. 불명확한 receipt는 재전송하지 않고 reconciliation 대기한다.

## 통합 전 확인 사항

실제 kit payload 필드·종목 매핑·schedule·clock freshness·수치 정책 digest·비용 게이트·체결 계약, provider/model 지원과 크레딧은 확인되지 않았다. 내부 schema는 공식 제출 schema 인증이 아니다. 별도 사전등록/권한 없이는 어떤 호출도 활성화하지 않는다. 비교 제안은 숫자-only, 숫자 risk rule, LLM+분산 core, hybrid, LLM 제거 대조이며 동일 base·clock·비용·fold를 고정한다. 처음 최대 80 실제 LLM 호출을 포함한 전체 Guard 예산/기존 cache 재실행 금지는 그대로 적용하되 이 작업의 호출·실험 수는 0이다. 효과나 학습 성과를 주장하지 않는다.
