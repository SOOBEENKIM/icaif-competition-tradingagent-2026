# 무호출 fixture 명세 — 미실행

JSON schema만으로 유한성, 합계, 자산 ID 순서, freshness, duplicate JSON keys를 보장하지 못하므로 아래 semantic validator가 필수다. fixture는 합성 데이터 및 raw 응답 문자열만 사용한다. 기존 mock_agent.py, provider, 모델, portfolio replay, fit, market data를 실행/로드하지 않는다. 아래 수치는 parser 산술 예시이며 실제 거래 비중 지시가 아니다.

## 입력과 내부 envelope

agent envelope 필수 필드: schema_version, decision_id, phase, round_id, round_number, opens_at, deadline, cutoff, decision_at, symbol_order_digest, input_digest, model_revision, config_digest, horizon_id, seed, clock_policy_digest, numeric_policy_digest, portfolio_policy_digest, cost_policy_digest; bars[30][140]의 completed_at/available_at; account의 asof/available_at/cash/shares[30]; cutoff_known_prices[30] 및 각 available_at; adapter output의 kind/units/cache_key/validation; validated numeric_mode와 base_weights[30]. 불필요한 필드는 거절하며 prices는 양의 유한 수, cash/shares는 음수가 아닌 유한 수다. envelope는 LLM으로 전달하지 않는다.

LLM view는 risk-input.schema.json만 사용한다. asset_id 순서는 정확히 S00~S29이고 유일하다. base_weight 합=base_gross_exposure, current_weight 합≤1을 semantic 검사한다. 위험 특징은 고정된 숫자 정책에서 cutoff까지의 자료로만 계산한다. return_volatility/portfolio_volatility는 비연율화된 동일 horizon의 소수 수익률 표준편차, model_uncertainty는 같은 horizon 소수 수익률 단위의 승인된 uncertainty 통계이며 estimator/window/정의는 risk_policy_digest에 묶는다. joint samples 등이 없는데 uncertainty를 임의 0으로 채우지 않는다. 상관의 미정의·상수 series, estimator 부재, 정의 불일치는 invalid input으로 HOLD다. schema의 예시는 통계량을 계산하는 구현을 제공하지 않는다.

## 예상 결과 표

| ID | 합성 변경/입력 | 예상 |
|---|---|---|
| P01 | raw `{"risk_mode":"normal","reason_codes":["BASELINE"]}` | valid; numeric cap을 넘지 않음 |
| P02 | cautious/defensive 각각 및 reason 순서 반전 | cap 0.5/0.25; 이유 정렬 후 동일 decision |
| P03 | duplicate risk_mode key 또는 duplicate nested key | parser reject; 검증 숫자 fallback |
| P04 | fence, 설명 접두사, 두 JSON object, trailing 문자 | reject; fallback |
| P05 | unknown `weights`/`cap`/`explanation`, 누락 key | reject; fallback |
| P06 | mode `NORMAL`, null, boolean, reason 중복/빈 배열/미허용 값 | reject; fallback |
| P07 | NaN, Infinity, 잘못된 UTF-8, 4097 bytes | reject; fallback; 4096 bytes 유효 JSON은 허용 |
| P08 | timeout 30초, provider 오류, 빈 응답, LLM off | 각각 상태 로그; retry 0; 검증 숫자 mode 사용 |
| C01 | numeric defensive + LLM normal, base 합 0.8 | effective cap 0.25; factor 0.3125 |
| C02 | numeric normal + LLM cautious, base 합 0.4 | factor 1; 불필요한 50% 축소 없음 |
| C03 | numeric cautious + LLM defensive, base 합 0.8 | cap 0.25; LLM 증액 불가 |
| C04 | 합성 base S00=0.3,S01=0.3,S02=0.2, 나머지 0; cap 0.25 | 결과 0.09375,0.09375,0.0625; 합 0.25 |
| C05 | 합 1 초과, per-stock 0.3 초과, 음수/비유한/string/bool, 길이 29 | HOLD INVALID_BASE_PORTFOLIO; clip 없음 |
| C06 | 반복 소수 축소 | 소수 12자리 내림; 합≤cap, 각≤0.3; 잔여분 증액 없음 |
| C07 | numeric fallback 미검증 또는 policy digest 없음 | HOLD UNVALIDATED_NUMERIC_POLICY |
| A01 | fresh R1 base 30개 zero, 게이트 허용 | TARGET_WEIGHTS all-zero; 현금 전환 의도 |
| A02 | HOLD action에 weights 포함 또는 TARGET에 weights 없음 | action schema reject |
| A03 | stale 시장/계좌, 미래 available_at/asof, 봉 완료 이후 cutoff 위반 | HOLD; LLM 요청 없음 |
| A04 | 봉 139개, 자산 순서/중복 오류, expected latest 봉 누락 | HOLD; LLM 요청 없음 |
| A05 | R2~7 | HOLD NON_R1, 미제출; 모니터링 계속 |
| A06 | cost gate 거절 또는 adapter 오류 | HOLD COST_GATE / MODEL_ERROR |
| A07 | opens_at 이전 / deadline 동일 또는 이후 | HOLD OUTSIDE_WINDOW |
| A08 | consumed round, restart의 동일 round, receipt 불명확 | 재전송 없음; DUPLICATE_OR_CONSUMED / RECONCILIATION_PENDING |
| I01 | cutoff 이후 미래 실행가격을 삭제/극단값 변경 | envelope/LLM view/action 동일; 미래 가격 입력 거절 |
| I02 | reason 순서/JSON whitespace 변경 | semantic 결과 동일; raw digest만 다를 수 있음 |
| I03 | 같은 canonical input/policy/raw status 반복 | 같은 action/weight; wall-clock·log ID는 비교 제외 |
| I04 | HOLD와 all-zero TARGET 해석 | HOLD는 주문 의도 없음; TARGET은 매도 의도이며 둘을 합치지 않음 |

fixture의 numeric policy는 기대 mode를 제공하는 검증된 stub로만 표현한다. 실제 위험 임계값을 학습하거나 튜닝하지 않는다. 비용 gate도 허용/거절 stub로 표현한다. 통과 여부는 기록하지 않았다. 향후 별도 허용된 offline 검증에서 각 사례의 input digest, expected/actual, parser status를 남길 수 있다. 이 제안 자체는 fixture 명세 작성에 한정된다.
