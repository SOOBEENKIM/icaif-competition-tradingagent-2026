# 격리 모델 adapter 제안

입력 봉인 식별자: `a3970bbf5d8ca9b4ba1156316fd3d616edc3c94c817f5afaae1c9af209e4e6f8` (사용자 제공값이며 재산출했다고 주장하지 않음).
산출물은 명세 및 Python Protocol이며 실행 가능한 모델 구현이나 승격 모델이 아니다. 다운로드, 모델 load/fit/추론, 테스트, 백테스트를 수행하지 않았다. 외부 원문·설치 API도 확인하지 않았다. dependency execution.json의 결과를 선행 보고로 사용했으며 해당 보고가 언급한 clock.py/daily.py/evidence.txt는 이 입력에 없어 직접 검증하지 않았다.

## 변경하지 않는 계약

- 호스트 clock가 확정한 cutoff를 그대로 받는다. 선행 계약의 R1 ET 09:09 및 R2~7 실행 6분 전을 adapter에서 계산·교정하지 않는다. 09:29 검증 경로와의 충돌은 통합 전 해결 대상이다.
- 정확히 30종목, 완료 140시간봉, 기존 open/close 채널과 기존 horizon 매핑을 유지한다. 모든 봉은 completed_at 및 available_at ≤ cutoff여야 한다. 계좌·실행가격·미래 관측은 adapter 입력에 넣지 않는다.
- 라벨은 현재 실제 R1 실행 open → 다음 실제 거래일 R1 open, 평가 블록 최종일만 해당일 최종 close다. 라벨 시각과 정보 가용 시각을 구분한다. 미래 실행가격은 목표 정의 및 사후 평가용이며 실제 관측값을 입력하지 않는다.
- folds: 2021~2022-09 train, 2022Q4 inner-validation, 2023H1 calibration, 2023H2 diagnostic. 라벨 실현 구간 경계 purge를 유지한다. 2024/2025는 이미 본 재사용 평가 구간이며 튜닝에 사용하지 않는다.
- 기존 시간봉 NAV 격자·초기 자본·네 지표(순누적수익/Sharpe/MDD/평균회전율), raw IC/MAE, 선택−시장, 노출/현금, 회전/비용 분리 보고를 유지한다. 실제 거래명목액 비용 0.001 및 기존 portfolio 제약은 adapter 밖에서 그대로 적용한다. 수동 거래비중은 생성하지 않는다.

## 검증 가능한 인터페이스

`adapter_contract.py`의 immutable record와 단일 origin API를 모든 후보가 구현하는 명세다. adapter 생성은 향후 구현에서도 fit/download를 암묵적으로 수행하면 안 된다. 사전 공급된 revision과 capability manifest가 없으면 준비 실패로 반환해야 한다.

| 항목 | 요구 조건 | 거부/미지원 처리 |
|---|---|---|
| ticker | 입력·원시 task·출력 모두 동일한 명시적 순서; 30개 고유 ticker | 누락/중복/순서 불일치 거부; 자동 축소·교체 금지 |
| context | ticker별 140개 유효 양수 가격, 시간 증가, 완료/가용 시각 cutoff 이하 | 결측·stale·조정 불명확을 감사 기록; 사전 규칙 없이 보간 금지 |
| horizon | first_forecast_time, prediction_length, start/end의 시각·field·0-based offset을 거래 캘린더 매핑으로 명시 | offset 범위 초과, endpoint 매핑 불명확 거부; 최종 close와 다음 R1 open 혼용 금지 |
| 출력 | ticker 순서·단위·shape·유한값·원시 출력/endpoint digest 보존 | NaN/잘못된 shape 실패; 0점수로 성공 위장 금지 |
| capability | 중심값/보정 평균/공동표본을 각각 supported/unsupported/unverified로 명시 | 없는 출력은 None; 평균 또는 joint라는 이름으로 대체 금지 |

## Chronos 동일 cutoff 그룹

최초 후보 설정은 Chronos2small, context_length=140, 기존 open/close 및 endpoint별 horizon, cross_learning=True다. False를 비교 기준으로 유지하며 이 제안에서 비교 실행하지 않는다.

1. 요청을 cutoff뿐 아니라 origin_id, 캘린더, endpoint_kind, first_forecast_time, prediction_length, start/end 매핑으로 분리한다. cutoff가 같아도 다른 예측 과제는 한 호출에 합치지 않는다.
2. 한 origin의 30종목을 정해진 ticker 순서로 각각 `[2,140]` open/close task로 구성한다. 서로 다른 origin은 절대 같은 predict 호출에 넣지 않는다. 모든 입력의 가용성 검사를 먼저 완료한다.
3. 전체 30 tasks를 한 정보공유 집합으로 예측하도록 API 호출을 명시한다. batch_size=30은 설치 API가 task 단위 batch를 뜻한다고 확인된 경우에만 사용할 제안값이다. 실제 task 단위/내부 chunking/공유 범위 확인이 선행 조건이며, 확인 없이 고정 숫자를 실행 계약으로 간주하지 않는다.
4. 설치 버전·immutable checkpoint revision·cross_learning 의미·batch에 따른 공유 범위를 확인해야 한다. 메모리 부족으로 집합을 나누거나 False로 자동 전환하지 않는다. 실패를 기록하고 설정 변경은 별도 사전등록한다.
5. 기존 코드의 `[target_channels,quantiles,horizon]` per-task 출력과 quantile=0.5 위치는 코드의 가정이다. 공식 설치 API 확인 전 미검증이다. 각 ticker의 start는 open, end는 endpoint.field를 사용하고 양수 유한값을 요구한다.
6. center = `median_price_end / median_price_start - 1`. 이것은 center score이며 기대수익도 수익률 중앙값도 아니다. cross_learning이 종목 간 정보를 공유해도 공동 확률표본을 제공한다는 뜻은 아니다.

기존 `old_adapters.py`는 여러 origin×30 tasks를 모으고 최대 prediction_length와 batch_size=120, cross_learning=False를 사용한다. 이 구조에 True만 대입하는 변경은 금지한다. 한 origin API로 분리하여 origin별 horizon을 유지한다.

## 출력 의미

- `center_score`: 가격 중앙값 비율 또는 후보 고유 중심 통계. center_definition을 반드시 기록한다. 단위가 수익률이어도 기대값으로 명명하지 않는다.
- `calibrated_expected_return`: 고정 2023H1 및 경계 purge를 준수해 사전 확정한 변환의 추정 평균만 별도 반환한다. 보정 artifact·방법·라벨 계약 해시가 없으면 None이다. 이번 제안은 보정 학습을 수행하지 않는다.
- `joint_return_samples`: 동일 draw의 시작/종료 가격을 짝지어 `end/start−1`을 계산하거나 직접 30차원 수익 draw를 제공한다. sample 행 안의 종목 간 의존 구조와 가격 endpoint 간 의존 구조가 확인되어야 한다. 주변 분위수 비율, 독립 marginal sample의 임의 정렬은 공동수익분포로 반환하지 않는다. sample 평균도 별도 estimator 정의 없이는 calibrated_mean으로 바꾸지 않는다.

## 캐시 계약

canonical JSON(고정 키 정렬, UTF-8, 금지 NaN, 숫자/시각 표현 버전 명시)의 SHA-256으로 key를 만든다. identity 전체 + request 전체 digest + endpoint/clock/fold/label 계약 digest + 출력 semantics 버전 + calibration artifact digest 또는 명시적 null을 포함한다. 입력 해시는 가격뿐 아니라 ticker 순서, 봉 시각, 완료/가용 시각, 조정/결측 metadata를 포함한다. config에는 cross_learning, batch 정책, context, quantile/sample 설정, 전처리 및 seed가 포함된다.

공동 Chronos 캐시는 ticker별로 재활용하지 않고 30종목 그룹 단위다. 한 종목 입력이나 순서가 바뀌면 전체 그룹 key가 바뀐다. False/True·revision·API·device/dtype·horizon·최종 close 과제는 별도 key다. raw forecast와 의미 변환 캐시를 분리할 경우 변환 key는 raw digest와 보정 artifact를 참조한다.

완료 manifest, 원시/변환 출력 digest, key 일치를 확인한 완전 캐시만 읽는다. partial/실패 파일은 성공 캐시가 아니다. 완료 캐시 재실행은 금지하며 miss는 향후 승인된 origin 호출 예산으로 계산한다. batch가 30종목이어도 origin 호출 계수와 task 수를 각각 기록한다. 이번에는 캐시를 생성하거나 읽어 예측을 실행하지 않는다.

## 다른 후보의 동일 인터페이스와 미확인 목록

| 후보 / 최초 설정 | 공통 계약으로 매핑 | 호환성 미확인 및 보류 조건 |
|---|---|---|
| Moirai2small zero-shot | 동일 140봉 가격 → endpoint 가격 출력; center_definition 명시 | 정확 checkpoint/uni2ts 버전, 2채널·140 지원, padding/mask, scaling 역변환·단위·shape·horizon, 종목 간 공유와 endpoint/sample 의존성, 이용조건·사전학습 중복. joint 미확인 시 None |
| TimesFM3 zero-shot, fine-tune 없음 | 동일 origin/채널/endpoint; 지원된 중심값만 반환 | v3 실재 revision·MLX 실행 경로, 다변량 채널/공유 범위, 140봉·horizon·quantile API, scaling, 가중치 non-commercial/non-production 조건. 자료 주장만 있고 공식 확인 없음 |
| TimesFM2.5-200M 지정 대체 | v3 이용조건/API 불명확 시 별도 revision·config로 같은 계약 적용 | 대체판 라이선스, 단변량/다변량 매핑, 최소 context·padding, 출력 의미. v3와 결과·캐시 혼용 금지; 자동 실행 전환 금지 |
| Diffolio 축소 prototype | price-only 조건 → `[sample,30]` 다음 보유 simple return; center는 정의 확정 전 None | 원문 손실식·상관 regularizer 계수·공식 코드·조건정보·샘플러, ticker 좌표·단위·훈련 purge·최종 close 별도 목표 지원. 12산업 원 논문의 정확 재현이나 우위 주장 금지 |

Diffolio 제안 설정은 hidden64/heads4/blocks2/lr1e-4/batch32/steps100/DDIM20/samples64/seed20261004, 최대3000 updates/60분이다. 손실 계수는 원문 확인 후 실행 전 등록 대상이다. 기존 D4 가격 재구성 추가학습과 직접 공동수익 목표를 구분한다. 선행 방법론 보고의 성과 수치는 원장 부재로 재검증하지 않았고 신규 성과 근거로 사용하지 않는다.

## 향후 정적·mock 검증 수용 기준 (미실행)

| 사례 | 기대 결과 |
|---|---|
| 서로 다른 cutoff/origin 요청 2개 | 공유 호출 2개로 분리; 한 batch에 합치지 않음 |
| 동일 cutoff, 최종 close/다음 R1 open 혼합 | 서로 다른 과제/key로 분리 |
| 완료 또는 available_at가 cutoff를 1초 초과 | 요청 거부 |
| 종목 중복·29개·출력 ticker 순서 불일치 | 거부; 순서 매핑 오류 숨기지 않음 |
| 미래 관측 삭제/극단값 변경 | cutoff 이전 request digest·결과·key 불변 (전체 호스트 경로 검증은 통합 후 필요) |
| endpoint offset 0 및 length−1, length | 앞 두 개 허용, 마지막 거부; 휴장·조기폐장 매핑 별도 확인 |
| 공동 그룹의 한 종목 값·revision·seed·batch 정책 변경 | 캐시 key 변경 |
| start 가격 0/NaN 또는 marginal quantile만 제공 | 잘못된 center 거부; joint output None |
| 보정 artifact 없음/다른 fold 사용 | calibrated_mean None 또는 계약 위반 거부 |
| 원시 IC 상수 점수 | 미정의로 기록; 성과를 0으로 인증하지 않음 |

이 표는 미래 검토자가 구현을 검증하기 위한 명세이며 통과 결과가 아니다. 통합 전에 clock 충돌, 실제 봉 가용성·조정, immutable checkpoint/API, 모델별 출력 의미와 라이선스가 해결되어야 한다. 승인·실험 사전등록 없이 실행하거나 승격하지 않는다.
