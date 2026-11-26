# ICAIF2026 diffusion·저회전 PPO 비교 연구

**판정: 비교 완료, 채택 후보 없음.** 최종 독립 검수 판정은 아래 상태 항목으로 별도 기록한다. STABLE 차용 OHLCV joint diffusion D0를 두 seed에서 실제 학습했고, 고정 2024 연간·4개 창과 동결 2025 연간을 가상 계좌로 비교했다. 모델 구현·실행 완료를 성과 채택과 구분한다.

2024 두 seed 평균 연간 비용 후 수익률은 D0 **13.3548%**, B1 **24.7690%**, I1 **22.1856%**다. 8개 단기 창 평균 OverallRankScore는 D0 **3.4375**, B1 **2.84375**, I1 **2.9375**로 낮을수록 좋은 순위에서도 미달했다. rank gate=false, 비용 후 수익 gate=false, diffusion 추가 효과=false다. D1은 구체적 기능·학습 오류 근거가 없어 실행하지 않았고, 앙상블은 사전 조건이 충족되지 않아 실행하지 않았다.

2025는 이미 관찰된 자료의 **동결 후속 확인**이며 새로운 holdout이 아니다. 2024 기준 미달이어도 기능적으로 유효한 D0를 두 seed 모두 평가했다. D0 수익은 **−6.1864% / +18.4571%**로 seed 차이가 크다. 2025 결과 이후 재학습·sampling/배분기 변경·유리한 seed 선택은 하지 않았다. 이 구성의 실사용을 추천하지 않는다.


## 실행 권한·시각·범위

| 항목 | 기록 |
| --- | --- |
| 지시문 SHA256 | 03adcb27003403f99a628a7c772dca6e0d0cb8479d1c622b0bc7ef2106b7839f |
| 요청 수신 UTC | 2026-10-04T12:12:00+00:00 |
| 독립 연구 폴더 실제 생성 UTC | 2026-10-04T12:15:45.101144+00:00 |
| 계약 종료 상한 UTC | 2026-10-04T22:12:00+00:00 |
| 비교·초기 검산 완료 UTC | 2026-10-04T12:39:57.080846+00:00 |
| 실제 최종 완료 UTC | 2026-10-04T13:00:21.907530+00:00 |
| 최종 독립 검수 | APPROVED |
| 권한 거절 | 없음 |

지시문 전문은 같은 연구 폴더의 `ICAIF2026_Dot_diffusion_비교실행지시문_20261004.txt`와 `parent_instruction_handoff.json`에 보존했다. 준비 시간을 포함해 수신 12:12 UTC 기준 22:12 UTC 종료 상한을 유지했다. 이전 연구 예산을 합치거나 cycle27·완료된 V5/PPO 연구를 재실행하지 않았다. 등록·실제 제출·이메일·유료 API/GPU·새 외부 금융 데이터·Qwen 호출은 모두 0이다. 기존 Qwen 연결 코드는 보존했다.

## 환경·원본·캐시

| 항목 | 값 |
| --- | --- |
| OS | macOS-27.0.1-arm64-arm-64bit |
| Python | 3.11.17 (main, Oct  1 2026, 20:50:05)  |
| 실행기 | /Users/soobeenkim/Projects/ICAIF2026/.venv-model-comparison/bin/python |
| PyTorch / NumPy | 2.14.1 / 2.4.6 |
| 장치 | CPU, threads2; MPS 가능, CUDA 불가; 원격 GPU 없음 |
| 원본 Parquet SHA256 | d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a |
| 원본 검증 기간 | 2021-01-04~2025-12-31, 30종목; 파일명2026과 실제 범위를 구분 |
| 보호 검증 | 7124개 파일 변경·누락0 |
| 캐시 재사용 | 2024 B0/B1/I0/I1 총30계좌; 기존 I0/I1 두 seed checkpoint; 새 I1 fit0 |

캐시는 입력 features·lastclose·daily·days 배열의 동일성, 종목 순서·날짜·라운드 수·원본 해시와 I1 기존 독립 검산의 rounds SHA를 확인해 재사용했다. B0/B1 기존 계좌도 동일 일정과 원본 보호 해시 검증에 묶었다. 엔진의 거래·가격·시각·지표 산술은 유지했고, 격리 복사본에 정책의 decision_j 전달과 명시적 optimizer-failure HOLD 예외만 추가했다. 2025 B0/B1도 이번 계좌군에서 2회 새 실행했으며 예산에 포함했다. 기존 B0/B1 결과 재사용이 가능했던 점을 숨기지 않고, 이 계좌군을 다시 실행하지 않았다. 보호 manifest 범위는 원본 raw, 지정 기존 PPO/ReCAP·V5 결과와 저회전 PPO 결과이며 프로젝트 전체 모든 파일을 검증했다는 주장은 하지 않는다.

## 논문·공식 규칙과 연구 가정

[STABLE 원문](https://proceedings.iclr.cc/paper_files/paper/2026/file/4d4dbc5c955c5d273eed12d565335068-Paper-Conference.pdf)의 conditional diffusion, shared/full guidance와 BL 배분 구조를 차용했다. 지정 [저자 GitHub 계정](https://github.com/iclr26stable)의 공개 repository API 결과는 0개였으므로 공식 구현을 사용했다고 주장하지 않는다. 공식 자료 확인·보존은 12:15 UTC에 시작했으며 별도 대안 논문 탐색은 하지 않았다. 대응표는 `paper_to_code.csv`, 원문 PDF·접근시각·전체 해시는 `sources/manifest.json`에 있다.

이번 모델은 OHLCV 요약으로 거시 입력을 대체한 joint MLP다. Kalman stock embedding·외부 macro/sector 입력·논문의 temporal UNet을 재현하지 않았고, 현금·long-only·종목30%·거래비용 제약을 새로 적용했다. V5 Diffolio 코드를 이름만 바꿔 재실행한 것이 아니다. 논문 성과를 합격선으로 복사하지 않았다.

공식 Starter Kit revision `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`의 [rules.md](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/rules.md), [evaluation.md](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/evaluation.md)를 저장했다. 초기100만USD, buy+sell0.1% 비용·최초비용 포함, 강제청산 없음, 시간별 수익률의 표본표준편차 및 연율화42, chronological endpoints+dailyclose MDD, 실제 라운드 평균 turnover로 계산했다.

**미확인/가정:** 공급자 bar는 ET 시작 라벨, 완료는 시작+60분이라는 기존 연구 가정이다. 마지막15:30 bar의 close를16:30 완료 라벨로 기록하므로 공식16:00 close와의 정확한 관계, 조기마감 마지막 bar 길이는 확인되지 않았다. 가격 조정·분할/배당 처리 및 실제 availability/as-of도 미확인이다. 시간봉 open 체결은 공식 실행의 로컬 대용이다. 소스의 종가 row 조회는 timestamp_et 시작 라벨을 쓰며, 완료 라벨은 별도로 +60분 관계를 검증했다. 이는 공급자 시각을 공식 확인한 것이 아니다.

## 사전등록 학습·예측·배분 계약

140개 완료 시간봉에서 만든 종목별10특성×30=300과 시장3특성을 입력한다. diffusion 정규화·gradient fit은2021–2022의395개 origin, 내부 선택은2023의249개 origin이다. 경계를 넘어가는 next-open 정답은 제외했고, 마지막 학습 label은2022-12-30·검증 label은2023-12-29다. 단일 시간분할 경계 purge이며 다중 purged CV를 수행했다고 주장하지 않는다.

기존 PPO I0/I1은2021–2023의 원래 scaler와 checkpoint를 그대로 사용한다. 따라서 같은 원본 정보·계좌·시각·비용 비교지만 학습/정규화 조건까지 동일한 실험은 아니다. PPO15일 episode 마지막 보상이 다음 거래일 open까지 이어지는 한계도 유지했다.

D0는 두 horizon(오늘open→다음 실제 거래일open, 오늘open→동일일 마지막 barclose)의30종목 수익률을 joint60차원으로 학습한다. 기본 보유는 overnight·휴장 포함 next-open, 평가 마지막 날에는 사전에 정한 close horizon을 쓴다. 독립 종목 표본을 같은 번호끼리 붙이지 않고, joint noisy state를 공유하는 denoiser가 cross-asset/horizon 의존성을 학습한다. 표본64개·DDIM20step·eta0·seed/date deterministic이다. 학습은 DDPM100step noiseMSE, batch64, AdamW lr.001/decay.0001, validation250update마다, 6회 미개선 종료다.

배분기는 완료된140bar 안에서 이미 관찰 가능한 과거 공동 보유수익을 prior로 사용한다. shrinkage=.8cov+.2diag+1e-6I, precision-weighted BL mean, 별도 predictive risk covariance로 long-only 비용 포함 MVO를 푼다. 표본분산을64로 나누어 평균의 확실성으로 오인하지 않았다. 그래도 predictive covariance를 view confidence로 사용하는 것은 휴리스틱이며 epistemic uncertainty 보장이 아니다. cash 기대수익0, raw비중0~.3/합<=1, 최적화 실패는 실제 수량HOLD다. 제출 전 자신의 과거가격 비중75%+raw25%를 한 번 적용한다.

두 fit 모두1750optimizer update 후 patience로 종료했고, 고정2023 noise-MSE가 최소였던250update checkpoint를 선택했다. 총 training minibatchforward3500·학습 표본 제시224000·validation noiseforward14다. checkpoint 구조·초기화 대비 실제 파라미터 변화와 해시는 `checkpoint_structural_audit.json`에 있다.

## 2024 연간 고정5개 패널

CR/MDD/Turnover/노출은 %, Turnover는 실제 라운드 평균이며 CSV의 원시 값은 비율이다. 수수료는 USD. B0/B1은 seed 없는 동일 계좌이나 패널별 순위가 달라 두 번 표시한다.

| 모델 | 패널seed | CR% | Sharpe | MDD% | Turnover% | 평균순위↓ | 수수료USD | 평균노출% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | 20261004 | 24.7690 | 1.8026 | 9.5549 | 0.0569 | 1.7500 | 999.00 | 100.00 |
| I0 | 20261004 | 27.1855 | 1.7008 | 10.3746 | 1.6591 | 2.7500 | 33162.33 | 93.86 |
| I1 | 20261004 | 20.6172 | 1.4861 | 9.7839 | 1.3289 | 3.0000 | 26221.52 | 96.18 |
| B0 | 20261004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.0000 | 0.00 | 0.00 |
| D0 | 20261004 | 10.0741 | 0.7589 | 12.1111 | 4.2532 | 4.5000 | 78725.42 | 92.50 |
| B1 | 20261005 | 24.7690 | 1.8026 | 9.5549 | 0.0569 | 1.7500 | 999.00 | 100.00 |
| I1 | 20261005 | 23.7540 | 1.6401 | 9.4154 | 1.4054 | 2.2500 | 28290.76 | 95.32 |
| B0 | 20261005 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.0000 | 0.00 | 0.00 |
| I0 | 20261005 | 23.1152 | 1.5540 | 10.0671 | 1.6960 | 3.5000 | 34315.66 | 92.79 |
| D0 | 20261005 | 16.6354 | 1.1392 | 10.4019 | 3.7646 | 4.5000 | 68904.60 | 88.69 |

## 2025 연간 고정5개 패널

CR/MDD/Turnover/노출은 %, Turnover는 실제 라운드 평균이며 CSV의 원시 값은 비율이다. 수수료는 USD. B0/B1은 seed 없는 동일 계좌이나 패널별 순위가 달라 두 번 표시한다.

| 모델 | 패널seed | CR% | Sharpe | MDD% | Turnover% | 평균순위↓ | 수수료USD | 평균노출% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| I0 | 20261004 | 21.3314 | 1.0945 | 19.9095 | 1.6768 | 2.0000 | 31390.57 | 93.61 |
| B1 | 20261004 | 19.0085 | 1.0432 | 20.8540 | 0.0574 | 2.2500 | 999.00 | 100.00 |
| B0 | 20261004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.5000 | 0.00 | 0.00 |
| I1 | 20261004 | 18.7847 | 1.0171 | 21.7977 | 1.3022 | 3.2500 | 23723.57 | 96.06 |
| D0 | 20261004 | -6.1864 | -0.2181 | 23.2348 | 4.2605 | 5.0000 | 68825.22 | 94.44 |
| B1 | 20261005 | 19.0085 | 1.0432 | 20.8540 | 0.0574 | 2.0000 | 999.00 | 100.00 |
| D0 | 20261005 | 18.4571 | 1.0176 | 17.3289 | 4.2031 | 2.7500 | 76726.98 | 90.67 |
| I1 | 20261005 | 17.5239 | 0.9904 | 20.0410 | 1.3363 | 3.0000 | 24418.05 | 95.22 |
| B0 | 20261005 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3.0000 | 0.00 | 0.00 |
| I0 | 20261005 | 16.3675 | 0.9022 | 21.2460 | 1.7128 | 4.2500 | 30782.50 | 93.77 |

## 2024 단기4개 창·두 seed

기존1·4·7·10월 첫15실제거래일을 유지했다. 1/4/10월105round, 7월 조기마감 포함102round다. 각 창100만USD로 독립 초기화했다. 각 seed/창의 고정 B0/B1/I0/I1/D0에서 네 지표 동률은 평균순위, 네 순위의 평균을 계산한 다음8개 점수를 집계했다. 아래 원시 지표의 평균은 설명용이며 그 평균으로 다시 순위를 매기지 않았다.

| 모델 | seed | 평균CR% | 평균Sharpe | 평균MDD% | 평균Turnover% | 4창평균순위↓ | B1순위승리/4 | 최악창CR% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 20261004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.2500 | 2 | 0.0000 |
| B1 | 20261004 | -0.4040 | 0.2802 | 2.8855 | 0.9584 | 2.9375 | 0 | -5.5864 |
| D0 | 20261004 | -0.1929 | -0.0797 | 2.6661 | 3.7271 | 3.1875 | 1 | -2.0372 |
| I0 | 20261004 | -0.8230 | -0.9686 | 2.9560 | 1.8848 | 3.6875 | 2 | -4.3521 |
| I1 | 20261004 | -0.3618 | -0.0472 | 2.6515 | 1.5908 | 2.9375 | 2 | -4.4738 |
| B0 | 20261005 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.1875 | 2 | 0.0000 |
| B1 | 20261005 | -0.4040 | 0.2802 | 2.8855 | 0.9584 | 2.7500 | 0 | -5.5864 |
| D0 | 20261005 | -1.1998 | -1.6836 | 3.3669 | 3.4147 | 3.6875 | 1 | -3.1498 |
| I0 | 20261005 | -0.7534 | -0.2758 | 2.8115 | 1.8021 | 3.4375 | 2 | -5.6082 |
| I1 | 20261005 | -0.2512 | 0.4622 | 2.8389 | 1.5980 | 2.9375 | 2 | -5.0102 |

D0의 seed 평균 B1 순위 승리 창은1/4로 요구3/4에 못 미친다. 유리한seed·날짜·패널 변경은 하지 않았다. 로컬 순위는 공식 리더보드 예상 등수가 아니다. `rank_comparison.csv`에는 각4지표 순위와 tie-break 정렬까지 모두 보존했다. 현금 B0의 순위 우위를 예측 능력 향상으로 해석하지 않는다.

## 원인 분리·미실행 판정

| 기간 | 대조군 | seed | CR% | Sharpe | MDD% | Turnover% | 수수료USD | 평균노출% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024_annual | EW_D0 | 20261004 | 22.1302 | 1.7924 | 8.8181 | 0.4229 | 8171.71 | 92.50 |
| 2024_annual | EMP | 20261004 | 53.1656 | 2.0511 | 16.0038 | 1.9788 | 47199.93 | 98.75 |
| 2024_annual | EW_D0 | 20261005 | 22.4166 | 1.9340 | 7.0411 | 0.5303 | 10458.73 | 88.69 |
| 2024_annual | EMP | 20261005 | 53.1656 | 2.0511 | 16.0038 | 1.9788 | 47199.93 | 98.75 |
| 2025_annual | EW_D0 | 20261004 | 18.7823 | 1.0370 | 20.2660 | 0.3713 | 6763.32 | 94.44 |
| 2025_annual | EMP | 20261004 | 0.1515 | 0.1093 | 23.0196 | 2.0727 | 33604.63 | 95.00 |
| 2025_annual | EW_D0 | 20261005 | 19.0734 | 1.1478 | 18.7105 | 0.4843 | 8804.95 | 90.67 |
| 2025_annual | EMP | 20261005 | 0.1515 | 0.1093 | 23.0196 | 2.0727 | 33604.63 | 95.00 |

EW_D0는 D의 제출 전 목표 주식 합계만 같은 시각에30종목으로 균등 배분하는 별도 계좌다. 미래 수익·체결 후 상태를 복사하지 않았고, 목표 노출은 동일하지만 종목별 drift로 시간별 실제 노출에는 미세 차이가 있다. EMP는 diffusion 없이 과거의 공동 보유수익 표본을 같은 allocator·제약·25%반영에 넣었다. 둘은5개 순위 패널에 추가하지 않았다. EMP는 seed 비의존 결정 규칙이지만 각 seed 진단에서 실제 계좌를 별도로 실행했고 모두 예산에 포함했다.

2024 D0는 같은 목표 노출의 EW보다 두 seed 모두 낮은 수익을 냈고 더 많은 비용을 지출했다. D수수료는78,725/68,905USD로 I1의26,222/28,291USD보다 높다. 따라서 저회전25% 적용만으로 비용 감소를 보장하지 않으며, 예측/배분에 따른 종목 교체와 비용이 주요 실패 층이다. 이 대조만으로 비용과 종목 선택 손실의 정확한 인과 기여를 각각 분해했다고 주장하지 않는다. EMP의 연간53.17%는 D보다 높지만 별도 채택·튜닝·실거래 추천을 하지 않았다.

기능 오류·label 불일치·학습 발산은 발견되지 않았다. 내부검증 최솟값 이후 악화는 등록 patience 종료로 처리했으며, 낮은 금융 성과만으로D1의 문턱·sampling·seed를 바꾸지 않았다. 수정 후보 fit0, 앙상블 계좌0이다. 사전검수 중 실행gate·smoke중복·설명 보완은 첫fit 이전 코드오류 수정이며 D1 성과 탐색이 아니다.

## 동일 보유기간 예측 진단

| 기간 | seed | D MSE | EMP MSE | D CRPS | EMP CRPS | D90%포함률% | EMP포함률% | D종목순위ρ | EMP순위ρ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024_annual | 20261004 | 0.00055546 | 0.00039898 | 0.014408 | 0.009873 | 98.96 | 81.14 | -0.0140 | 0.0044 |
| 2024_annual | 20261005 | 0.00061627 | 0.00039898 | 0.014965 | 0.009873 | 98.97 | 81.14 | -0.0214 | 0.0044 |
| 2025_annual | 20261004 | 0.00073801 | 0.00054258 | 0.015909 | 0.011610 | 98.28 | 82.04 | 0.0084 | -0.0261 |
| 2025_annual | 20261005 | 0.00078086 | 0.00054258 | 0.016386 | 0.011610 | 98.23 | 82.04 | -0.0131 | -0.0261 |

MSE·CRPS는 낮을수록 좋다. D는 제공한 모든 seed/기간에서 EMP보다 나빴다. nominal90%구간이 실제98~99%를 포함하고 rank correlation이 거의0인 점은 과도하게 넓은 예측 분포와 약한 종목 구분 신호를 시사한다. 이는 관찰에 근거한 추정이며 모든 diffusion의 실패로 일반화하지 않는다. 예측 진단은 기존 cache만 읽었고 추가origin0이다.

## 실제 검증·독립 검수 범위

| 검사 | 결과 |
| --- | --- |
| 완료봉 미래마스킹 | 20/20 PASS |
| 학습된D 미래가격/NaN 변조 | 두seed×3시각×2변조=12검사 PASS; 실제18jointsamplingchain=36horizon origins |
| 새계좌 별도 산술 | 46개·33980round 재구성 PASS, 최대NAV오차4.66e-10USD |
| 원장 원시open/endpoint | 2038800 quote cells exact match |
| 일중/종가 모든valuationmark | 2185200 quote cells exact match |
| 고정패널·네지표·동률 | 별도순위 재구성PASS |
| 모델/normalizer/코드 동결 | 2025전+최종해시검사PASS |
| HOLD/현금목표 | 실제엔진 optimizer오류HOLD수량/fee유지, cash목표매도·비용발생 구분PASS |
| 재시작·중복 | 별도interpreter PENDING기록 후os._exit17; UNKNOWN재시도차단; DONE중복차단; 기존계좌이름재실행차단 |
| 원본 보존 | 7124파일변경·누락0 |

독립 reviewer는 실제 Ruflo/Codex의 별도read-only실행자로 소스·집계·실행증거·해시를 검토했다. 원본시장데이터·checkpoint를 외부로 보내지 않았고 reviewer가 원시계좌를 직접 재실행했다고 주장하지 않는다. 별도 계산기는 로컬에서 raw quotes와 저장된 거래원장을 실제 대조했다. 초기 검산과 거부 검수 기록을 보존하고, 후속 검수 지적에 따라 모든 valuationmark 원시가격과 시작/완료시각 관계를 추가 확인했다. 이 검증 수정은 금융모델·계좌·동결 구성 변경이 아니다.

실제 broker 주문 실행 후ACK 전 crash reconciliation, 실시간2026자료·인증·공식upload는 수행하지 않았다. durableclaim 검사는 로컬 구조 검증이며 전체실거래 운영 준비 완료라는 뜻이 아니다.

## 실행량·실패·종료

| 종류 | 실제/상한 |
| --- | --- |
| 새fit | 2/4 |
| 새가상계좌 | 46/96 (성과42, untrained/EMP smoke2, HOLD/cash fixture2) |
| 평가origin | 3056/6000 (D2024 1008+D2025 1000+PPO2025 1000+future36+smoke4+재시작8) |
| 실제Codexworker | 8/8; 최대동시2; 각600초 이하 |
| 금융LLM/Qwen | 0/0 |
| 최대중량동시 | 1 |
| 과학 계산 차감 | 최종원장의 science_upper_bound_seconds 참조; 한도21600초 |
| 실패fit/계좌 | 0 / 0 |
| 실패setup | 최초PATH의Codex미발견2건: 실제process0, 원장/실패보존, 과학시간포함 |

science는 요청12:12UTC 이후 준비·실패·검수·정리까지의 전체wall을 보수적 상한으로 차감한다. 실제fit·stage·worker별 측정시간은 별도 기록한다. wholewall을 측정CPU/GPU실행시간이라고 부르지 않는다. 종료 시 이 상한과 개별scientificstage+worker합을 비교해 큰 값을 기록한다. 기존 예산 잔여는 합산하지 않았다. 미시작Codex2개는 실제시도0이라는 process 부재 증거로 예약만 정산했고 실제 실패worker/fit를 환급하지 않았다. 최종20계좌·2600origin·3600초 예약을 개발 단계에서 보호했고2025/검수에만 풀었다.

## 파일·재현

연구 루트: `/Users/soobeenkim/Projects/ICAIF2026/experiments/diffusion_allocation_comparison_v1_20261004`

- `registration.json`, `execution_ledger.json`, `state.json`: 계약·실행량·종료
- `sources/manifest.json`, `paper_to_code.csv`, `environment.json`, `label_audit.json`, `cache_reuse.json`: 원문·버전·입력 계약
- `models/D0_20261004/`, `models/D0_20261005/`: 실제 checkpoint·loss·metadata
- `prediction_cache/`, `prediction_usage*.json`, `prediction_quality.csv/json`: 재사용 가능한 예측과 진단
- `accounts/*/`: 거래·목표·현금·수량·NAV·valuation·policy_trace
- `comparison.csv` (성과72기록), `rank_comparison.csv`, `rank_comparison_2025.csv`, `ablation.csv`: 고정 비교와 진단
- `graphs/`: seed/기간별NAV12개+학습/비용1개
- `verification.json`, `future_policy_tests.json`, `operations_verification.json`, `protected_sources.json`: 실제검증
- `sequence/*.execution.json`, stdout/stderr, `reviews/`, `orchestration/ruflo/runs/diffusion_v1_*`: 실제명령·start/end/exit·Codex결과
- `first_checkpoint.json`, `parent_instruction_handoff.json`, `changed_files.json`: 부모전달·전문·신규파일목록

실제 최초 순차실행 명령(완료 경로에서는 중복실행 차단):

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/diffusion_allocation_comparison_v1_20261004/run_sequence.py
```

학습·계좌·모델추론 없이 저장된 결과를 별도 검산하는 재현 명령:

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/diffusion_allocation_comparison_v1_20261004/independent_verify.py
```

원본과 기존 결과를 보존하고 이번 연구 폴더와 새docs보고서만 작성했다. 완료 뒤 추가 실험을 시작하지 않는다.

별도 새 interpreter4개에서 두seed의 동일 과거입력·자기계좌 예측과 allocator target을 byte-level로 비교해 일치했다. 실제 추가origin8·denoising80·표본512를 최종예산에 포함했다. `policy_restart_verification.json`에 명령·start/end/exit를 보존했다.

최종 독립 검수: APPROVED; digest `2cee9daf53c9bb4451b89ef0a2054ff0c2f81e433a2b58a0cd1c289ef3fae765`. 실제 worker8회 종료, 활성프로세스·미해결예약0. 최종 검수는 미채택 비교 보고의 정확성/범위를 검토했으며 긍정적성과·실거래승인을 뜻하지 않는다. 초기 거부 검수와 보완내역은 모두 보존했다.

추가 정리 실패: 증거패킷 작성 구문오류1건으로 입력준비 실패1건이 발생했으나 Codexprocess 시작0이었다. 최초PATH미발견2건과 합쳐 미시작adapterclaim3건이며 실제worker실패를 환급하지 않았다. 이 정리·실패 시간도 보수적wall차감에 포함한다.
