# ICAIF2026 v4 후속 실행 체크포인트: 사이클 43–55

새로 실행한 G1 위험 점수·sampling seed 비교, D2 입력 표현, D3 미래 목표 loss, 보유기간 분해 HGB 및 시장 문맥 입력 후보는 모두 고정된 개발 선별 기준에서 기각했다. 승격 후보는 없다. **현재 상태는 IN_PROGRESS이며 이번 유한 묶음의 종료를 전체 연구 완료로 취급하지 않는다.** 필요한 사용자 조치나 실제 접근·자원 차단은 없다. 실행 중인 모델 작업 0개. 다음 목표·입력 가족을 고르기 위한 사이클 55의 2023H2 일중/야간 attribution까지 실제 실행했다.

## 실제 변경과 실행

43: G1의 고정 20 sample에 marginal downside penalty 0.5, tail25%만 추가했다. 공동 portfolio CVaR가 아니다. 4계좌, fit·sampling0, cache60원점 및62점수 계산. 44: 같은 G1 공개 가중치에서100samples와 사전 고정한 두 seed20261003/20261004를 모두 비교했다. 124원점/1240 sampler batch calls,8계좌,0fit. 좋은 seed를 결과 후 선택하지 않았다. 두 seed 모두 통과해야 하는 조건에서 기각했다.

45/46: D1의 absolute logprice train-only scaler에서 과거 마지막 각 채널 가격을 anchor로 한 상대 logprice 표현으로만 변경했다. 582train/62validation sequence, checkpoint 선택은 기록된 고정8validation subset, synthetic2와 실제2000optimizer updates; 2fit 및62fresh inference/4계좌. 47/48: 같은 D2 입력·model에서 loss만 미래8capacity slots의 MSE+FFT로 변경했다. 공식 DDPM의 past-conditioned infill을 유지했으며 단순 회귀로 바꾸지 않았다. synthetic2/실제2000updates,2fit 및62fresh inference/4계좌. 서로 다른 정규화·loss 수치는 예측 성과로 직접 비교할 수 없다. 짧은2000updates 결과가 전체 diffusion 가족의 수렴·최적 성능을 증명하지 않는다. D1/D2/D3의 세 설정 실패 후 입력·목표 가족을 전환했다.

49/50/51: intraday log(close/open), overnight log(nextactualopen/close)를 따로 감독학습하여 합산하는 HGB80 모델2개를2021–22에 fit했다. 두 목표의 마지막 label이2023Jan1이전일 때만395pairedorigin×30종목을 사용했다. 2023H1의123pairedorigins로 increasing isotonic2개를 fit하고2023H2의125pairedorigins를 순차 진단했다. 2024비교62freshcalls(60개발+2미래변조)/4계좌. 원 log점수 합은 기대 산술수익률로 단정하지 않고2023H1에서 실제 산술보유수익률로 보정했다.

52/53/54: 위 모델·목표·학습 경계·보정·투자 규칙을 유지하고 과거140관측 내30종목 시장평균·분산·상승비율·상대수익률·상대변동성9개 feature만 추가했다. 같은395학습/123보정/125순차진단 원점, 각 학습2fit/보정2fit, 성과4계좌. 55: 두 보유기간 분해 후보의 일중·야간·합산 목표별2023H2예측력을254freshorigin calls로 분리 진단했다. fit0/계좌0이며 독립 성과 실험으로 세지 않는다.

모든 모델의 predictor·allocator는09:09ET의 가용한 과거완료봉·수량·현금·과거close로 목표를 결정하고, executor만 나중 실제 체결proxy 가격을 읽는다. top10·25%이동·margin0.0002·종목상한0.3·수수료0.001·calendar·실제 다음 첫open/마지막close 보유 목표를 유지했다. HGB는 fixed80iterations, early_stopping=False이므로 get_params의 기본validation_fraction 값은 실제 randomvalidation을 의미하지 않는다. 2024/2025 fit·threshold 선택 없음.

## 동일 2024 개발 4창·동일 비용 비교

2024-01/04/07/10의 첫15실제거래일, July3조기폐장 포함. 2024는 반복적으로 사용한 adaptive development이며 blind holdout이 아니다. Sharpe는 hourlyproxy 회차 수익률의 표본표준편차/무위험0/42연환산; 별도 dailyclose는 MDD에만 추가한다. 초기 비용 포함, 마지막 강제 청산 없음.

| 후보 | 평균 비용 후 수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover |
|---|---:|---:|---:|---:|
| B0 | 0.0000% | 0.000 | 0.0000% | 0.0000% |
| B1 | -0.4040% | 0.280 | 5.6087% | 0.9584% |
| B2 | -0.1011% | 0.243 | 1.4032% | 0.2398% |
| D1_DiffusionTS | 0.1844% | 1.004 | 5.3716% | 1.6477% |
| D2_relative_DiffusionTS | -0.0135% | 0.629 | 4.2152% | 2.6930% |
| D3_futureloss_DiffusionTS | -0.5175% | -0.111 | 5.0461% | 3.7748% |
| G1_100_seed20261003 | 0.3445% | 1.582 | 4.7843% | 3.0735% |
| G1_100_seed20261004 | -0.0533% | 0.794 | 4.8591% | 3.0170% |
| G1_Sundial | 0.2674% | 1.402 | 4.7432% | 3.0262% |
| G1_downside_half | 0.0756% | 1.607 | 4.5416% | 2.6054% |
| MC | 0.2634% | 1.030 | 4.7663% | 3.9632% |
| MG | 0.4207% | 1.911 | 1.2652% | 0.3680% |
| MS | 0.3761% | 1.770 | 1.0175% | 0.5401% |
| M_holding_components | -0.5761% | -0.936 | 2.9147% | 0.9736% |
| M_market_context_components | -0.0251% | -0.591 | 0.5519% | 0.1190% |

각 창 순위와 같은15후보 집합 평균순위는 `same_15_candidate_ranks_continuation.csv`, `same_15_candidate_mean_ranks_continuation.csv`에 있다. 서로 다른 후보 집합의 순위 평균을 직접 비교하지 않는다. MG/MS는 개발 경로B를 통과했으나 앞서 동결된2024/이미본2025스트레스에서 우위가 사라져 승격하지 않았다. 새로운 후보들도 기본/A/B조건을 바꾸지 않았다. 현금의MDD0을 이기라는 조건은 없다.

[후속 NAV 그래프](../experiments/continuous_research_v4_20261003/plots/continuation_development_NAV.png). 그래프는 봉인된 valuation.csv만 읽었고 계좌를 재실행하지 않았다.

## 예측력·노출 및 남은 한계

G1의20sample mean에 대한 Monte Carlo SE는 평균0.00154516이며 ticker-origin31.78%에서±2SE에0이 들어갔다. 이는 고정모델의 sampling mean 오차로 미래 실제수익률 신뢰구간이나 독립종목 검증이 아니다. 100sample seed 두 개의 평균 개발 수익률 부호가 달랐다. 독립 종목·open/close채널 generation으로 공동 분포를 확인했다고 하지 않는다.

2023H2의 market-context 순차 진단(125origin days,30종목을 독립표본으로 계산하지 않음):
```csv
target_kind,origin_days,mean_daily_rank_ic,dayblock95low,dayblock95high,bias,mae,top10_vs_market,mapper_upper
intraday,125,0.011486498511936174,-0.026206222649957044,0.04244726143813672,0.0012914479444253938,0.010016248585654112,0.00034369999647261893,0.008766915789022445
daily,125,-0.012214568512830539,-0.07213837631264913,0.024854297140346218,0.0007390012047929332,0.011960190517207057,-0.000378291995931638,0.011937178601188703
```

목표별 attribution,10연속거래일 blockbootstrap200회:
```csv
model,component,origin_days,mean_rank_ic,dayblock95low,dayblock95high,mean_top10_vs_market_log,bias_log,mae_log
base,intraday,125,0.00201622963953897,-0.0392300756225778,0.03965994385505913,1.6448730873432568e-05,-0.00014309372758209527,0.010022214913105003
base,overnight,125,-0.03228168228818409,-0.061981328567598463,0.0039721243476142235,-0.00012498410302295884,-0.0005506524493706454,0.0060354355622351105
base,sum,125,0.0024098130085019173,-0.02836956288294054,0.033322519749156766,5.349610573210539e-05,-0.0006937461769527418,0.012048902578128042
market,intraday,125,0.011486498511936174,-0.026206222649957044,0.04244726143813672,0.0003516542220585544,0.00026505422863301305,0.010104156990496035
market,overnight,125,-0.028359446295369108,-0.08235786076710153,0.02517360780440114,0.0001278886757490862,-0.0007435879738401681,0.006139710271811703
market,sum,125,-0.012214568512830539,-0.07213837631264913,0.024854297140346218,-0.0003640953970939601,-0.0004785337452071559,0.012329169823360247
```

후보의 현금 비중 증가·turnover 감소를 예측력 개선이라고 단정하지 않는다. 보정 점수가 양수라고 거래 이익이 입증되는 것도 아니다. 기존 전30종목 EW matchedbudget 대조는36에 있으며 MG/MS개발 선택 효과가 스트레스 일반화를 보증하지 않았다. 모든 새 후보 기각이므로 추가2025스트레스·실전 승격은 실행하지 않았다.

## 실제 검증·예산·보존

v4 누적 실제 계좌 128회(성과124·과거replay2·합성accountsmoke2), fit 20회(학습과 downstream보정 및 합성smoke 포함), forecast-origin-call 2505회. 이 숫자는 전체연구한도가 아니라 완료한 사이클별 사용량 합이다. 각 사이클36계좌/2fit/각fit60분/180분/새설정4 이하를 유지했고 새 비교 단계의 실제 한도는5또는9계좌였다. 두 큰모델 동시실행0, 계좌retry0. 전체원점·sampling·updates·fit·계좌·cache·점수계산은 `execution_counts_continuation.csv`의 별도열이다. 모델2개의한원점추론이나보정pass와 독립실험 수를 혼동하지 않는다. 경과시간 열은 측정값이없으면 ledger마지막예약시각까지 하한이며 timeout은실행Guard가강제한다.

독립원시배열 계좌 대조+kit평가식 PASS, 124개 accountseal SHA검사PASS, 최대 기록 ledger오차$4.65661287308e-10. 후속 후보 TARGET 316개의 mock numericweights를 실제kit schema로 재검증했다. 이 검사에는실제등록·인증·제출이없다. raw미래값을nan/극값으로 바꿔 freshprediction/fullallocator/목표불변을 확인한 각causality.json이 있다. 계획calendar/timestamp는고정한 검증이며 미래시장스케줄변경까지 검증했다고 주장하지 않는다. 원본bar available_at은공식확인되지 않아 validation의availability_verified=False를 그대로 유지한다.

원본데이터SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`. 기존 보호파일10702개 모두 hash일치, 이전model환경package set 일치. 원본notebook/이전checkpoint·결과·기존docs무변경. 이전v4초기보고서의준비목표달성을전체정지근거로해석한부분은 `continuation_correction.json`으로superseded했고초기파일을보존했다. 현재state의옛forecast1623/seed진행표시는이번실제ledger집계로수정했고수정전state도별도보존했다. 변경/신규파일목록은 `changed_files_continuation.json`,보존증거는 `preservation_continuation.json`.

## 환경·공식 근거·미확인

Python3.11.17/macOSarm64, HGB/Chronos기존`.venv-model-comparison`, 새Sundial/DDPM`.venv-generative-v4`를 사용했다. 새env는 자체transformers4.40.1과기존torch/numpy의읽기전용pth overlay로 완전독립환경은아니다. 기존transformers5.18을변경하지않았다. 고정공개소스/weights revision과SHA는30provenance 및각cyclehypothesis에있다. Sundial은TimeFlow/flowmatching, Diffusion-TS는실제DDPM으로구분한다.

공식근거: [대회규정](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/rules.md), [외부자료·LLM](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/llm_and_external_data.md), [Sundial](https://github.com/thuml/Sundial), [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS). 공식페이지 https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab 의webreader접근불가와기존공식Github대조기록은[최종준비점검](ICAIF2026_readiness_final_recheck_20261003.md),초기v4보고서에보존했다. 이번후속은새브라우저를열지않았다. Chrome/Safari자동화를사용했다고하지않는다.

관찰: rawTZmetadata없음/close==adj_close/누락grid와예외봉; 공식설명: numericweights/0.1%fee/마감·평가식; 연구가정: ETbarstart+60min완료와hourlyopen체결proxy; 미확인: providerbar시작종료·TZ·조정정책·정확한available_at·공개모델pretraining중복·대회모델eligibility. 1분봉공식체결을복원하거나공개모델이과거자료를안봤다고확정하지않는다. 외부시장뉴스/주가추가수집·유료API·등록/제출·외부메시지·LLM경쟁의사결정0회.

## 재현·재개와 다음 유한 단계

읽기전용 봉인/코드검증:
```sh
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/continuous_research_v4_20261003/resume.py --verify
```
시장문맥후보각단계driver `market_context_components.py --all`, attribution `component_attribution.py`는completion이있으면중복fit/계좌를시작하지않는다. 완료결과를일부러삭제하여 재실행하지않는다. 보고서/보존/plots재생성은 `checkpoint_continuation.py`이며학습·계좌·모델추론을수행하지않는다.

다음 실험은 단하나의 목표 또는 입력 가족변경을55의순차근거로선정해새hypothesis에등록하는 것이다. 실행가능한가설이있으면지속승인하에계속하며새회차승인을요구하지않는다. 새사이클 한도는≤4설정/≤36전체계좌/≤2fit(각≤60분)/≤180분이고 실제 origin·샘플·retry예산을더작게사전등록한다. 성과를보고 작은mapper계수만반복하거나 이미본2025로재선택하지않는다. 이번보고는완료묶음의재개체크포인트이며전체성과연구완료가아니다.

### Single next experiment: M_linear_holding_components (PROPOSED_NOT_RUN)

Keep the paired intraday/overnight supervised targets,140past observations, chronological boundaries and allocator. Change only the two HGB models to train-only StandardScaler+Ridge(alpha=10), with no alpha search. Weak2023H2 IC in55 motivates testing shrinkage, not presumed alpha. Prior whole-return/relative Ridge failures remain negative evidence; the paired component targets are the explicit difference.

One candidate;2021-2022train,2023H1calibration,2023H2sequentialdiagnostics, same2024JanAprJulOct15-day adaptive development. Cycle56: at most2fits/0accounts/500trainingorigins. Cycle57: at most2mapperfits/0accounts/200calibration+200evaluationorigins. Cycle58:4candidateaccounts+1errorretry=5totalaccounts/0fits/62freshorigincalls; references reuse sealed B0/B1/B2/MC. Each cycle<=180min, eachfit<=60min. Four fits across three distinct cycles are not reported as fitting within a single2-fit cycle. Complete after4validatedaccounts, stop/checkpoint at5allattempts or180min, or skip4accounts if structuralcash preflight fails. Keep unchangedbasic+A/B and fullfuturedecision/JSON/NAV gates. No2025retuning. Driver not implemented and no newfit/account has run; continuous authorization remains valid without asking for new cycle approval. See next_experiment_linear_components.json.
