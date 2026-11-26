# ICAIF2026 근거 검토와 실제 후속 실행: 74–76

1. **실제로 수행한 변경.** 기존정지판정은미등록다음가설과검토한가지의기각만확인했으므로 `pause_correction74.json`으로정정했다. 이전보고서/state/review를보존하고상태를IN_PROGRESS로전환했다. 기존근거에서후속가설3개만검토하고하나를실행했다. 모델·목표·전략을동시에바꾸지않았다. 새외부자료/뉴스/논문/가중치/환경설치없음.

2. **같은 기간·비용 비교.** 반복개발2024Jan/Apr/Jul/Oct 각15거래일,09:09ET past-only결정, actualnextopen/finaldailyclose목표, initialcash100만달러/fee0.1%/마지막청산없음/동일hourlyproxy. Sharpe42·회차표본표준편차, dailycloseMDD점만추가. 평균수익은4계좌평균이며연속누적수익이아니다. MG/MS는앞선동결스트레스에서탈락해승격0이다.

| 후보 | 평균 비용 후 수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover |
|---|---:|---:|---:|---:|
|B0|0.0000%|0.000|0.0000%|0.0000%|
|B1|-0.4040%|0.280|5.6087%|0.9584%|
|B2|-0.1011%|0.243|1.4032%|0.2398%|
|MC|0.2634%|1.030|4.7663%|3.9632%|
|MG|0.4207%|1.911|1.2652%|0.3680%|
|MS|0.3761%|1.770|1.0175%|0.5401%|
|D4_gap_body_DiffusionTS|-0.8340%|-0.334|7.8822%|2.1457%|
|D4_gap_body_extended4000|-1.2502%|-0.335|7.6851%|1.6810%|
|D4_gap_body_total10000|-0.2643%|0.580|7.0778%|2.2435%|

3. **검토한가설3개와예측력/노출의구분.**

- **H1 선택·실행:** D4추가학습깊이만변경. 69의2023Q4고정내부loss3800=.05999973/3900=.05934593/4000=.05862199로감소했고수렴증거가없어‘4000학습으로는부족할수있다’를반증가능한한정가설로등록했다. 재구성loss를alpha근거로취급하지않았다. exactsavedoptimizer/Torch/numpyRNG로6000회만추가,누적10000을새상한으로사전등록했다. 예전첫fit2000/상한3000과69추가fit2000의해석/수치를소급변경하지않았다. 75fit1≤60분,forecastprobe3,validationlosspass61≤등록61,계좌0;76예측62≤등록62,후보4/전체cap5(retry1포함),fit0. 설정각1,사이클각≤180분. 그대로유지한모델/입력/목표/allocator/seed/samples/fee/split/scaler로세번째D4설정을검증했다. 선별실패하면loss가더낮아져도네번째같은가족depthfit을반복하지않는조건을등록했다.
- **H2 검토후미선택:** 같은pairwiseMLP에과거완료거래일6features만추가. MS개발MDD개선/36노출대조선택효과가약한출발근거였으나35의MSrawIC−.018898/선택차이−.000422268,34의MSrawIC−.007780/선택차이음수였다. 72pairwiserank자체IC−.031206/선택차이−.000797494도음수다. 위험/노출개선이순차rank입력개선의근거가되지않아현재실행하지않았다. HGB와다른pairwiseobjective의입력ablation이라는실질차이는있지만지지근거는부족하다. 반증조건은2023H2일중/일별rawIC와top10−시장차이가모두양수인것. 예산은훈련fit2와mapperfit2를별도사이클로분리(각fit≤60분/각cycle≤180분),diagnostic127+calibration123원점,조건부전체계좌≤5/설정각1. 실제사용0.
- **H3 검토후미선택:** isotonic대신positive-slopeHuber returnmapper만변경. 72보정bias daily+.00064154/intraday+.00131698로크기오차는있지만rawIC와선택효과가음수다. 단조mapping은종목순서를수정할수없고,bias/MAE개선만으로선택우위를정당화하지못한다. 극단label이실패원인이라는outlier/nonlinear진단도없다. 고정Huber학습법변경이라는차이는있고계수를수동grid검색하는가설이아니지만현재지원근거가부족하다. 반증조건은2023H2오차개선뿐아니라양의순차선택효과확인. 예산mapperfit2≤60분/각cycle≤180분,cached125원점진단,조건부전체계좌≤5/설정1. 실제사용0.

H2/H3가모든조건에서불가능하다고주장하지않는다. 검토한구체적3가지에대한현재판단이다. 2024반복개발과이미본2025를blindholdout으로취급하거나2025에맞춘선택을하지않았다.

4. **실제결과·채택/기각.** 75preflight에서577train/62validation/scaler복원bit일치,고정8validationloss=.0586219914/4000checkpoint/optimizer·Torch·numpyRNG복원PASS였다. 실제새fit updates=6000,누적D4updates=10000≤등록10000,선택globalstep=10000,bestloss=0.04294732. 76판정 `{"basic": false, "pathA": false, "pathB": false, "screen_pass": false, "structuralcashskip": false}`. 훈련손실개선과독립계좌검증PASS는성과개선과별개다. 세번째D4기각시같은가족네번째depth실험으로계속하지않고다른두가설의구체적반증근거와함께한정검토정지판단을남긴다. 실제채택후보는이판정과추가검증없이승격하지않는다.

5. **정확한현재상태.** `PAUSED_AFTER_BOUNDED_FOLLOWUP_REVIEW`,phase `three_followups_reviewed_selected_branch_rejected`,전체성과연구목표미달,큰모델작업0,필수사용자조치/접근차단없음. 지속승인은유효하다. 종료조건판단은‘가설공간전체소진’이아니라‘검토한3개후속가지중실행한1개가실제기각됐고나머지2개의지원근거가부족하여현재이검토에서남은실행가지가없음’이다. 결과/한도/승인부족을정지이유로만들지않는다. 선정한가설의전과정을완료한후판정했으며제안만쓰고끝내지않았다.

## 학습경로·예산·보존과검증

D4초기67:actual2000updates/등록max3000/61.528초(+syntheticsmoke2updates별도 fit). 69:새fit2000updates/등록추가max2000/51.097초,누적4000. 75:새fit6000등록/실제6000,누적10000/새 등록cap10000. initialfit상한3000을누적전체상한으로소급해석하거나4000/10000이3000이하라고주장하지않는다. 각fitledger와training_log에새량과누적량을같이기록했다.

v4누적계좌156,fit34(보정·합성포함),ledger forecast_origin3748+별도Chronoscalibrationendpoint246. 새75의validationloss pass61회는추론원점/독립실험수에합치지않았다. 새로운성과계좌봉인4개/총봉인152개,새TARGETnumericmockschema60개,최대기록NAV오차$4.65661287308e-10. 76의future nan/extreme freshgenerator/allocator/action/target/fullnumericJSON불변PASS,independentrawarrays+kit평가식PASS,16기준+8기존D4계좌봉인재사용검사PASS/기준계좌재실행0. 실제등록·인증·제출없음. 계획calendar/time 고정검증이며미래스케줄삭제검사를주장하지않는다.

원본dataSHA `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`,보호10702파일변경/손실0,기존환경package set일치,69checkpoint/scaler/splitSHA일치. 기존75이전코드·checkpoint·결과·docs보존. 새파일과canonicalstate정정목록은 `changed_files_through76.json`,감사는 `preservation_through76.json`, `sealed_results_through76.json`, `execution_counts_through76.csv`이다. bar시각의미/시간대/조정/available_at/공개모델pretraining중복의미확인은유지했다.

## 재현·재개파일

가설/근거/예산: `cycles/74_supported_followup_review/hypothesis.json`, `cycles/75_D4_final_optimizer_budget/hypothesis.json`, `cycles/76_D4_final_budget_development/hypothesis.json`.

실행코드 `bounded_gap_optimizer.py --all`은완료파일이있으면fit/계좌를중복시작하지않고부분실행은spentledger보존후별도복구를요구한다. 실제예측/samples/mapping/목표/trades/cash/NAV/validation/completion은76폴더,훈련/optimizer/RNG/checkpoint는75폴더다. 아래명령은봉인자료읽기전용검사다.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/continuous_research_v4_20261003/resume.py --verify
```

후속판정 JSON `followup74_adjudication.json`,유일상태 `research_state.json`,정정 `pause_correction74.json`와수정전state사본을보존했다. [NAV그래프](../experiments/continuous_research_v4_20261003/plots/NAV_through76.png)는봉인된valuation.csv만읽어서그렸다. 운영코드는계속offline mock범위이고실전provider/분봉/인증/제출은미검증이다. 새외부앱·브라우저·자료조사·유료API·메시지·LLM경쟁의사결정사용없음. 전체Parquet/전체로그를대화에덤프하지않았다.
