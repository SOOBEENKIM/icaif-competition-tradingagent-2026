# ICAIF2026 실행 후 최종 근거 검토: 63–73

**성과 우위를 확보하지 못했다. 현재 상태는 `PAUSED_NO_SUPPORTED_NEXT_HYPOTHESIS`이며 전체 연구 목표 달성을 뜻하지 않는다.** Mac 접근 복구 후 기존 결과를 중복 실행하지 않고 실제 후속 학습·예측·계좌 검증을 완료했다. 지속 승인은 유효하며 사용자 추가 승인이나 필수 접근 조치는 필요하지 않다. 아래는 실행된 결과와 현재 허용된 정지 조건에 대한 판단이다.

1. **실제로 변경·실행한 것.** 63/65는 Sundial 입력140→280 및 raw→log를 각각2023H2 125일에 검증했다. 총381원점/3810sampling batch, fit·계좌0; 사전rank 조건에 탈락하여64/66은실행하지않았다. 67/68은 Diffusion-TS를 같은DDPM/fullloss로 유지하며 30종목 open/close가격을 공동gap/body 전이로 바꿨다. 학습577/내부검증62, 실제2000updates와합성2updates, fit2, 미래변조3원점, 개발예측62원점/4계좌. 69/70은 같은데이터·scaler·loss·학습률에서 optimizer 및Torch/numpy RNG를 복원해2000회 추가학습했다. fit1/3검증원점/62개발원점/4계좌이며 총4000updates의새checkpoint를 실제평가했다. 69 등록은68결과를본후이고 근거는2023Q4학습곡선이었다. 첫fit의3000상한을사후변경하지않았다.

   71은 새로운within-date pairwise ranking 목표로 작은53→32→16→1 TanhMLP를실제학습했다. 2021–2022Sep에label이완료된332원점학습,2022Q4 62원점내부검증, 경계전체purge, 관련일중/다음거래일목표와30종목을같은fold에뒀다. 두target를조건feature로구분한공유scorer하나이며435종목쌍을독립표본이라고하지않는다. AdamW lr0.001/weightdecay0.01,60epochs/2520updates, syntheticfit2updates포함fit2; 내부검증최선epoch1을선택했다. 최종epoch60의valpairloss0.70312는최선0.69291보다나빴다. 72는2023H1 123쌍원점의increasingisotonic mapper2개를fit하고2023H2 125원점+2미래변조를검사했다. 73은사전순차rank 조건탈락으로0계좌/0추론/0fit이다. rawrankscore는확률이나수익률이아니며 mapper값은경험적조건부수익추정치다.

2. **같은 기간·비용의 비교.** 반복사용한2024Jan/Apr/Jul/Oct 각15거래일계좌평균이다. 09:09ET past-only결정, 다음실제거래일첫hourlyopen까지보유, 마지막날dailyclose평가, fee0.1%/초기거래비용포함/마지막강제청산없음. 공식1분체결복원이아닌hourlyproxy다. Sharpe42와회차표본표준편차, dailyclose는MDD점에만추가했다. B2는최초25%주식후수량유지로항상25%가아니다.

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

   MG/MS는개발경로B를통과했지만이미동결한다른2024/이미본2025스트레스에서우위가재현되지않아승격하지않았다. 현재승격후보0이다. Pairwise/Sundial입력변형은미실행성과를0수익으로만들어표에넣지않았다.

3. **예측력과 노출·불확실성.** Sundial280의raw140대비 IC차이+0.00913의10일block CI는[−0.01973,+0.03580]로0포함이며rawIC도−0.00083이다. lograwIC−0.00878도양의조건을못충족했다. 새pairwise후보의독립2023H2순차진단은다음과같다.

| 목표 | 2023H2 평균 rank IC | 10일 block 95% CI | top10−시장 수익 차이 |
|---|---:|---|---:|
|intraday|-0.02477|[-0.06814, 0.02623]|-0.03494%p|
|daily|-0.03121|[-0.06909, 0.01845]|-0.07975%p|

   CI는30종목행을독립으로취급하지않은10일연속block/200회bootstrap이다. 음의점추정과시장대비선택열위,0을포함한IC구간을양의예측력근거로해석하지않았다. D4의내부손실은2000→4000에서0.07525→0.05862로낮아졌지만개발수익은−0.8340%→−1.2502%로악화했다. 따라서이설정의투자후보를기각한다. 짧은학습이수렴했다고주장하거나diffusion방식전체가열등하다고결론내리지않는다. D4노출은78.42%→54.95%,turnover는2.1457%→1.6810%로줄었으나수익선별에는실패했다. 원본bar의시작/종료·시간대·조정·available_at·공개모델pretraining중복은여전히미확인이다.

4. **채택/기각 이유와 다음 단계 판단.** D4두checkpoint는고정basic/A/B를모두못통과했다. Pairwise의일중과다음거래일rawrank/선택차이모두음수여서사전조건에따라계좌를생략했다. 원래목표분해HGB/market-context/Ridge 세변형, Chronos실제보유기간/보정변형, Sundial위험점수/seed 안정성/입력변형, D1/D2/D3와D4의실제실패를함께검토했다. **현재 데이터와결과에근거하여등록할구체적후속가설이없다.** 작은gate·수수료·seed조정이나재구성loss감소만을근거로무기한fit을반복하지않는다. 이는모든가능한모델의실패를증명했다는뜻이아니며새로정당화할목표·입력·전략가설이생기면동일지속승인과사이클한도로재개할수있다. 현재미실행다음실험을실행중이라고표시하지않았다.

5. **실행 상태·필요한 조치.** 실행중모델0개, 마지막실행세션모두exit0. 성과연구목표미달/승격0으로일시중지했다. 사용자가승인한instruction.txt의‘실행 가능한 후속 가설 부재’정지조건에대한현재증거기반판단이며준비완료·회차종료·등록한도소진·접근차단·승인부족때문에멈춘것이아니다. 새회차승인은필요없고사용자필수조치는없다. canonicalstate를갱신하고수정전사본을보존했다.

## 실제 검증·예산·보존

v4누적152전체계좌=148봉인성과계좌+과거replay2+합성accountsmoke2,33fit(보정/합성포함),3683 ledger prediction_origin+forecast_calls와별도Chronos보정endpoint246회. 독립실험수로혼동하지않는다. 모든사이클의실제계좌/fit이등록된작은상한및36계좌/2fit이하임을검증했다. 68/70은각4/5계좌,69는1/1fit,71은2/2fit,72는2/2mapperfit이다. 63/65/71/72/73계좌0. 두큰모델동시실행0. 전체raw재실행이나2025재조정없음.

봉인148계좌SHA·등록코드112항목PASS, 독립rawarrays와starterkit평가식PASS, 최대기록NAV오차$4.6566e−10, 저장TARGET543개의numericmockschemaPASS. fresh미래nan/극값변조에서predictor/allocator/행동/목표가불변임을검사했다. 70에서는fullmockdecisionJSON까지직접불변을검사했고72는numericweights/전체결정dict불변을검사했다. 계획calendar/timestamp고정범위로서미래일정삭제까지검증했다고하지않는다. 실제등록·인증·제출은0회다.

원본SHA `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`,보호파일10702개변경/손실0,기존model환경package set일치. Python3.11.17/Macarm64,새envtransformers4.40.1와기존Torch2.14.1의읽기전용참조를유지했다. 완전격리env라고하지않는다. 69checkpointSHA `4fd29f7b84a2edbfe360381fa53533d00f233a9fb54db0bc982ea0b067a6e306`,71checkpointSHA `519b1fe18e10cbe7c4a05955fa90a93abcc4a2cde73b45e21836eef967f6becc`. 상세모델/공식소스revision·data/split/scaler/codeSHA와관찰/공식설명/가정/미확인의구분은[63–73검증체크포인트](ICAIF2026_cycles63_73_20261003.md),[준비검증](ICAIF2026_readiness_final_recheck_20261003.md)에있다. 새브라우저·외부출처·외부시장자료·유료API·외부메시지·LLM경쟁판단은사용하지않았다.

## 산출물·재현

- 실행코드: `experiments/continuous_research_v4_20261003/diffusion_gap_continuation.py`, `pairwise_ranking.py`.
- 실제data/split/checkpoint/시계·예측/목표·거래·NAV·독립검증·봉인: `cycles/67_*`–`73_*`와각hypothesis/completion。
- 누적실사용CSV: `execution_counts_through73.csv`; 검증 `sealed_results_through73.json`; 보존 `preservation_through73.json`; 변경목록 `changed_files_through73.json`。
- 현재판단근거: `research_evidence_review.json`; 유일현재상태 `research_state.json`。
- [NAV그래프](../experiments/continuous_research_v4_20261003/plots/NAV_through73.png)는봉인된valuation.csv만읽어그렸다.

이미완료된driver를실행하면새fit/계좌를시작하지않는다. 완료파일을삭제해서재실행하지않고부분실행은spentledger와savedoptimizer를보존해별도복구등록으로처리한다. 다음명령은봉인자료읽기전용검사이며미등록실험을시작하지않는다.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/continuous_research_v4_20261003/resume.py --verify
```

보고서검토코드 `evidence_review.py`도추론/학습/계좌를수행하지않는다. 파생감사코드 `audit_current_cycles.py --through 73`은이검토이전실행체크포인트상태를IN_PROGRESS로기록하므로검토후현재정지판단을보존하려면다시 `evidence_review.py`를실행한다. 전체Parquet나전체로그를대화에덤프하지않았다.
