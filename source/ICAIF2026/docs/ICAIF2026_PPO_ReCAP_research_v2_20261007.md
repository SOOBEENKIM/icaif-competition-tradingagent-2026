# ICAIF2026 PPO·ReCAP v2 연구 최종 보고서

**RESEARCH_COMPLETE_NO_QUALIFIED**. 실제 완료 기록 UTC 2026-10-04T08:39:10.678802+00:00. 파일명 20261007은 사용자가 지정한 종료 계획일이며 실제 종료일을 뜻하지 않는다. 새 연구의 입력 수정→PPO 두 seed→ReCAP 두 seed→원인 진단/H1→50:50 앙상블→실제 Qwen→선택 구성 재학습/2025 동결 확인→14-round 로컬 운영 검수→별도 reviewer 검수를 완료했다. 성과 적격 후보는 없다. 과거 V5 완료를 이번 연구 종료 근거로 사용하지 않았고 cycle27을 재실행하지 않았다.

## 실행 계약·환경·보존

두 전달 파일의 전문을 전체 읽고 새 폴더에 원문 그대로 보존했다. 지시문 SHA256 `34bc57846b33b7c2bc33cec45625fc0473e608aaa748869993e1ba3a522c3206`, 계약 SHA256 `a7bd96002f56bdd051011c39af1063622dabd7f63594a1630e731eb14bb7b2e0`. 원문의 DRAFT/미실행 표시는 전달 전 작성 시점 기록이다. 이번 실행 권한은 사용자의 새 직접 요청으로 적용했다. 과거 V5 예산은 합산하지 않았다.

macOS27.0.1 arm64/Python3.11.17/Torch2.14.1/SB3 2.9.0/Gymnasium1.3.0, CPU float32·2threads. MPS 가용성은 확인했지만 device 전환 실험은 하지 않았다. 기존 프로젝트 venv와 prototype/deps/Qwen 가중치를 읽기 재사용하고 새 다운로드·유료 API/GPU는 사용하지 않았다. Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`; 사용 전 파일 크기·SHA를 manifest와 대조했다. 원본 Parquet SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`, 실제 2021-01-04~2025-12-31/1255일/30종목. 2026 자료가 아니다.

`protected_manifest.json`의 **22,829개** 기존 데이터·kit·문서·분석/모델·prototype/의존성 파일에 변경·누락0. 데이터·이전 결과·V5 원장 보존. 원래 준비 배열은 Jan2024까지만이므로 새 `prepared_2021_2025.npz`를 만들었다. 변경 범위는 새 연구 폴더, 새 `pr_*` Ruflo 결과 폴더와 본 문서다. 파일별 목록/크기/SHA는 `changed_files.json`에 있다. 전체 원시 데이터·전체 로그·인증 정보는 대화나 reviewer 패킷에 덤프하지 않았다. 접근·권한 거절은 없었다.

## 구현·검증·실행

입력은 과거 완료140 core bars의 300특징과 과거 가격 기준 자체 계좌31값이다. `past_input_valid`, `execution_price_valid`, `valuation_price_valid`를 분리했다. 미래 가격·close 결측·volume 결측·전체 미래 결측을 바꾸어 새 입력을 재구성하는20검사와 실제 PPO/합성정책의44변조 검사가 통과했다. 실제 target forward 수는 선예약 일정과 별도 차감했다. 모델별 단독 계좌를 Ensemble에 재사용하지 않았다.

PPO는64→64 actor/critic, 512rollout/128batch/5epochs/lr.0003/gamma.99/GAE.95/clip.2,15daily-action episodes, seeds20261004/20261005 각200000실제steps. 초기각1950 gradient-update epochs. 마지막 불완전 rollout320step은 optimizer에 사용하지 않고 기록했다. ReCAP은각seed의기본체크포인트에서3개 국면을 독립 fine-tune 각30000steps(각tail304폐기), train-only3→16→3 supervised gate1000updates/별도fit. 비영 파라미터차이와 상태별 gate 변화를 저장했고 `theta0 + sum(alpha_j*d_j)`의 actor 파라미터를 합성했다. 단순 출력 평균이나 미래 NAV 최적선택을 ReCAP으로 부르지 않는다. Ensemble은 별도로 현금 포함31목표를50:50 결합했다.

ReCAP 국면은2021-01-04~06-09,2021-06-10~09-02,2021-09-03~2023-12-29; 유효episode39/45/469. 전체 훈련기간의 offline reference를 사용하는 양방향CUSUM kappa.5/h8/min60validdailyrows/max3이다. scaler maxdate2023-12-28, 초기 마지막 reward2023-12-29. 최종 선택 PPO만2021~2024로 같은 고정200000step 절차를 다시 학습했다. 별도 online adaptation·2025 tuning·seed 변경·holdoutcheckpoint선택·fold CV를 수행하지 않았다.

초기1M USD/long-only/각종목 **목표**≤.30/주식합≤1/매수+매도총금액.001비용, 최초매수포함. 비용 후 목표를 만족하는 NAV root를 계산한다. R1만결정하고 나머지실제수량HOLD. HOLD기간 가격변동으로 관측비중은 .30을넘을수있으며 target검사와 구별한다. B0는이자없는현금, B1은첫유효R1 한 번1/30매수후실제수량보유다. 매일동일비중재조정이 아니다.

2024연간1755/2025연간1741대용구간, 각Jan/Apr/Jul/Oct 첫15실제거래일은105/105/**102**/105. 불리한조기폐장일을빼105를강제하지않았다. Sharpe는구간수익의평균/표본표준편차×42이며 일별수익×42가 아니다. 야간 nextglobalcoreopen·마지막현재close와일별마감점, 시간순중복제거MDD를 사용했다. 연간 연속계좌와4개의초기화창을합산하지않았다.

35corebar이내의과거완료종가만쓰는NAV carry정책을성과조회전에등록했다. 정상금융계좌에서 start quote carry는0이었다. 실제과거입력누락은HOLD, 체결가누락은별도실패, 한도초과보유평가불능은INCOMPLETE_VALUATION이다. 후자는합성fixture에서실제엔진으로재현하고지표를null로남겨채택에서제외했다. 미래fill/누락수익0처리는없다.

원시가격 감사76계좌·29,070round와 원장 별도 math.fsum 계산77계좌·29,084round PASS, 최대차이4.6566e-10USD. 두합성가격fault는원시가격감사에서제외, 평가불능1계좌는산술성과검사에서제외한다. 계좌79는금융비교73+초기smoke2+OPS14 1+restart1+결측fixture2이다.

|기간|전략|seed|순수익 %|Sharpe proxy|MDD %|평균 turnover|비용 USD|
|---|---|---:|---:|---:|---:|---:|---:|
|2024_annual|B0|0|0.0000|0.0000|0.0000|0.000000|0.00|
|2024_annual|B1|0|24.7690|1.8026|9.5549|0.000569|999.00|
|2024_annual|Ensemble|20261004|11.8526|0.7663|12.0622|0.079729|148,027.00|
|2024_annual|Ensemble|20261005|14.2356|0.9643|10.2174|0.078505|153,455.44|
|2024_annual|PPO|20261004|11.7196|0.7698|11.9961|0.077847|144,623.29|
|2024_annual|PPO|20261005|14.0747|0.9519|10.3095|0.076589|149,453.81|
|2024_annual|ReCAP|20261004|11.6780|0.7436|12.3733|0.083099|153,963.37|
|2024_annual|ReCAP|20261005|14.0799|0.9554|10.1557|0.081979|160,304.27|
|2025_annual|B0|0|0.0000|0.0000|0.0000|0.000000|0.00|
|2025_annual|B1|0|19.0085|1.0432|20.8540|0.000574|999.00|
|2025_annual|PPO|20261004|-1.6027|0.0195|24.0960|0.077200|132,299.91|


2024 주seed four-window 평균 로컬 순위 PPO2.6875, Ensemble2.7500, ReCAP2.7500. 각패널은B0/B1/해당후보3개·동률평균순위이며 공식대회순위가아니다. 세후보 모두B1보다좋은창0/4, 연간수익/Sharpe/MDD/보조seed조건에미달했다. 단일창이나seed만보고채택하지않았다. 최종2025 PPO는창평균수익조건만통과하고순위개선1/4·연간위험/수익미달이다.

정책학습량 증가가 성능개선을 보장하지 않았다: 같은Jan15일의이전32768step prototype은+0.7025%, 새주seed PPO는+0.0807%, B1+1.0469%. ReCAP·Ensemble의연간개선도B1과의격차를해소하지못했다. 주seed PPO평균주식노출94.98%(B1 100%), 관측최대종목비중31.68%(HOLD중drift), 연간수수료144623USD가큰비용부담이다. 같은수량경로에서비용현금만환급하는진단수익26.1819%는비용의크기를보이지만 **무비용 정책 재실험/종목선택력 증명은 아니다**. 추가가설H1 하나는자체과거가격비중과목표의L1거리<.05이면HOLD였으나실제행동·지표가모두동일하여효과0/미채택이다. 같은가설문턱·이름·seed를재탐색하지않았다. B2진단은실행하지않았으며노출효과를분리해알파라고주장하지않는다.

Qwen 개발old60회모두normal, new60회중normal4/strictJSONfallback56. 네창수익은숫자부모와동일하여둘다미채택. new의56회는JSON뒤마침표였다; parser를성과조회후완화하지않았다. 해당4창의등록위험threshold초과0일이므로정상응답만으로위험반응성을입증하지않았다. 동결후운영fixture는2024-08-06의완료과거vol1.2885%>trainp90 .9243% 입력을고정old/new에각1회적용했다. old는normal/HIGH_VOLATILITY, new는normal문자열뒤마침표로fallback. 별도실제query경로의주입TimeoutError1회가numericfallback으로연결됨을검사했다. 실제generation122회(개발120+fixture2)와주입실패시도1회는구별한다. 후보/설정/채택은바꾸지않았고최종2025는LLM없는PPO다. 실제timeout·실제위험cap의추가성과는입증하지않았다.

## 독립 검토·운영·예산

기존Ruflo/Codex어댑터의실제worker14회, peak동시2, 최종별도2reviewer approve/digestbound. 초기source/운영검토8개거절사항을수정·보존했다. reviewer는제한된소스/생성집계/hash를검토했고, 원시Parquet·checkpoint를직접재생했다고주장하지않는다. 12file패킷제한의기동전spec실패1건은actualworker0이었다. dispatch가없음을확인하여미사용2slot과compute만정산했고실제실패시도는환불하지않았다. 기록은 `unstarted_reservation_reconciliation.json`. 실패prepare1건과실패가격감사1건을원본로그로남겼고새fit실패0이다. 일부NumPybool직렬화의False문자열은원본보존후canonical감사로정정했으며지표·판정은바꾸지않았다.

선택구성의14round를실행한뒤별도interpreter7+7재시작이연속상태와일치했다. 실행전durablePENDING후실제processexit·UNKNOWN은재시도하지않고14중복을차단했다. 목표2payload의Draft202012/kit semantic과deadline동시각거부,나머지12실제수량HOLD,zeroTARGET현금화구별을검증했다. placeholder는로컬schema용이며실제인증이아니다. 실제broker의execute~ACK사이장애정산·실계좌조회·서버무제출HOLD·실제timeout은미검증이다. 강화후supervisor는최종source검토만했으며완료작업을다시실행해검증했다고쓰지않는다.

정산후fit **11/24**, 계좌 **79/128**, rollout밖policyforward **3620/20000**, Qwen과금시도 **123/480**(실제generation122/주입실패1), actualworker **14/16**, science 예산차감 **1928.601112/21600초**(약31.14분; reviewer개별walltime도보수적합산). 예약은실행전차감,science는완료후실측/보수적wall로정산한다. 초기부터final용5400초/fit10/account24/Qwen330/worker2 및forward5000을개발에서보호했다. 미정산compute0/활성학습·LLM·worker0으로종료한다. 전체deadline2026-10-07 09:00UTC이내이며추가등록·업로드·외부메시지·새주가수집·hostedtradingAPI0.

## 근거·한계·재현

[ReCAP 원논문](https://arxiv.org/html/2606.00143v1)의정책벡터·상태gate·파라미터합성아이디어를차용했다. 본구현은외부VIX없는과거주가vol/corr/trend,훈련기간offlineCUSUM,supervisedgate,동결library·merge/onlineadaptation없음의변형이다. 전체continual/RLgate재현이아니다. [저자최소코드](https://github.com/Dumail/ReCAP)의사후segment NAV비교selected_values 경로와yfinance fallback을실행하지않았다. 읽은공개source2파일의SHA/URL은sources/manifest.json,대응은paper_to_code.csv. 웹도구와공개source읽기만사용했고Safari/ChromeGUI는사용하지않았다.

[규칙](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/rules.md)·[평가](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/evaluation.md)와로컬starterkit의schema/schedule을기준으로검증했다. label=ET시작/+60completion/09:09cutoff/hourlyopen체결은 **연구 가정**이다. provider의bar의미·실제available_at·가격조정/수정정책·공식1분체결/16:00평가를확정하지않는다. 2025는이전연구에서관찰된자료로완전blind가아니다. Qwenpretraining중복도미확인이다. 역사적가상연구는완료했지만대회채택·실전운영준비는미완료다.

재현 산출물:comparison.csv/ablation.csv,2024·2025 annual/four-window NAV PNG,accounts/*/rounds.json/CSV·valuation_points,실제Qwenrequest/response/latency·failure로그,modelmetadata/checkpoints,calendar·forward schedules,chronological_fit_audit.csv/future_mask_tests.json/policy_future_tests,independent_verification.json/raw_quote_verification.json,final_freeze.json,pr_final_review.json,execution_ledger.json/research_state.json. 아래는새학습·계좌없이저장결과를다시검산하는명령이다:

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/ppo_recap_research_v2_20261004/independent_verify.py
```

실행경로는continuation.py→run_cycle.py→driver.py이며terminalcycle폴더는재실행을거부한다. 과거성공job을fresh실험으로표시하지않는다. 추천가능한모델은없으며남은예산을효과없는반복튜닝에소진하지않는다. 다음연구가필요하면거래회전율을학습목표에서직접제한하는단일요인을새기간/계약으로검토할수있으나이번2025결과로재튜닝하지않았다. 실제운영에는공식input/asof·provider시각/조정정책·계좌HOLD/장애정산계약확인이남는다.

### 완료 후 science 회계 범위 확인

등록된 compute 및 worker별 walltime 합계는 1868.601112초다. fit/gate·Qwen·replay·등록 검증 및 실패 검증은 이 원장에 포함된다. 일부 최종 SHA/보고서 작성 확인, 첫 메타 프로세스 검증 오류, 완료 후 읽기 전용 증거 추출은 별도 타이머가 없으므로 전체 소요를 모두 계측했다고 단정하지 않는다. 이에 미계측 메타 검수용 보수 allowance 60초를 별도 차감하여 예산차감은 1928.601112초로 정정했다. allowance는 실제 측정 시간이나 새 실험이 아니다. fit11/account79/forward3620/Qwen과금123(실제122+주입1)/worker14는 변하지 않았다. 근거:science_scope_clarification.json.
