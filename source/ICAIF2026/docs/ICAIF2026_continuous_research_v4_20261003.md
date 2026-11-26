# ICAIF2026 v4 실행·검증 보고서

Mac 접근과 실제 실행 연결이 복구되었고, **오프라인 모델 비교·재현·mock 운영 준비는 완료했다. 성과 기준을 넘어 승격할 전략은 아직 찾지 못했다.** 전체 연구의 성공이나 실전 준비 완료를 선언하지 않는다. v4 실제 계좌 실행은 총 100개(성과 96, 역사 replay 2, 합성 smoke 2), 새 fit 8회(보정 6, diffusion 합성 1·실데이터 1)이다. 기준·mock·smoke를 모두 포함했으며 각 사이클은 36계좌/2fit 한도를 지켰다. 등록·실제 제출·외부 메시지·유료 API·LLM 경쟁 의사결정은 0회다.

이 보고서는 이전 데이터 준비 보고서의 ‘이번 위임은 학습/실험하지 않음’과 ‘미확인 정책 때문에 성과 실행 0’에 대한 **후속 범위 수정**이다. 완전한 지속 승인 지시문은 [instruction.txt](../experiments/continuous_research_v4_20261003/instruction.txt)에 보존했다. SHA256 `4f3e0dc900b2fbad35e1dd9289d2211b9db8b712b4eaeb34e6c05742a57bf6c9`. 원문·과거 결과를 수정하지 않았다. Mac 단절 당시 작업을 다시 학습하지 않고 cycle32의 완료 checkpoint/2000 updates를 확인해 이어갔다. OS `ps`는 권한 제한이 있었으나 이후 실행 도구의 종료 코드 0과 완료·봉인 파일을 사용했다. 현재 필요한 사용자 조치 없음.

## 1. 환경·데이터·코드 버전

macOS arm64, Python 3.11.17. 기존 `.venv-model-comparison`: numpy 2.4.6, pandas 3.0.6, torch 2.14.1, transformers 5.18.0, Chronos 2.3.2. 기존 package set는 v3 lock과 같음을 재검증했다. 새 `.venv-generative-v4`는 transformers 4.40.1/tokenizers 0.19.1/huggingface_hub 0.24.7를 자체 설치하고 기존 torch/numpy 등을 읽기 전용 `.pth` overlay로 참조한다. **완전 독립 환경은 아니며 이 새 환경에서 Chronos를 실행하지 않았다.** 실제 manifests와 코드 SHA는 각 cycle의 hypothesis/provenance에 있다.

원본 `data/raw/hourly_market_data_2021_2026.parquet` SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`. 263,001행·10열·30종목, 실제 기간 2021-01-04 09:30~2025-12-31 15:00, 2026 관측 없음. 실제 timezone metadata 없음. 기존 실행 notebook과 Python audit를 재사용했으며 이번에 동일 원본을 광범위 재실행하지 않았다. 결측·중복·비양수/비유한 가격·OHLC 관계 위반 0. 모든 close==adj_close는 관찰 사실이며 조정 정책의 증명이 아니다. 관측 timestamp×30 격자에 1,149 부재, 65 timestamp 일부 종목 누락; 예외14:30/15:30 56행 보존. XNYS calendar implementation 4.13.2와 1,255 날짜가 일치하고 10조기폐장 날짜가 일치하지만, vendor의 bar 정책은 여전히 미확인이다. 구체 집계·실행 notebook은 [기존 최종 점검](ICAIF2026_readiness_final_recheck_20261003.md)과 `reports/readiness_delegation_recheck_20261003/`에 있다.

kit 로컬 버전 1.0.0, manifest 기록 commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`; 프로젝트/kit Git metadata가 없어 원격 commit 동일성은 확인하지 못했다. 실제 로컬 파일 hashes를 사용했다. 기존 보호 파일 **10,702개 모두 hash 일치**, 데이터 무변경, 기존 model package set 일치: `preservation_after.json`. 새 파일/환경 목록은 `changed_files.json`.

## 2. 고친 시계·경계·독립 검증

의사결정은 첫 회차09:09 ET, 나머지는 공식 마감1분 전이다. 완료/가용한 과거 bar와 계좌 수량·현금·과거 close로 allocator가 목표를 확정한 뒤 executor만 실제 미래 실행 가격을 읽는다. completion/asof/availability/execution은 각각 기록한다. 원본 bar를 시작시각·60분 완료로 가정한 hourly proxy이며 공식1분봉 체결을 복원한 것이 아니다. 실제 가격관측 metadata가 보증하는 시계로 표시하지 않는다.

MG/MS의 nominal2023 보정에서 classifier cutoff 이전 origin 한 task(30종목)를 각각 purge했다. 이전 리뷰60행은 2022/2023 경계 전체이고 이번2023 mapper에서 각각30행 제거했다. classifier 자체는 보존하고 downstream calibration만 다시 fit했다. 실제 entry는 첫 daily open, 종료는 다음 실제 거래일 first open, 마지막 날 실제 평가 close; July3 조기폐장 보유 종료를 July5로 잘못 이동시키지 않았다. B2는 최초25% 매수 이후 수량 유지하여 비중이 drift한다.

과거 입력/수량/현금/seed를 고정하고 raw 미래 bar·체결 가격을 삭제 또는 extreme으로 변조해 fresh forecast·action·target·snapshot 불변을 검사했다. MG/MS와 G1/D1 전체 결정 경로 PASS. MC는 동일 실제 input hash/endpoint/seed/frozen checkpoint를 확인한 cache 검증 범위이다. cycle32 자체의 ‘future mutation’은 같은 past-only 배열을 재사용한 모델 인터페이스 검사에 한정되며, **cycle33의 진짜 raw-array 변조 검사가 이를 보완했다.** 과거 기록은 그대로 남기고 이 설명을 correction으로 추가했다. JSON encoder는 숫자 weights를 직렬화하므로 동일 target에서 동일 payload를 만들며 cycle40에서 공식 schema를 통과했다.

독립 원본 배열로 거래·수수료·현금·주식 수량/NAV·일별close·target endpoint를 대조했다. 96개 성과 계좌 파일 seal PASS, NAV/ledger 최대 오차 USD 4.66e-10. 로컬 kit evaluator의 네 지표와 일치한다. 산술 검증은 예측력의 증명이 아니다. 기본 비용0.1%, 초기 매수 포함, final 강제청산 없음, hourly Sharpe 표본 std×42, dailyclose는 추가 return 회차가 아니다.

## 3. 실제 모델 비교와 채택/기각

아래 수익률은 15거래일 창의 평균이며 연간 수익률이 아니다. MDD는4창 최악, turnover는 gross/pretradeNAV의 회차평균을 창별 평균했다. 개발 창은 이미 반복 사용한2024-01/04/07/10 첫15실제거래일이다. 같은8후보 집합 순위는 `cycles/33_generative_comparison/same_set_ranks.csv`에 있다.

| 후보 | 평균 비용 후 수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover |
|---|---:|---:|---:|---:|
| B0 | 0.0000% | 0.000 | 0.0000% | 0.0000% |
| B1 | -0.4040% | 0.280 | 5.6087% | 0.9584% |
| B2 | -0.1011% | 0.243 | 1.4032% | 0.2398% |
| D1_DiffusionTS | 0.1844% | 1.004 | 5.3716% | 1.6477% |
| G1_Sundial | 0.2674% | 1.402 | 4.7432% | 3.0262% |
| MC | 0.2634% | 1.030 | 4.7663% | 3.9632% |
| MG | 0.4207% | 1.911 | 1.2652% | 0.3680% |
| MS | 0.3761% | 1.770 | 1.0175% | 0.5401% |

MG·MS는 개발 기본+A 기준을 통과했다. G1·D1은 개발A/B 실패: G1의 수익 차이는 매우 작고 MDD20% 개선에 못 미쳤으며 D1 MDD는 MC보다 악화했다. G1은 pinned Sundial128m TimeFlow/flow matching zero-shot, context140·20samples·seed20261003, CPU 선택(MPS 실측 가능했지만 더 느림). official embedding은140을144로 내부padding하고 mask로 비관측 처리했다. independent channel 생성이므로 open/close·종목간 joint 분포 주장은 하지 않는다. sample별 endpoint/entry−1을 평균했으며 미래 실제 entry가격을 분모로 쓰지 않았다.

D1은 공식 Diffusion-TS conditional infill DDPM, d_model64/heads4/encoder2/decoder2, batch8, lr1e−4, T100, fast20steps,16samples. 실제 train-only log-price scaler/140past×60channels, 출력capacity8이지만 실제 endpoint5/7/8을 mapping하고 초과 출력은 평가에서 제외했다. 미래 슬롯은 zeros+false mask로 모델에 실현 미래를 주지 않았다. 실제2000updates(74.37초 CPU), 내부validation best1900/loss0.07024, finite gradient·parameter change·checkpoint복구 PASS. train582개/내부2023Q4validation62개 sequences; 수렴·일반화 성능 입증은 주장하지 않는다. checkpoint hash `88e7f12715652a62b345fe17152932023e2424e3e48b9f0d4c681cc2813ec916`.

공식 source pins: Sundial GitHub `3ef03b8c3804f64a506e57101a173470040aaece`, HF `3212e42564493f520593e5414af4367fc4b49226`; Diffusion-TS `566307e6cf2d8095e58de4c6e3a6ae965b69b5b5`. remote model Python을 실행 전에 읽고 local pinned weights를 사용했다. Sundial fine-tuning은 하지 않았다. 사전학습과 평가 데이터 중복은 미확인이다.

### 순차 원점수와 노출 대조

FoldA2021classifier→2022H1cal→2022H2, FoldB2021–22classifier→2023H1cal→2023H2. 각날30종목/관련target을 시간fold에 묶고 boundary를 purge했다. AUC/Brier/bins/선택군−시장·bias/MAE를 CSV에 저장했고 날짜10일block bootstrap200draws로 IC CI를 점검했다. 행 수를 독립 trial 수로 쓰지 않았다.

FoldA: MG AUC0.5167/IC0.0070(CI−0.0387~0.0446), MS AUC0.5001/IC−0.0078(CI−0.0394~0.0256). FoldB: MG AUC0.5036/IC0.0044(CI−0.0312~0.0327), MS AUC0.4915/IC−0.0189(CI−0.0502~0.0109). **안정된 종목 예측력이 입증되지 않았다.** FoldA mapper 상한은 MG음수/MS0.0213%로 비용보다 작아 추가 full account를 생략했다.

동일 source TARGET일/당시 제출 stock budget를 전30종목 EW로 분배한8개 counterfactual: MG EW−0.0290%, MS EW+0.1465% 대 원후보+0.4207%/+0.3761%. 개발에서 선택 효과가 보이나 실제 drift/fees/turnover까지 완전히 일치시키지는 않았고 source의 인과적 계좌 경로에 조건부인 대조다. 보수적인 completion+60분 availability는 실제120개 fresh MG/MS prediction/target 모두 동일했다. 매일09:09 전략에서는 다음날 충분히 지난 과거bar를 쓰기 때문이며, 이 특정 지연 PASS가 모든vendor 정책에 대한 강건성을 보장하지 않는다. 입력/결정 동일성을 순차검증해 계좌를 불필요하게120회 재실행하지 않았다.

### 동결 후 한 번의 스트레스: 이미 본 자료

동결2개/checkpoint/code/data hash는 `frozen_candidates.json`. 별도2024-03/06/09/12와 이미본2025-02/05/08/11 각4창을 동일 config로24계좌씩 단한번 실행했다. 이 자료는 blind holdout이 아니고 결과를 보고2025용 재선택/fit하지 않았다.

2024 별도창:

| 후보 | 평균 비용 후 수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover |
|---|---:|---:|---:|---:|
| B0 | 0.0000% | 0.000 | 0.0000% | 0.0000% |
| B1 | 1.0392% | 1.449 | 3.7795% | 0.9514% |
| B2 | 0.2600% | 1.428 | 0.9456% | 0.2380% |
| MC | 1.1863% | 1.889 | 3.5996% | 3.9969% |
| MG | 0.2307% | 1.723 | 1.8559% | 0.3013% |
| MS | 0.5423% | 2.865 | 1.3240% | 0.3005% |

2025 이미본 스트레스:

| 후보 | 평균 비용 후 수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover |
|---|---:|---:|---:|---:|
| B0 | 0.0000% | 0.000 | 0.0000% | 0.0000% |
| B1 | 0.9888% | 1.440 | 4.7452% | 0.9514% |
| B2 | 0.2474% | 1.381 | 1.1930% | 0.2380% |
| MC | 0.7691% | 1.134 | 4.7667% | 3.8149% |
| MG | -0.6048% | -0.663 | 2.8253% | 0.5693% |
| MS | 0.1944% | 0.130 | 3.4047% | 0.8083% |

MG/MS 개발 우위가 유지되지 않았다. MG2025음수, MS2025양수라도B2/MC보다낮다. 두 후보는 **동결된 연구 아카이브이며 운영 승격하지 않음**. 이후 2024개발 비용 가설로만 MC거래 빈도를2/5sessions로 바꾼8계좌를 추가 실행했다(기존 다음날 예측을 그대로 써 긴 실제 보유와의 target mismatch도 명시). 둘 다 기본조건 실패:

| 후보 | 평균 비용 후 수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover |
|---|---:|---:|---:|---:|
| MC_every2 | -0.1155% | 0.511 | 4.0605% | 2.1693% |
| MC_every5 | -0.4939% | -0.974 | 2.8781% | 0.7461% |

cycle27 upperbound0.049431%<매수비용0.1%로 cash에서 최초매수 불가능한 preflight를 남겼고 같은실패를 반복 실행하지 않았다. 보정 계수의 작은 변경으로 성과를 강제로 만들지 않았다.

## 4. 공식 형식 최소 mock agent와 미확인

MarketPacket+AccountSnapshot→past-onlypredictor→allocator→numeric30weightsvalidator→mockreceipt/reconcile, atomic single state writer/restart checkpoint를 연결했다. 역사자료14/105회차의 계좌replay2개와 미래공식일정119회차의 **시간/schema mock만** 구분했다. 과거데이터를2026 실재자료로 이름만 바꾸지 않았다. ET/KST는 aware timezone 변환; 첫09:09/22:09(10월), 나머지deadline1분전. 실행은 ET09:30/10:30…15:30 공식 clock mock이며 역사hourly 가격grid는 동일한 분봉 실행으로 주장하지 않는다.

나머지6회차는 의도적 미제출로 수량을 유지한다. HOLD_SHARES는 null target/비용0이고 allzero는 전량매도이다. invalid first in-window 소비, 중복/재시작 재실행금지, deadline equality rejection을 테스트했다. cycle40의 missing/stale/model failure는 처음에는 정의한 정책이었으며 cycle41에서 실제 fault injection/회복과 HOLD/allzero 합성2계좌를 실행해 보완했다. 계좌·시장 available_at은 fixture이며 실시간 전달 지연을 측정한 것이 아니다. 테스트team placeholder만 사용했고 인증·외부submitclient는 호출하지 않았다.

[competition99](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab)는 이번 web reader에서도 접근 오류였다. 이번에는 **web.run 읽기 도구**를 사용했으며 Chrome/Safari를 실행하지 않았다. 이전 Codex내장브라우저(IAB)로 확인한 사이트 기록과 이번 다시 읽은 [공식 rules](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/rules.md), [외부자료/LLM정책](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/llm_and_external_data.md), [Sundial](https://github.com/thuml/Sundial), [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS)를 구분해 사용했다. 신규 source조회는 사용자 지정 공개모델과 공식규정, 달력구현에 한정했다.

관찰: naive timestamp/OHLC/panel/hash/actual logs. 공식 설명: 숫자30weights·cap.3·sum≤1·0.1% grossfee·회차마감/최초attempt소비·14/105일정. 연구 가정: raw ET/start+60min, open executionproxy, earlyclose coregrid. 미확인: raw bar의 의미·vendor available_at/revisions·split/dividend조정·실시간feed/공식1분가격·공개모델 pretrained overlap·LLM허용목록의 비LLM시계열모델 적용/eligibility. dot/LLM은 의사결정에 연결하지 않았다. 실전 제출 전 확인할 항목이며 오프라인 검증을 완료한 것과 다르다.

## 5. 재현·재개와 다음 실험 하나

이미 완료한 결과는 `resume.py --verify`로 seal/count/state를 읽어 검사한다. 동일계좌/fit를 다시 시작하지 않는다. 예전cycle29driver는 등록시 모든 top-levelPython파일 map을 고정해 후속파일이 추가된 뒤 직접재호출하면 identity assert가 날 수 있다. 코드원본을 덮어고치지 않고 새resume검증기에서 **등록된 파일만** 확인한다. 각 완료cycle의 summary/completion/CSV, prediction/selection/target/trade/NAV logs와4panelNAV그림을 보존한다.

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/continuous_research_v4_20261003/resume.py --verify
```

단일 다음 실험안: **G1 sample 경로의 marginal downside를 allocator 예상편익에 반영**한다. 기존G1mean baseline은 봉인4계좌 재사용, 새G1 downside1후보만 동일2024개발4창에 평가한다. B0/B2/MC봉인대조군도 재사용하며 새실제계좌 최대5(4+오류재시도1), fit0, 신규공개모델0,180분. 입력/sample/fee0.1%/top10/이동25%/margin0.0002/실제entry-endpoint/calendar는 고정하고 sample mean에 lower-tail shortfall의 고정0.5배를 차감한다. 종목독립samples의 marginal위험만 쓰고 jointportfolioCVaR이라고 부르지 않는다. 미래실현값이나2025자료로 penalty를 선택하지 않는다. preflight에서finite/units/매수가능성·미래변조 불변 확인; 구조적 allcash면 fullaccount생략+사유. 종료는4계좌검증 또는5회/180분 한도이며 완료는 sealedCSV/NAV+동일기본/A/B判정. 개발기준 실패면 기각; 성공도 독립성능 보증이 아니다.

이 다음안은 이번 준비단계 이후의 연구 가설로 기록했으며 아직 실행하지 않았다. **중단 이유는 회차승인/계좌수를 다 소진해서가 아니라 모델실행·동결아카이브·운영mock·보존/재개 결과가 갖춰져 오프라인 준비단계 목표를 달성했기 때문**이다. 전체성과연구는 미완료이고 유일한state에 이를 구분한다. 현재 active modeljobs0, 필수사용자조치0. 다음연구를 이어갈 지속승인은 그대로 보존했다.
