# ICAIF2026 최소 연구 에이전트 및 1차 모델 비교 완료

**실제 Mac 접근·학습·추론·가상 매매·독립 검증을 완료했다.** B0 현금, B1 동일비중 최초 매수 후 보유, M0 Ridge, M1 Chronos-2-small, M2 Kronos-mini 모두 동일한 네 block을 완료했다. 본 비교20개, 후보별420회차, 모델별12,600개 종목 예측이다. 실패/연기/미실행 후보는 없다. 2024 전체·2025 평가, 추가 후보·튜닝·fine-tuning·실제 제출은 실행하지 않았다. 이 보고서는 연구 시계·hourly 체결 대용에 따른 비용 후 결과이며 공식 대회 성과가 아니다.

## 승인 범위, 역할과 보존

지정 지시문을 실제로 읽고 `instruction.txt`로 보존했다. 프로젝트 경로 접근과 원본 hash를 확인했다. 이전 보고서/설정/ledger/독립 검증, 공식 kit rules/schema/universe와 데이터·시장 구조 검증 집계를 재사용했다. 프로젝트 범위의 AGENTS.md/추가 .agents 지침은 발견되지 않았다. 기존 `.venv` 및 `.venv-readiness`, 원본·kit·실전 guard·이전 결과/보고서를 덮어쓰지 않았다.

연구 에이전트는 로컬 Python 소프트웨어다: `replay.py`의 cutoff 입력 선택 → `adapters.py`의 예측 → `allocation.py`의 모델 공통 목표·비용 gate → `ledger.py`의 fee-aware 가상 거래 → `agent.py`의 검사/로그/JSON 생성. LLM/dot을 종목 선택이나 비중 계산에 연결하지 않았다. 추가 병렬 에이전트/프로젝트 작업이 없다.

시작 2026-10-02T15:54:08.964715+00:00, 본 비교 완료 2026-10-02T16:11:36Z, 최종 문서화 시점까지 약 30.8분으로 최대6시간 안이다. 공식 패키지/가중치만 무료로 내려받아 로컬에서 추론했다. 시장 데이터는 외부 추론 서비스로 전송하지 않았다. 브라우저는 **web.run 텍스트 조회**만 사용했고 로그인/인터랙티브 브라우저는 쓰지 않았다. 추가 조사 범위는 지시된 공식 모델 API·checkpoint 형식뿐이다.

## 실행 전 고정 설정·데이터와 환경

데이터: 263,001행, 공식30ticker, 실제2021-01-04~2025-12-31. 원본 SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`. 신규 `config.json`, 선정 날짜/공통 mask 및 `endpoint_mapping.csv`를 성과 계산 전에 저장했다. 설정 SHA256 `20bcfd4cfbd8a095f8cadec55a4cb81ebfcf852f7ee821837e805731e247ea96`. 140개는 기대 관측 수이며 연속 달력140시간이 아니다. 조기 폐장일을 정상15일 block 선정에서 제외했다.

| block | 첫날 | 마지막날 | 선정일/회차 | 공통 입력 mask |
|---|---|---|---|---|
| 2024_01 | 2024-01-02 | 2024-01-23 | 15/105 | 105/105 valid |
| 2024_04 | 2024-04-01 | 2024-04-19 | 15/105 | 105/105 valid |
| 2024_07 | 2024-07-01 | 2024-07-23 | 15/105 | 105/105 valid |
| 2024_10 | 2024-10-01 | 2024-10-21 | 15/105 | 105/105 valid |

학습과 다른 평가 block마다 USD1m 독립 초기화, 과거자료 warmup, 야간/주말 수량 유지다. M0 본 학습은2021~2023의 4,516유효회차/135,480 pooled 종목 샘플, label 종료 최대 2023-12-29T15:00:00-05:00. 2024로 끝나는 label은 제외했다. 본 fit1회(2.870초), 검증 smoke만 별도2022말까지 fit1회다. 학습 샘플·스케일러·checkpoint를 캐시했다.

환경은 별도 `.venv-model-comparison`: Python3.11.17, macOS-27.0.1-arm64-arm-64bit, NumPy2.4.6, pandas3.0.6, scikit-learn1.9.1, chronos-forecasting2.3.2, torch2.14.1. 정확한 모든 pin은 `requirements.lock.txt`이다. 기존 환경을 업그레이드하지 않았다.

M1 revision `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`, M2 model/tokenizer revisions `f4e68697d9d5aed55cef5c96aabc3376bcad9f81+26966d0035065a0cae0ebad7af8ece35bc1fb51c`. Kronos 공식 구현 commit `67b630e67f6a18c9e9be918d9b4337c960db1e9a`, 기존 kit commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`. checkpoint 파일 hash와 package/code/config hash는 cache checkpoint JSON, `environment.json`, `code_provenance.json`, manifest에 저장했다.

## 고정 입력·모델·공통 투자 규칙

M0: alpha10 Ridge, 숫자 feature 학습-only StandardScaler, ticker/회차/요일 one-hot, intercept 비패널티. close의1/3/7/35/139관측구간 변화,7/35개 close 수익률 표본 변동성, 마지막 range/close·close/open-1·volume/최근35평균, overnight 여부를 사용한다. 정확한 분모/기간은 `config_assumptions.md`와 코드에 있다.

M1: 공식 Chronos2Pipeline, ticker당 open/close 두 채널, context140,0.5 quantile. ticker/window별 multivariate group을 구성하고 cross_learning=False로 서로 다른ticker/회차 사이 공유를 끈다. 내부batch최대120채널(2회차), 전체30종목을 실제로 처리했다. 달력 한 시간 등간격으로 바꾸지 않고 관측 순서 index와 실제 label mapping을 분리했다. [공식 Chronos API](https://github.com/amazon-science/chronos-forecasting), [checkpoint](https://huggingface.co/autogluon/chronos-2-small).

M2: 공식 KronosPredictor.predict_batch, 실제 관측/예측 label 시각, OHLCV, lookback140,T1.0,top_p0.9,sample_count4,seed20261003. 재개 결과가 이전 origin 실행 여부에 의존하지 않도록 매 origin에 같은 seed를 reset한다. amount는 전달하지 않았다. README의 미제공0채움 설명과 달리 고정 구현은 **volume이 있는 경우 volume×mean(OHLC)를 내부 생성**한다. 이를 공식 미제공 정책으로 그대로 사용했고 관측 거래대금/정확한 amount라고 표시하지 않았다. 원본에는 추가하지 않았다. [공식 Kronos 코드](https://github.com/shiyu-coder/Kronos/blob/67b630e67f6a18c9e9be918d9b4337c960db1e9a/model/kronos.py).

세 모델은 입력 정보가 다르다. 이 비교를 순수한 신경망 구조 차이로 해석하지 않는다. 공개 모델은 fine-tuning하지 않았으며2021~2023으로 학습했다고 보고하지 않는다.

모델 출력은30ticker의 현재 연구open→다음 연구open 예상 수익률이며 block 마지막만현재bar 최종close endpoint다. 필요한 미래bar를 모두 예측하고 **예측 현재open을 분모, 예측 endpoint를 분자**로 사용했다. 실제 미래가격을 비율에 섞지 않았다. `endpoint_mapping.csv`는 cutoff/최종입력 완료시각/예측 시작index/현재·endpointoffset/필요horizon을 명시한다. 다음 거래일 endpoint는 관측 index로 이어지며 야간·주말 수익을 포함한다. M1 ratio 연산은 native float32, M2는 float64이며 독립검증도 같은 정밀도를 재현했다.

모든모델의 공통 목표는 양수 top5×20%, 동점ticker오름차순, 나머지현금이다. 기존비중u와목표w에 대해 `sum((w-u)*mu)>0.001*sum(abs(w-u))+0.0002`인 경우만 재균형한다. 의사결정용 비용 근사와 실제 fee ledger를 분리했다. 정상 현금 목표는 gate 통과 시 매도이고 입력오류HOLD는 수량 유지다. drift>30%인 정상HOLD는 해당비중만30%로 낮추고 잔여현금/실제fee를 적용하는 시정예외다. 본 비교 시정예외는 0회다.

## 실제 비용 후 비교

| 후보 | block | 비용 후 수익률 | Sharpe | MDD | 평균 turnover/회 | 비용 USD | 거래/보유 회차 |
|---|---|---|---|---|---|---|---|
| B0 | 2024_01 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 | 0/105 |
| B0 | 2024_04 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 | 0/105 |
| B0 | 2024_07 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 | 0/105 |
| B0 | 2024_10 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 | 0/105 |
| B1 | 2024_01 | 1.047% | 1.905 | 2.380% | 0.951% | 999.00 | 1/104 |
| B1 | 2024_04 | -5.586% | -6.468 | 5.609% | 0.951% | 999.00 | 1/104 |
| B1 | 2024_07 | 1.878% | 3.281 | 2.255% | 0.951% | 999.00 | 1/104 |
| B1 | 2024_10 | 0.890% | 1.780 | 1.298% | 0.951% | 999.00 | 1/104 |
| M0 | 2024_01 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 | 0/105 |
| M0 | 2024_04 | -2.275% | -1.565 | 6.837% | 0.951% | 999.00 | 1/104 |
| M0 | 2024_07 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 | 0/105 |
| M0 | 2024_10 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 | 0/105 |
| M1 | 2024_01 | 0.554% | 0.766 | 2.448% | 14.300% | 15,042.11 | 9/96 |
| M1 | 2024_04 | -1.945% | -1.557 | 6.450% | 14.355% | 15,329.32 | 11/94 |
| M1 | 2024_07 | 3.075% | 2.940 | 3.809% | 16.993% | 18,309.77 | 13/92 |
| M1 | 2024_10 | 1.365% | 1.623 | 1.808% | 5.526% | 5,864.62 | 4/101 |
| M2 | 2024_01 | -12.567% | -14.483 | 12.567% | 135.408% | 131,011.20 | 95/10 |
| M2 | 2024_04 | -15.881% | -13.963 | 16.282% | 114.132% | 111,172.92 | 84/21 |
| M2 | 2024_07 | -9.289% | -10.716 | 9.519% | 111.879% | 112,158.47 | 85/20 |
| M2 | 2024_10 | -12.626% | -13.422 | 12.641% | 110.326% | 107,389.10 | 83/22 |

각 block은 독립 자금이므로 아래 평균수익률은 네 block 수익률의 산술평균이다. 이어붙인 연간수익률이 아니다. 네 지표(return/Sharpe 높은순, MDD/turnover 낮은순)를 block별 평균순위로 만든 뒤4block평균을 사용했다. 동률평균순위, 동일4block완료 후보집합=B0,B1,M0,M1,M2다. `ranking_validation.json`에서 독립 재계산을 통과했다.

| 후보 | 4block 평균 순위 | 평균 수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover | 비용 합계 USD |
|---|---|---|---|---|---|---|
| B0 | 2.12500 | 0.000% | 0.000 | 0.000% | 0.000% | 0.00 |
| B1 | 2.40625 | -0.443% | 0.124 | 5.609% | 0.951% | 3,996.00 |
| M0 | 2.65625 | -0.569% | -0.391 | 6.837% | 0.238% | 999.00 |
| M1 | 2.81250 | 0.762% | 0.943 | 6.450% | 12.793% | 54,545.81 |
| M2 | 5.00000 | -12.591% | -13.146 | 16.282% | 117.936% | 461,731.69 |

명시된 네 지표 평균순위는 B0 현금이1위다. M1은 평균수익률 +0.762%로 가장 높고 B1보다 약1.205%p 높지만, 최악MDD6.450%와 평균turnover12.793%/회차 때문에 종합평균순위는4위다. M0는1월/7월/10월에 비용 gate를 넘지 않아 실제로 현금 유지했고4월에 한 번 매수한 뒤 최종-2.275%다. 이는 정상 예측·gate결정이며 실패를현금으로대체한결과가 아니다. M2는 모든창손실이고 평균turnover117.936%/회차, 네독립계좌비용합계USD461,731.69를 관찰했다. 높은회전/비용은관찰사실이지만 별도무비용반사실을실행하지 않았으므로 손실전부를비용원인으로단정하지 않는다. 로컬 종합순위나 평균양수수익을 대회승자·실전수익으로 해석하지 않는다.

### 예측 품질·실제 추론 시간

| 모델 | 평균 MAE(수익률 단위) | 평균 Spearman IC | 유효예측/IC 회차 | 추론 합계 초 |
|---|---|---|---|---|
| M0 | 0.004106 | 0.014193 | 420/420 | 0.733 |
| M1 | 0.004196 | 0.010825 | 420/420 | 8.806 |
| M2 | 0.004579 | 0.006383 | 420/420 | 252.762 |

모든 유효 예측을 평가했고 거래한회차만골라서계산하지 않았다. 본비교 입력skip0, 추론실패0, 세모델각420회차/12,600가격수익예측, 유효IC각420회차다. 본자료의 사후label도 모두 유효했다. 합성결측검사에서미관측label은품질평가대상에서제외·개수기록하고IC미정의를별도로표시하며예측 자체는보존한다.

MPS를 실제사용해 두공개모델이호환됨을확인했고 CPU fallback이필요하지않았다. 30종목×3회차 실제smoke: M1 1.472초, M2 2.280초. 모델당420회차추정은각206.1/319.2초로90분이내였다. 로드시간은각28.462/9.240초, 전체예측+block시뮬레이션wall은각9.332/253.858초다. process RSS high-water는약0.982GiB로, 전체단일프로세스누적최댓값이며모델별독립메모리측정이 아니다. 동일seed미래삭제검사의 최대예측차이는모두0이었다. seed·장치·배치정의를바꾼환경간결정성까지입증하지않는다.

## 실제 검증과 오류 이력

`independent_validation.json`은 **PASS**다. 파일 존재만으로 판정하지 않았다.

- 학습/평가와분리한2023-01-03~04 B0/B1/M0실제통합smoke 각14회차를먼저완료했다. 모델입력/예측/결정의미래값삭제불변성, overnight·최종close endpoint mapping, 초기fee/all-cash매도/costgate/cap예외를검사했다.
- 저장된 본20개+실제smoke3개의모든NAV event·거래가격·fee·현금·수량을 원본과 독립대조했다. 최대NAV오차USD 9.77888703346e-09, 최대지표오차 1.31e-12. 실제전략을다시실행하지않았다.
- M0 본예측12,600개를 독립feature·scaler·one-hot·회귀계수수식으로재구성해일치시켰다. 학습-only scaler 평균/표준편차, 모든label종료경계, 대표학습샘플3개의미래삭제불변성도통과했다.
- 공개모델전체캐시의입력hash·30개예측값·두예측endpoint의ratio·mapping을대조했고결정별공통top5/costgate/목표제약을독립재계산했다. fee/cash/NAV보존, 초기매수, 야간유지와block최종평가를확인했다.
- 각저장회차의수익률·MDD·turnover/비용·MAE·IC를재계산하고공식kit동일수식과대조했다. 합성결측통합검사에서missingopen/history에도기존수량/현금유지·거래금액/fee0임을확인했다.
- `decision.dryrun.json`은실제M0첫회차현금HOLD의유효비중을사용한형식예시다. dummy ID/token만사용했고schema·kit비중검사·kitpayload검사를실제통과했다. 공식kit validation회차ID와역사연구시각을분리했다. 계정/정시upload/receipt/인증검증은하지않았다.
- NAV PNG4개를직접열어축·범례·곡선·제목을확인했다. B0와M0가같은현금일때곡선이겹치는것은정상이다.

초기 launcher의dry-run CSV `null`파싱, 코드hash재개검사, 정상HOLD에실행목표가없다는예외를출력/재개오류로수정했다. 완료된본12개와학습을보존해재계산하지않았다. 독립검증에서는Decimal최종endpoint직렬화, Chronos float32 ratio, 합성미관측label의NaN저장을수정했다. 각서로다른오류의수정은1회이며동일오류2회한도를넘지않았다. 코드/로그/불완전합성결과는archive에보존했고 `attempt_history.json`에범위와근거를기록했다. 실제모델후보환경/추론실패는0이며중간검증실패를모델성능실패로표시하지않는다. 본실험재실행0, 성과튜닝0이다.

## 시간·가격·정책 및 사전학습 한계

**공식 설명:** 기존검증된kit는공식1분open체결,30ticker long-only 목표0~30%,합계≤1,총매수+매도notional의0.1%fee,overnight보유를명시한다. 이작업에서는보존된공식source/kit를재사용했고새로운주최자답변은없다.

**연구 가정:** 원본naive label=ET bar시작,완료+60분,cutoff−1분,09:30/10:00/11:00…15:00 hourlyopen 체결대용과early-close제외를사용했다. 첫두bar의가정상겹침은해소되지않았다. 실제1분체결가격을시간봉에서생성하지않았다. Sharpe42×구간수익평균/표본SD(ddof1),RF0/SD0이면0. 구간길이는야간/주말을포함해불균등하다. MDD는초기/회차endpoint/일별마감평가시간순,최종중복제거. Turnover는grossbuy+sell/pretradeNAV평균이고1/2없다.

**미확인:** 실제historical bar시각/공개시각/revision,OHLC/adj_close조정·corporate-action정책,live/체결가격과의기준은미확인이다. close=adj_close라는관찰이비조정가격임을입증하지않는다. 배당현금·split수량·slippage/impact/volume제약·실제backendrounding을적용하지않았다. 내부연구시계누수방지검증은실제당시정보가용성을입증하지않는다. 공식수식동치도공식성과동치를뜻하지않는다.

공개card/README는광범위한학습자료명/거래소를설명하지만이2024/2025자료가사전학습에서완전히제외됐음을입증하지않는다. 중복여부는**unknown**이다. Chronos/Kronos의대회LLM정책상분류/실전사용자격도별도미확인이다. 실전guard를해제하지않았다.

## 결과 경로·정확한 실행/재개/검증 명령

유효결과루트: `experiments/model_comparison_v1_20261003/`. 각block/candidate `results/2024_MM_candidate/`에predictions/decisions/trades/nav/valuation/periods CSV와summary가있다. main비교는`model_comparison.csv`,순위/집계는`aggregate_comparison.csv`·`block_ranks.csv`,그래프는`nav_2024_01/04/07/10.png/.svg`다. `cache/`에고정모델/학습자료/원자적완료예측캐시가있으며.partial은완료캐시가아니다.

최초사전준비명령(이미존재하는config의덮어쓰기를거부함):

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/model_comparison_v1_20261003/replay.py
```

실제비교를완료한명령:

```sh
PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv-model-comparison/bin/python experiments/model_comparison_v1_20261003/agent.py --stage all --resume
```

진행상태/완료캐시를재사용하는재개명령도위명령이다. 완료상태에서는hash검사후학습/추론/거래를추가실행하지않고종료한다. 서로다른config/data/modelrevision/predict-code의캐시는거부한다. 완전한새재현은새attempt경로/초기상태와승인이필요하며이배정에서는추가재현을수행하지않았다.

독립검증명령(실제성공로그`logs/verify_attempt4.log`;실제전략재실행없음):

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/model_comparison_v1_20261003/verify_results.py --resume
```

## 원본 보존·변경 목록과 다음 실험 하나

보호216개기존파일을전후SHA256대조했고변경/삭제0이다. 원본hash는같고kit/기존보고서/이전실험/실전guard가보존됐다. 새코드·cache·공식모델코드·로그·검증·성과파일은이번실험경로안에만저장했다. 새가상환경은`.venv-model-comparison`,새보고서는이파일이다. `preservation.json`,`artifact_manifest.json`,`changed_files.json`에hash와목록을저장했다. 실패한합성검사디렉터리는이전artifact이며유효본비교에포함하지않는다.

**다음 실험은제안만:** 승인후이번동일4block의M1고정예측캐시를재사용해현재비용gate와`첫연구회차하루1회만gate판정` 두비중정책을동일ledger/비용으로한번비교한다. 후보2×4block 최대8회,추가모델학습/추론·임계값튜닝없음;8회검증과비용후4지표/최악MDD/회전율비교완료또는보존/ledger검증실패시종료. 이실험은이번에실행하지않았다.2025는이번평가에사용하지않았지만이전규칙전략결과를이미봤으므로완전히미노출최종시험이라고표현하지않는다.
