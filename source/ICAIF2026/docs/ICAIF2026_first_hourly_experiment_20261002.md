# ICAIF2026 첫 실제 hourly 개발용 성과 실험 완료

완료일: 2026-10-02 UTC. 프로젝트 `/Users/soobeenkim/Projects/ICAIF2026`.

**실제 제공 Parquet으로 비용 포함 4후보 × 2024/2025 본실험 8개를 완료했다.** C1 동일 비중 최초 매수 후 보유는 2024 +24.77%, 2025 +19.01%; C2/C3 momentum은 비용 후 두 해 모두 큰 손실이었다. 이는 명시적인 연구용 시간·체결 대용 가정의 결과이며 공식 대회·현실 체결을 재현한 성과가 아니다. C3의 0.10 임계값은 이 고정 설정에서 수익률을 약 0.10%p 개선했으나 높은 거래 비용을 충분히 줄이지 못했다. 수익 유무와 무관하게 고정 범위를 완료하고 종료했다.

## 승인·고정 범위와 실제 실행

사용자 지시문 `ICAIF2026_dot_첫실험지시문.txt`와 최신 preflight 보고서, `ICAIF2026_독립검토_20261002.txt`를 먼저 읽었다. 첨부 본문의 핵심 지시와 지정 로컬 원문이 일치한다. 미확인 정책이 있으면 모든 성과 실행을 중단하던 기존 제한은 **이번 개발용 경로에만** 사용자 승인으로 해제했다. 실전 `real_data_agent_gate.json`과 입력 guard 코드는 그대로다. live decision 파일을 생성하지 않았다.

실험 전에 `experiments/hourly_proxy_v1_20261002/config.json`과 `config_assumptions.md`에 후보·기간·비용·시각 가정·예외 처리·종료 기준을 저장했다. 최대 실데이터 실행은 정상 9회(짧은 C2 smoke 1 + 본실험 8)와 오류 재시도 최대 2회, 총 11회 이하로 정했다. 2021~2023은 구현 점검/과거 close warm-up만 사용했고, 각 평가 연도는 독립 현금 USD 1,000,000에서 시작했다.

합성 자금/수수료/현금/야간 보유/평가·kit 규칙 비교 10개를 통과한 뒤 2023-01-03~01-05 C2 실제 자료 경로를 점검했다. 첫 시도의 미래 가격 불변성 검사에서 pandas가 반환한 read-only 배열에 대입하여 중단됐다. close 배열을 명시적 writable copy로 바꾸고 이전 코드 `run_backtest_attempt1.py` 및 `results/`를 보존했다. 변경은 `attempt_history.json`에 기록했고 후보/설정은 바꾸지 않았다. 이때 본실험은 시작되지 않았다.

수정 후 합성 검사 10개와 짧은 실제 점검을 통과하고, 2024 네 후보를 끝내 CSV hash를 seal한 다음 2025 네 고정 후보를 실행했다. holdout 성과로 시간 가정·후보·임계값을 수정하지 않았다. 전체 실데이터 실행은 **smoke 2 + 본실험 8 = 10회**이고 구현 재시도는 1회다. 초기 Mac exec 연결 오류는 프로세스가 시작되지 않은 준비 단계 실패이며 성과 실행이 아니다. 연결 장애 원인을 전원이나 사용자 인터넷으로 추정하지 않았다.

## 네 고정 후보와 결과

- C0: 전액 현금, 이자 0, 거래 0.
- C1: 최초 완전한 실행 proxy에서 30종목 각 1/30 목표 비중으로 매수한 뒤 수량 유지. 추가 재균형/연말 강제 청산 없음. 목표의 30% 상한과 보유 중 drift를 구분한다.
- C2: cutoff 이전 연구 시계상 완료된 최근 6개 close의 5관측 구간 momentum; 양수 상위 최대 5종목 각 0.20, 나머지 현금. Decimal 비교·ticker 동점 규칙은 kit와 동일하게 재구현했고 합성 입력으로 동치를 확인했다.
- C3: C2 목표와 거래 직전 현재 주식 비중의 L1 차이가 0.10 이상일 때만 재균형. 초기 현금 상태에도 같은 기준 적용. 미만이면 수량 유지. 정상적인 all-cash momentum과 입력 오류를 구분했다.

| 연도 | 후보 | 비용 후 수익률 | Sharpe | MDD | 평균 회전율/회차 | 총 비용 USD | 종목 거래 건수 | 입력 skip |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | C0 | 0.00% | 0.000 | 0.00% | 0.000% | 0.00 | 0 | 0 |
| 2024 | C1 | 24.77% | 1.803 | 9.55% | 0.057% | 999.00 | 30 | 0 |
| 2024 | C2 | -49.21% | -3.324 | 50.39% | 63.678% | 773,990.20 | 11,389 | 0 |
| 2024 | C3 | -49.11% | -3.314 | 50.31% | 63.555% | 773,412.51 | 9,283 | 0 |
| 2025 | C0 | 0.00% | 0.000 | 0.00% | 0.000% | 0.00 | 0 | 0 |
| 2025 | C1 | 19.01% | 1.043 | 20.85% | 0.057% | 999.00 | 30 | 0 |
| 2025 | C2 | -61.45% | -3.765 | 62.36% | 62.808% | 674,046.71 | 11,215 | 0 |
| 2025 | C3 | -61.35% | -3.754 | 62.27% | 62.688% | 673,385.53 | 9,155 | 0 |


2024 연구 회차 1,755개, 2025 1,741개다. 입력 장애로 건너뛴 회차는 두 해 모든 후보에서 0개다. 이는 알려진 early-close 이후/noncore 행을 사전 제외한 뒤의 retained grid 결과이며 원자료 전체에 누락이 없다는 뜻이 아니다. C3 임계값 보유 유지 회차는 434/425개, 실제 거래 발생 회차는 1,321/1,316개다. C2 거래 발생 회차는 1,751/1,738개다. trade_count는 개별 ticker 매수/매도 건수이며 round 수와 다르다.

C3는 거래 발생 회차를 줄였으나 평균 거래금액 회전율은 C2 대비 약 0.2%만 감소했다. 총 비용 감소는 2024 약 USD 578, 2025 약 USD 661로 작았다. 큰 종목 교체 거래가 계속 발생한 결과이며, 현재 0.10 임계값만으로 이 구현의 비용 부담이 해소됐다는 근거는 없다. C2/C3 비용 합계가 큰 것은 반복 매수·매도 금액 전체에 0.1%를 적용한 결과다. 비용 없는 반사실 실험은 이번에 수행하지 않았으므로 단순 비용 합계를 더한 수익률을 무비용 전략 성과로 제시하지 않는다.

## 연구 시계·가격·예외 처리: 확인 사실과 가정

공식 자료에서 확인한 사실은 공식 체결이 09:30,10:30,…15:30 ET에 시작하는 **1분봉 open**이며, 비용이 총 매수+매도 거래금액의 0.1%, kit evaluator가 완료된 NAV·거래금액 궤적을 받는다는 점이다. 같은 날 preflight의 IAB 공식 페이지 확인 기록을 재사용했고 이번에는 로컬 공식 rules/input guide/evaluator 수식을 직접 대조했다. 근거: [대회 페이지](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab), [Dataset 1833](https://hackathon2.deepintomlf.ai/datasets/1833/), [기록된 kit commit](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/tree/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit). 새로운 주최자 답변·실시간 자료는 확보하지 않았다.

이번에 승인되어 별도 경로에서 채택한 **미확인 연구 가정**은 다음과 같다.

1. 원본 naive label을 America/New_York bar 시작으로 모델링하고 연구상 완료는 label+60분, 신호 cutoff는 거래 label−1분으로 둔다. 원본 timestamp를 수정하지 않는다. 첫 09:30/10:00 구간이 가정상 겹치는 문제를 알고 있으며 실제 bar 구간을 입증하지 않는다. actual available_at/revision history를 만들어 넣지 않았다.
2. 관측 거래일과 기본 label 09:30/10:00/11:00/12:00/13:00/14:00/15:00을 연구 거래 격자로 사용한다. 체결 proxy는 해당 원본 row의 open. 같은 row close는 label+60분 이후에만 신호·평가 가능하여 그 row open의 신호로 사용되지 않는다. 공식 회차의 시간·1분 체결 가격과 다르다.
3. 기존 review에서 확인한 early-close 날짜는 13:00 및 이후 label과 noncore label을 연구 경로에서 제외한다. early 날짜의 마지막 retained 12:00 bar를 13:00에 평가하고, 일반일은 15:00 bar close를 16:00에 평가한다. 이 선택은 역사 데이터가 오류/장외/매매 불가라는 공식 판정이 아니다.
4. 제공 open/close를 그대로 사용한다. split/dividend 수량 이벤트, 별도 배당 현금, 가격 재조정은 적용하지 않았다. 원자료의 corporate-action 정책과 live/공식 체결 가격 기준은 미확인이다. source revision에 따른 당시에는 알 수 없던 정보가 포함됐는지 확인하지 못했다.
5. 현재 실행 proxy 가격이 어느 종목에든 없거나 C2/C3에 필요한 최근 6개 기대 완료 close가 없으면 재균형 없이 수량 유지한다. 평가 가격 부재 시에는 이전 연구 시계의 마지막 quote만 사용한다. 미래 가격으로 신호를 보간하지 않는다. 초기 현금·보유 포지션·야간/주말 보유와 다음 거래일 gap을 계속 계산한다.

2024 raw 52,892행 중 noncore 17행 및 early 날짜 core label>=13:00 225행, 2025 raw 52,487행 중 각각 16/241행을 제외했다. 각 해 early-close 연구 거래 slot 9개를 사전 제외했다. 세부 수치는 `data_exclusions.json`이다. 원본 행은 삭제하지 않았다.

## Ledger·평가 정의와 검증

분할 수량과 post-fee 목표를 일관되게 처리하기 위해 거래 전 NAV B, 기존 각 주식 평가액 v_i에 대해 **N + 0.001 × Σ|w_i N − v_i| = B**를 이분법으로 풀었다. 목표 수량은 w_i N / open_i, 현금은 매수/매도 금액과 fee를 차감한 잔액이다. 무차입·비음수 현금·long-only·목표 합계≤1·종목 목표≤0.30을 검사했다. initial full investment 비용이 USD 999.000999인 것은 거래비용을 포함한 예산을 맞춘 결과다. 공식 backend share sizing의 동일성을 주장하지 않는다.

회차 순수익률은 현재 retained open의 거래 전 NAV에서 다음 retained open의 거래 전 NAV까지이며 현재 거래 비용과 overnight를 포함한다. 마지막 회차는 해당 연도 마지막 연구 close까지다. Sharpe는 이 불균등한 회차 수익률의 표본 표준편차(ddof=1), 무위험 0, 배수 √(252×7)=42를 사용한다. C0의 0변동성 Sharpe는 0이다. 이는 공식 수식과 같지만 회차 시각·연간 길이·개발 proxy가 달라 공식 Sharpe 자체로 해석하면 안 된다.

MDD는 초기/매 retained open 거래 전 NAV와 하루 마지막 연구 close를 시간순으로 평가한다. 장중 close event는 전체 NAV 로그에 있지만 MDD는 지정된 회차 endpoint/daily-final mark만 사용한다. 마지막 close는 한 번 포함된다. Turnover는 각 회차의 gross buy+sell notional / 거래 전 NAV 평균이며 첫 현금 배분을 포함하고 1/2로 나누지 않는다.

검증 증거:

- 합성 10개: post-fee full investment, fractional quantity, fee·budget 보존, 현금 유지, overnight 수량 지속, 청산 비용, 목표 제약, kit momentum tie-break, kit 평가 수식.
- 실제 짧은 점검: 미래 완료 이후 가격을 모두 변화시켜도 이전 cutoff의 선택 관측·momentum target이 동일함을 확인했다. 전체 본실험 모든 신호에 assumed completion≤cutoff 및 label<체결 label assertion을 적용했다.
- 본실험 8개 각각 NAVbefore−fee=NAVafter 및 현금 예산 보존 최대 오차는 약 4.1e−10 USD 이하였다. 거래 로그의 fee/gross 합계가 회차 합계와 일치했다.
- 독립 verifier가 **저장된 모든 NAV event와 거래·현금·수량을 원본 open/close로 재계산**하고 C2/C3 신호·C3 L1 임계값·지표를 별도로 대조했다. 최대 NAV 차이는 1.56e-07 USD. kit evaluator와 네 지표 수식 차이는 약 1.1e−14 이하였다. 수식 대조가 공식 데이터/체결 동일성 검증을 뜻하지 않는다.
- 추가 합성 missing open/history 통합 검사에서 보유 수량 유지·거래/비용 0을 확인했다. 이 검증은 새 실데이터 성과 실험이 아니다. C0 NAV 불변, C1 최초 30개 매수 이후 추가 거래 없음도 확인했다.
- 내부 연구 시간의 누수 방지는 통과했지만 **원천의 실제 당시 공개 시각·revision·조정 정책에 의한 look-ahead 부재는 미확인**이다. 실제 availability 검증과 내부 시간 순서를 분리한다.

`independent_validation.json`, 각 연도/후보의 `validation.json`, `kit_formula_comparison.json`, `synthetic_tests.json`, `real_smoke_tests.json`이 증거다. PNG 두 개를 직접 열어 범례·축·제목·경로가 정상임을 확인했다.

## 결과 파일과 정확한 재현 명령

최종 유효 결과는 **`experiments/hourly_proxy_v1_20261002/results_attempt2/`**다. `results/`는 첫 중단 시도 기록이므로 최종 성과로 사용하지 않는다.

- `strategy_comparison.csv`, `comparison_2024.csv`, `comparison_2025.csv`: 실제 성과표.
- `nav_2024.png/.svg`, `nav_2025.png/.svg`: 비용 포함 NAV 그래프.
- 각 `2024_C0`~`2025_C3`의 `rounds.csv`: cutoff·신호·candidate/executed target·실제 수량·현금·NAV·비용·유지/skip 이유. 임계값 hold는 실행 목표와 후보 목표를 구분한다.
- 같은 폴더 `trades.csv`: 종목별 proxy 체결가격·거래 전후 수량·매수/매도 거래금액·비용.
- `nav_events.csv`, `metric_valuations.csv`, `periods.csv`: 전체 평가 event, 지표에 사용한 평가점, fee 포함 회차 수익률.
- `environment.json`, `requirements.lock.txt`, `execution_start.json`, phase seal, run registry, preservation/독립 검증/출처 재사용 JSON.

실제 성공 실행 명령:

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-readiness/bin/python experiments/hourly_proxy_v1_20261002/run_backtest.py \
  --config experiments/hourly_proxy_v1_20261002/config.json \
  --output experiments/hourly_proxy_v1_20261002/results_attempt2
PYTHONDONTWRITEBYTECODE=1 .venv-readiness/bin/python experiments/hourly_proxy_v1_20261002/verify_results.py \
  --results experiments/hourly_proxy_v1_20261002/results_attempt2
```

재현할 때는 새 output 경로를 사용한다. 기존 output/검증 JSON 덮어쓰기를 거부하므로 이미 존재하는 위 경로에서 다시 실행하지 않는다. **이번에는 추가 재현 성과 실행을 하지 않았고 독립 verifier는 실제 전략을 재실행하지 않았다.**

환경: 3.11.17, macOS-27.0.1-arm64-arm-64bit, pandas 3.0.6, NumPy 2.4.6, matplotlib 3.10.8. 기존 47개 package pin은 보존하고 graph용 패키지 7개만 추가했다. lock은 최종 결과 폴더에 있다.

데이터 SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`. 설정 SHA256 `9164ba20b75054879316196ab695bc66ec7efc2045d049a069cf1289fa7bc8bf`. 성공 실행 코드 SHA256 `ac5466b8d45a4460c39c6be02cf4343825f371b6c0762a5c0205b046af1fc50b`. kit 출처 commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`, evaluator `decision-period-sharpe1764-turnover-mean-shared-ties-decimal40-v2`. 기존 검토의 공식 kit 45개 byte 일치 증거를 재사용했다. 기록된 code/config/data와 로그 hash를 `artifact_manifest.json`에서 확인할 수 있다.

## 보존, 한계 및 다음 실험 하나

원본·kit·notebook·기존 docs/reports/scripts 등 **113개 기존 파일 모두 byte 무변경**이다. 원본 데이터 SHA256은 설정·실행 전후·최종 비교에서 같다. 기존 공식/실거래 입력 차단 정책은 그대로다. 추가 경로는 이번 experiment 디렉터리와 이 보고서뿐이며, environment graph 패키지 추가는 `environment_additions.json`에 기록했다. 기존 lock/결과를 덮어쓰지 않았다.

정규장 및 실제 bar 의미, price adjustment/corporate actions, 실제 point-in-time availability, 공식 1분 open/closing marks, market impact·slippage·volume 제약·backend rounding은 검증되지 않았다. 거래 격자와 연간 평가 기간도 공식 15일/105회차와 다르다. C1 우위와 momentum 손실은 이 개발 설정의 관찰 결과이며 실제 대회 순위·수상 가능성·실거래 수익을 보장하지 않는다.

다음 실험 제안은 **거래 빈도 제한의 비용 효과 하나**다: 추가 승인 후 2024 개발 자료에서 C2를 고정한 채 첫 회차 1일 1회 재균형과 현재 회차별 재균형만 비교하고, 동일 proxy/비용/ledger에서 순수익·gross notional·비용을 대조한다. 현재 2025 holdout을 다시 튜닝에 사용하지 않고 새 최종 검증 구간은 별도 지정해야 한다. 이번에는 이 제안을 실행하지 않았다. 실제 공개 시각/체결 근거 확보는 계속 별도 전제이며 개발 가정이 실전 guard의 해제로 이어지지 않는다.
