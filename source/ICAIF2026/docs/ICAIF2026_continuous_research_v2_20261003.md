> **정정 2026-10-02T18:00:53.807114+00:00 — 연구 진행 중.** 아래 본문의 전체 완료·종료·새 승인 필요 표현은 과거 판정이며 철회한다. 확인된 것은 초기 M1 개선 기준 통과뿐이다. 기존 승인에 따라 개발 연구를 계속하며, 동결 incumbent와 원기록은 보존한다. 원 보고서 사본 및 정정 근거: `experiments/continuous_research_v3_20261003/corrections/`.

# ICAIF2026 연속 개선 최종 연구 보고서

작성 시각: 2026-10-02T17:42:45.056395+00:00. 프로젝트: `/Users/soobeenkim/Projects/ICAIF2026`.

## 결론과 종료 근거

후속 승인 지시문 `experiments/continuous_research_v2_20261003/instruction.txt`에 따라 10개 유한 사이클을 순차 실행했다. 예측 endpoint 오류를 고친 뒤 고정한 **Chronos-2-small / 140개 과거 관측 / 실제 일별 보유 horizon / 양수 상위10개 / 목표 변화 25% 반영 / gate 여유분0.0002** 후보가 개발, 별도2024, 고정2025에서 사전 최소 기준을 모두 통과했다. 따라서 후속 지시문의 “고정 후보가 별도 평가 통과” 종료 조건으로 연구를 마친다. 단순히 한 사이클이나 시간 예산이 끝나서 종료한 것이 아니다.

이 결과는 **hourly proxy 연구 모델의 개선**이다. 공식 대회 체결 성과·실전 자격·무오류 미래 수익을 입증하지 않는다. 특히 2025 동일비중 B1 평균수익은 약0.989%로 후보0.785%보다 높고, 현금은 수익0이면서 위험·turnover0이다. 현금/동일비중까지 모두 이기는 더 강한 목표는 충족하지 않았다. 후보는 2025 두 창에서 손실이므로 “안정적 양수 수익”이라고 표현하지 않는다.

## 승인 범위와 보존

처음의 준비점검·제안만 조건은 이후 승인된 연속개선 지시문에서 해제되었다. 최초 점검 결과는 `docs/ICAIF2026_readiness_report_20261002.md`, 첫 모델 비교는 `docs/ICAIF2026_model_comparison_v1_20261003.md`에 그대로 남겼다. 새 코드·캐시·결과는 이번 연구 폴더만 사용했다. 원본 Parquet·starter kit·이전 코드/결과/lock·실전 guard 1876개 파일의 전후 SHA256이 모두 동일했다. 삭제/변경0. 환경에 패키지를 설치하거나 기존환경을 고치지 않았고 pip lock도 일치했다. 외부 시장자료, 뉴스, 개인 자료, 유료 API, 등록/제출/메시지/예약은 사용하지 않았다. 로컬 작업 하나로 순차 실행했으며 추가 에이전트는 만들지 않았다.

## 환경·데이터·모델 버전

- Mac 접근 및 실제 실행 성공: macOS27.0.1 arm64, CPython3.11.17, 기존 `.venv-model-comparison/bin/python`, MPS 사용. numpy2.4.6, pandas3.0.6, torch2.14.1, scikit-learn1.9.1, chronos-forecasting2.3.2. 전체 lock과 현재환경 검증은 `requirements.lock.txt`, `final/environment_final.json`.
- 데이터: 공식으로 받은 단일 Parquet263,001행·30종목·2021-01-04~2025-12-31. SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`. 변경·보간·재다운로드 없음. 전체 초기 컬럼/결측/중복/가격/시각 집계와 실행 notebook은 최초 readiness 보고서의 보존 결과를 재사용했다.
- starter kit: 기록된 commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`, 로컬 파일 해시 보존. 원격 최신성과 동일성은 새로 확인하지 않았다.
- M1 Chronos-2-small 공개 checkpoint `ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a`; 이전 캐시에 있는 실제 가중치 파일들의 SHA256 확인 후 읽기만 했다. 로컬 추가학습 없음. open/close2개 target 채널, 중앙0.5quantile, cross_learning=False.
- M2 Kronos-mini `f4e68697d9d5aed55cef5c96aabc3376bcad9f81`, tokenizer2k `26966d0035065a0cae0ebad7af8ece35bc1fb51c`, 실제 코드67b630e67f6a18c9e9be918d9b4337c960db1e9a. 원자료 amount 없음; pinned 실제 구현의 OHLC평균×volume 파생 proxy 사용. 관측 거래대금으로 부르지 않았다. 기존 seed20261003·설정 유지.
- Ridge alpha10, 직접 hourly-return tree HistGB80회·daily-return tree80회도 비교했다. 직접 학습의 feature/label/scaler는2021~2023에만 제한. Daily tree38,850samples, 1,295tasks; 추가학습 후보들은 탈락하여 최종 모델에 포함하지 않았다.
- 최종 코드별 SHA256, 가중치 provenance, 학습경계, 캐시 identity는 `final/environment_final.json`, `cache/*provenance.json`, `cache/*.json`, `final/validation.json` 참조.

## 먼저 수정한 오류와 연구 시계

기존 7월 row13은 7월2일15ET 예측 endpoint가7월3일09:30ET였지만 실제 다음 연구 매매/NAV는7월5일09:30ET였다. 조기 폐장 거래일 전체를 block에서 빼면서 전역 index i+1 예측/label이 남은 오류다. 기존 다섯 후보 모두 해당했다. NAV 산술 PASS만으로 이 일치가 입증되지 않는다. `prior_horizon_audit.json`에 원본을 변경하지 않고 기록했다.

새 개발은2024년1/4/7/10월 **첫15 관측 거래일**이며, 7월3일을 포함하고 그날13ET 이후 실행만 취소한다. 회차수1/4/10월105,7월102, 총417. 다른 거래일/가격을 추가하지 않았다. mapping·target·forecast·실제 보유 끝을 다음 선택 실행 시점 또는 최종close로 통일했다. 매 보유일 마감도 MDD에 포함한다. 기존 M1 평균수익+0.762%는 이 수정 후 **−0.169%**가 되었다. 이전 숫자는 수정 결과로 재사용하지 않는다.

**미확인 연구 가정:** naive timestamp를ET의 bar 시작으로 보고60분후 완료, 실행1분전 cutoff를 둔다. 09:30·10·11·12·13·14·15ET의 retained hourly open을 연구 체결 proxy로 사용한다. 조기폐장12시bar의13시close, 일반15시bar의16시close를 연구 평가에 쓴다. 첫09:30/10시bar의 겹침, 실제 공개·수정 시각은 확인되지 않았다. 공식1분봉을 생성하거나 관측값으로 꾸미지 않았다.

최종 후보는09:30 하루1회 결정하되, **다음 실제 일별09:30 open, 마지막 날은 당일 최종close**를 예측한다. 현재와 endpoint forecast가격의 비율로 예측 수익률을 만든다. 관측 현재open은 예측 입력에 넣지 않고 체결/현재보유비중 계산에만 사용한다. 신호의 실제 보유 interval과 hourly 성과 평가 interval을 별도 CSV에 기록한다. Sharpe는 기준 전략과 같은 모든 hourly 평가회차 수익에42배수·표본표준편차ddof1을 적용한다. 하루수익에42를 곱하지 않는다. turnover도 같은105/102회차의 gross notional/preNAV 평균, 양방향합산·초기매수 포함·절반처리 없음이다.

계좌는 매 창USD1,000,000로 초기화, 거래금액0.1%비용, fractional long-only, 목표비중종목당0.30·합계≤1. 비용 후NAV에 맞는 수량을 수치적으로 계산한다. 배당·분할 이벤트, 슬리피지·시장충격·거래량 한도는 구현하지 않았으며 실제 공식 ledger와 같다고 주장하지 않는다.

## 사이클 결과와 탈락 근거

1. 수정 baseline20본+5실제smoke. B0/B1/M0/M1/M2, 예측기간과 ledger를 따로 검증.
2. 비용 진단8개 실제 zero-fee 계좌. 원래 성과에 fee를 더하지 않았다. M2는 비용 영향이 크지만 일부 무비용창도 손실; 모두 비용 때문이라고 단정하지 않았다. 무비용 결과는 선정에서 제외.
3. 동일 M1forecast로 margin0.001/partial0.25/top10 단변수 비교12본. 높은margin은 수익 개선에도 최악MDD악화로 탈락, partial은 평균음수로 탈락, top10은 개발통과.
4. 실제context35/70/140/280 적용. 새12본,140은 기존유효캐시/결과 재사용.35/70/280은 선정기준 탈락. Ridge lag139를 짧은context에 padding하지 않았다.
5. 첫 top10 후보의 별도2024확인 통과(+3.301%) 후 고정2025평가 실패(−0.0558%, 개선창1/4). 실패를 보존하고 해당 창에 맞춰 튜닝하지 않았다.
6. 직접 hourly-return tree2configs×4창8본 모두 개발기준 탈락.
7. 실제 일별보유 과제로 전환, M1/M3×full/partial4configs×4창16본. M1dailyfull 평균−1.056%; dailytree두후보도평균음수. **M1daily25%부분반영**만 개발통과.
8. 개발선택 후 후보1개를 고정. 아직 이 연구에서 사용하지 않은2024년3/6/9/12월 각첫15일,2025년2/5/8/11월 각첫15일을 날짜만 미리 예약하고 순차 평가했다. 각단계는 B0/B1/고정최초M1+고정후보16본. 두 단계 모두통과. 별도 평가값을 본 뒤 설정을 바꾸지 않았다.

전체 고유 계좌 실행145개(실제smoke5포함). 재사용 행은 새 실행으로 세지 않는다. 각 cycle hypothesis/config/예상시간/유한budget은 실행 전에 기록했고 실제 시간은 모두 예산내다. 기준참조 계좌12개를 추가하는 별도평가에서는 variant4+reference12=16임을 `final/hypothesis_registry.json`에 구분했다. 전체조합/seed 탐색은 하지 않았다.

개선은 일별horizon·25%부분반영의 결합에서 관측된다. 거래빈도와 노출 완화가 큰 역할을 하지만 순수 신호 alpha나 각 변화의 인과 효과를 단독 입증하지 않는다. dailyfull의 실패와 동일비중의 강한2025성과도 함께 보고한다. 고정후보의 무비용 추가검증은 수행하지 않았으므로 비용절감분을 정확히 분해했다고 주장하지 않는다.

## 사전 기준과 최종 성과

실행전 최소기준: 평균 비용후수익>0, 같은 B0/B1/최초M1/변형 quartet에서 최초M1보다 평균 네지표순위 개선, 최악MDD·평균turnover 악화 없음, 양수창≥2/4, 최초M1 대비수익 개선창≥2/4. 지표 동점은 average rank, 허용오차1e−10. 성과를 본 뒤 완화하지 않았다. 표는 15일창 수익률의 산술평균이며 연간 또는 연속 복리 성과가 아니다.

| 구분 | 평균 순수익률 | 평균 Sharpe | 최악 MDD | 평균 turnover | 후보/최초M1 평균순위 | 양수/개선 창 |
| --- | --- | --- | --- | --- | --- | --- |
| 개발 | 0.2592% | 1.0162 | 4.7565% | 0.03964 | 2.5625 / 3.2500 | 3/4, 2/4 |
| 별도 2024 | 1.1782% | 1.8655 | 3.6112% | 0.03997 | 2.0625 / 3.6875 | 3/4, 3/4 |
| 고정 2025 | 0.7845% | 1.1565 | 4.7796% | 0.03816 | 2.4375 / 3.7500 | 2/4, 4/4 |

| 구분 | 창 | 순수익률 | Sharpe | MDD | turnover |
| --- | --- | --- | --- | --- | --- |
| 개발 | 2024_01 | 3.4470% | 5.6935 | 2.5003% | 0.04044 |
| 개발 | 2024_04 | -3.9051% | -5.0171 | 4.7565% | 0.03807 |
| 개발 | 2024_07 | 1.0009% | 2.1227 | 2.3069% | 0.04241 |
| 개발 | 2024_10 | 0.4939% | 1.2658 | 0.9922% | 0.03765 |
| 별도 2024 | 2024_03 | 3.0839% | 4.8131 | 1.5322% | 0.04128 |
| 별도 2024 | 2024_06 | 0.5179% | 1.2796 | 0.9140% | 0.04006 |
| 별도 2024 | 2024_09 | 2.9366% | 4.1860 | 2.3030% | 0.04076 |
| 별도 2024 | 2024_12 | -1.8254% | -2.8166 | 3.6112% | 0.03779 |
| 고정 2025 | 2025_02 | -0.0905% | -0.1285 | 2.8523% | 0.03877 |
| 고정 2025 | 2025_05 | 2.9830% | 3.2960 | 1.7906% | 0.03742 |
| 고정 2025 | 2025_08 | 2.9786% | 4.6880 | 1.8022% | 0.03657 |
| 고정 2025 | 2025_11 | -2.7329% | -3.2293 | 4.7796% | 0.03988 |

네 지표 순위의 창별/평균값은 `final/final_fixed_quartet_ranks.csv`, `final/final_rank_aggregate.csv`. 현금과 동일비중이 후보보다 좋은 순위를 갖는 경우도 전부 남겼다. 2025예측·수익은 첫후보의1/4/7/10월 평가와 날짜 중복이 없다. 다만2025규칙전략 연간성적은 이전에봤고, 공개foundation 사전학습중복은미확인이다. 이번2025를 완전히미노출된최종시험이라고 부르지 않는다. 여러 개발가설 중 선택한 결과라는 선택편향과 월구간차이도 남는다.

## 실제 독립 검증

- 원자료로 다시 만든 별도 배열에서 qty/cash·모든NAV·fill가격·0.1%fee·목표제약·최종close를 독립대조.145개 실행 모두PASS, 최대NAV차이USD 1.02e-08.
- 예측/label/실제보유 endpoint 일치, context140·input hash·과거완료cutoff·가격비율 확인. 조기폐장13시·모든보유일dailyclose, 동일hourly평가격자·42배수·MDD·turnover를 별도재계산해kit evaluator와 대조.
- M0/M1/M2실제smoke future삭제검사, 최종M1D와dailytree의 cutoff후 전체입력NaN삭제 전후예측차이0. 직접학습 모든audit의label끝≤2023( smoke≤2022), input완료≤cutoff.
- 최종packet agent의 실제추론/비중을 이미저장한 첫개발회차와 대조해 일치. 결측입력은추론없이HOLD, officialmode는거부. 에이전트가실패한추론을현금성과0%후보로대체하는경로는없다.
- 완성된145개실행 completionseal의모든산출물해시확인. 마지막정리에서전략백테스트전체를반복하지않았다.최종검증추론은2개의M1D원본/미래삭제probe와동일packet대조,2개의dailytreeprobe 및 CLI 실행1회로한정. CLI exit0, 저장된동일packet결과와완전일치했다.

이는 연구상 causality와수식 검증이다. 실제원자료 availability·revision·조정정책을확인하지못했다는한계는검사PASS와별개다.

## 공식 근거·관찰·미확인

- **공식 설명(기존 확인 증거 재사용):** [Competition99](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab)의09:30/10:30…15:30ET 시작1분봉open체결, 총매수+매도거래금액0.1%,30종목·long-only·30%목표상한·USD1m, 네지표순위. 로컬kit수식은본검증에서직접호출했다. 최초공식사이트확인은 **Codex 내장브라우저IAB** 비로그인읽기였고 이번연속연구에서 새브라우저/로그인/사이트조회는하지않았다. 기존증거는 `reports/readiness_20261002/official_sources.json`, readiness/first_hourly 보고서.
- **관찰:** 원자료263,001행모든close==adj_close, null·중복0,10개날짜56행예외14:30/15:30, 관측격자부재1,149칸. 이 사실을정상거래일정 결측수나비조정가격증명으로바꾸지않았다.
- **추정/연구가정:** ET bar-start·60분완료·hourly open proxy·early13close, Chronos forecast비율의보유수익대용. 공식시각/체결데이터와는다르다.
- **미확인:** timestamp/bar의실제뜻·최초/최후bar구간·timezone·실제공개지연/revision·OHLC split/dividend조정·adj_close정의·공급자/조정기준·공식1분체결/valuation·live입력계약·foundation모델실전자격·사전학습중복. 원자료amount도없다.
- 범위내추가primary자료는 가벼운트리모델의 [scikit-learn HistGradientBoostingRegressor 공식문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)로제한했다. 모델공식자료/pinned코드는이전공개checkpoint검증결과를활용했다. 광범위논문/외부주가조사없음.

## 재현·실행·재개와 파일

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
# 고정 offline packet만 처리: 출력은 매번 새 경로
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python \
  experiments/continuous_research_v2_20261003/final_agent.py \
  --packet experiments/continuous_research_v2_20261003/final/example_packet.json \
  --output /tmp/icaif_final_decision_fresh.json
# 완료 checkpoint/해시를 확인: 추가 학습/실험 없이 안전하게 종료
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python \
  experiments/continuous_research_v2_20261003/checkpoint.py --verify
```

`final_agent.py`는API토큰/등록정보가없는 **offline연구packet**으로140×30×5과거OHLCV·aware시각·미리계획한endpoint·현재보유비중을받고, 고정Chronos실제추론 후 decimal비중/HOLD를반환한다. 예제packet에는미래가격이없다. 실제공식submission JSON이나live수집adapter를만들지않았다. 기존실전guard는보존했고이새에이전트도officialmode를거부한다. 소스코드/packet/가중치가존재하는동일환경에서실행가능하다는검증이지실전배포완료가아니다.

각단계실행명령은 `RUNBOOK.md`에있다. 완료실험을재실행하지않는체크포인트를제공한다. 이미실행된단계driver는캐시·seal로재개가능하지만, 최종완료확인에는checkpoint명령을사용한다. 새데이터/시계/설정으로계속하려면이번결과를보존하고새연구경로·새분할·새registry가필요하다.

- 전체비교/집계: `final/all_cycle_comparison.csv`, `final/all_cycle_aggregate.csv`; 선정·별도평가: `final/*fixed_comparison.csv`, `final/final_fixed_quartet_ranks.csv`.
- cycle별NAV PNG/SVG: `cycles/<cycle>/nav_<block>.png/.svg`.
- 각실제계좌: `cycles/<cycle>/runs/<candidate>_<block>/`의 predictions/decisions/trades/nav/valuation/schedule/periods/summary/validation/completion. Daily실제보유구간은 `forecast_hold_periods.csv`, hourly성능구간은 `periods.csv`.
- 가설·후보·시간예산: `cycles/*/hypothesis.json`, `final/hypothesis_registry.json`, `research_state.json`.
- 검증·보존·환경: `final/validation.json`, `final/run_seals.json`, `final/environment_final.json`, `protected_before.json`, `requirements.lock.txt`.
- 전체이번변경목록/해시: `final/changed_files.csv`, `final/delivery_manifest.json`. 보호파일변경0, 이번추가파일만목록에포함.

## 남은 결정

최소연구목표는완료다. 더강한“현금/동일비중까지이기는모델”을목표로계속하려면새개발지시와독립검증계획이필요하다. 실전으로나아가기전에는주최측의bar/공개시각/조정정책/1분체결·live입력/모델자격확인이필요하다. 그확인은이번금지된등록·제출·외부메시지를실행해얻지않았다. 허가나작업차단오류는남아있지않으며, 미확인사항을확인된것으로간주하지않는다.


## 완료·예산·메타데이터 정정 기록

전체 연구 목표 충족은 확인되지 않아 IN_PROGRESS로 정정한다. v1 July 다섯 후보의 endpoint 불일치로 기존 기간 일치 성과 해석은 무효다. 최종 두 별도 평가의 원 등록 `max_new_portfolio_runs=4` 대비 실제 신규 실행은 각각16개(후보4+참조12), 각각12개 초과였다. 사후 variant 구분은 사전 총실행 등록을 대신하지 못한다. 첫2025 결과의 disjoint=False는 실제2024개발/2025평가 날짜 중복0과 불일치하며, 유효한 날짜 판정은 disjoint=True로 정정한다. 원 hypothesis·성과·validation·실패 기록은 수정하지 않고 별도 정정 JSON을 추가했다. 예측 입력 history는 이전 평가 기간과 겹칠 수 있고, 이전 평가를 본 뒤 새 가설을 고른 적응적 선택 한계도 남는다. 새 별도 평가를 반복 소비해 통과할 때까지 찾지 않는다. 이후 총실행 한도는 후보+참조+smoke+재시도 전부 사전 등록하며 runner가 초과를 차단한다.
