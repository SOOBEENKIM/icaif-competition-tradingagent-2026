# ICAIF 2026 첫 검증 — 스크린샷 해석과 보완 결론

검증일: 2026-10-02. 프로젝트: `/Users/soobeenkim/Projects/ICAIF2026`.

**판정: 노트북 실행, 데이터 구조 파악, starter kit의 오프라인 실행 검증은 완료됐다. 다음 전처리·입력 검증을 설계하고 진행할 수 있다. 현재 hourly Parquet으로 공식 체결 성과를 재현하거나 실전 입력 준비가 끝났다고 판단할 근거는 부족하다.**

dot이 생성한 별도 작업 **ICAIF 데이터와 starter kit 검증**의 완료 결과를 재사용했다. 그 작업은 원본 notebook 4개 코드 셀과 starter kit 10개 검사를 통과했고, 원본 52개 파일의 SHA256이 그대로임을 확인했다. 여기서는 그 결과를 검토하고, 원본 관측의 누락 구조·조기 종료일·공식 kit의 파일 동일성을 보완했다.

## 1. 실행 환경과 출처

- 사용자 스크린샷의 실행기는 `/Library/Developer/CommandLineTools/usr/bin/python3`이고 실제 버전은 3.9.6이었다. 해당 환경에서 데이터 확인은 성공했지만 공식 kit README는 Python 3.10+, rule-based guide는 3.11+를 요구한다.
- 프로젝트 전용 Python은 **3.11.17**, 경로는 `.venv/bin/python`이다. 성공한 검증의 pandas 3.0.6, pyarrow 25.0.1, httpx 0.28.1, nbclient 0.11.0, ipykernel 7.4.0을 포함한 47개 lock 패키지를 최종 대조했다. `reports/readiness_20261002/requirements.lock.txt`가 재현 기준이다.
- dot 작업과 이 대화의 환경 준비가 동시에 진행되면서 이 대화가 `.venv`의 설정과 일부 패키지를 변경했다. 설정을 Python 3.11로 맞추고 패키지를 성공한 검증의 lock 버전으로 복원했다. 당시 dot이 따로 준비한 `.venv-readiness`도 보존했다. 최신 복원 기록은 `docs/market_structure_review_20261002/environment_restored.json`이다. 원래 dot 보고서의 '변경 주체 미확인'은 이 후속 기록으로 보완한다.
- 원본 파일은 7,158,693 bytes이며, SHA256은 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`다. 실행 전후 manifest와 일치한다.
- 공식 GitHub starter-kit 화면의 최신 표시 commit은 `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`였다. 같은 commit을 보유한 출처 clone의 Git blob과 프로젝트의 공식 kit **45개 파일을 byte 단위 대조했고 차이가 없었다.** GitHub 화면의 commit 확인과 로컬 파일 대조는 서로 별도의 증거다.
- 복사본에는 `.git`이 없으므로 새로 Git 관리가 시작됐다는 뜻은 아니다. 데이터와 kit의 기존 파일을 수정하지 않았다.

## 2. 스크린샷에서 확인되는 정상 항목

| 항목 | 재검증 결과 | 해석 |
|---|---:|---|
| 데이터 크기 | 263,001행 × 10열 | 1행은 종목 하나의 bar 관측 |
| 종목 | 30개 | 공식 universe와 정확히 일치 |
| 기간 | 2021-01-04 09:30 ~ 2025-12-31 15:00 | 파일명에 2026이 있어도 실제 2026년 행은 없음 |
| 거래일 | 1,255일 | 2021~2025 연도별 252, 251, 250, 252, 250일 |
| null / ticker·timestamp 중복 | 각각 0 | 존재하는 행의 빈 값과 중복은 발견되지 않음 |
| 비양수·비유한 가격 / OHLC 범위 위반 | 각각 0 | 검사한 기본 가격 조건 통과 |
| 날짜 / sector 매핑 불일치 | 각각 0 | 관측 날짜와 공식 종목 그룹의 내부 일치 확인 |
| 거래량 음수·0·비유한 | 각각 0 | 검사 범위의 거래량 조건 통과 |
| close와 adj_close | 전체 263,001행 동일 | 가격 조정 정책의 증명은 아님 |

`datetime64[ns]`와 `timestamp[ns]`에는 timezone 정보가 없다. `timestamp_et`이라는 이름만으로 timezone이 증명되지 않는다. 문자열의 timezone이 확인되면 localize해야 하며, 현재 시각을 UTC로 가정하고 convert하는 방법은 정당화되지 않는다.

## 3. null=0이어도 관측 행이 빠져 있다

스크린샷의 **65개 시각 / 1,149개 빈칸**은 모든 관측 시각과 30종목의 Cartesian 격자를 만든 결과다. 실제 기대 정규장 bar 1,149개가 누락됐다는 뜻으로 읽으면 안 된다.

| 격자 구분 | 시각·행 수 | 빈칸 |
|---|---|---:|
| 주로 나타나는 7개 label | 1,255일 × 7시각 × 30종목 = 263,550칸; 존재하는 행 262,945개 | 605 |
| 예외 label 14:30·15:30 | 20개 고유 시각 × 30종목 = 600칸; 존재하는 행 56개 | 544 |
| 합계 | 8,805개 관측 시각 × 30종목 = 264,150칸 | 1,149 |

7개 label은 이 파일의 관찰 기준인 **09:30, 10:00, 11:00, 12:00, 13:00, 14:00, 15:00**이다. 공식 체결 시각과 다른 격자이며, 조기 종료일에도 이 7시각을 요구하는 것은 시장 달력의 기대값이 아니라 진단용 비교다.

605개 중 136개는 아래 조기 종료일의 14:00/15:00 구간 빈칸이고, 나머지 **469개는 일반 거래일 5일에 집중**된다.

| 날짜 | 기본 label 격자에서 없는 종목 행 |
|---|---:|
| 2021-04-19 | 126 |
| 2021-10-25 | 120 |
| 2022-01-24 | 85 |
| 2022-01-26 | 6 |
| 2022-03-08 | 132 |

예를 들어 2021-04-19 09:30에는 30종목이 있지만 10:00~15:00에는 매 시각 9종목만 있다. 따라서 존재하는 값만 `isna()`로 검사하면 0이지만, 나머지 종목의 행은 파일에 없다. 원인이 공급 누락인지 다른 수집 정책인지 확정하지 않았으며, 관측 부재를 flag로 관리해야 한다.

누락을 미래 가격으로 보간하거나 장중 거래량을 임의로 채우지 않는다. 결측 입력을 모두 0비중으로 바꾸면 기존 보유분을 청산하는 결과가 될 수 있다. 전처리 정책에서 입력 부족, 정상적인 현금 신호, 기존 수량 유지의 차이를 명시해야 한다.

## 4. 조기 종료일의 시각 label은 별도 확인 대상

14:30/15:30 예외 기록 56개가 나타나는 날짜 10개는 **NYSE가 13:00 ET 조기 종료를 공지한 날짜들과 전부 일치**한다.

2021-11-26, 2022-11-25, 2023-07-03, 2023-11-24, 2024-07-03, 2024-11-29, 2024-12-24, 2025-07-03, 2025-11-28, 2025-12-24.

이 10일에는 **13:00보다 뒤의 label을 가진 520행**도 있다. 13:00 label의 300행은 bar 시작/종료 의미에 따라 해석이 달라지므로 별도로 둔다. 장외 데이터를 포함했거나 시각 표기/변환에 별도 정책이 있을 가능성은 추정이며, 오류라고 단정하지 않는다. 주최자 확인 전 정규장 완료 bar로 그대로 사용하지 않는다.

근거: [NYSE/ICE 2021~2023 공지](https://ir.theice.com/press/news-details/2020/NYSE-Group-Announces-2021-2022-and-2023-Holiday-and-Early-Closings-Calendar/default.aspx), [NYSE/ICE 2024~2026 공지](https://ir.theice.com/press/news-details/2023/NYSE-Group-Announces-2024-2025-and-2026-Holiday-and-Early-Closings-Calendar/default.aspx). 이 거래소 자료는 예외 날짜의 시장 종료 시각을 대조하기 위해 추가한 1차 자료이며, agent 의사결정 입력으로 사용하지 않았다.

## 5. kit 검증과 성과 실험의 준비 상태

공식 kit의 합성 예제 생성, 30종목 weights 형식, 마감 제외 경계, placeholder 거부, 덮어쓰기 거부, future available_at 제외, 중복·naive timestamp 거부, evaluator, automatic CLI import/help 등 **10개 검사가 통과**했다. 재실행 없이 저장된 원시 검증 기록과 실행 완료 notebook을 확인했다.

- [전체 kit 검증 기록](../reports/readiness_20261002/starter_checks.json)
- [실행 결과 notebook](../reports/readiness_20261002/01_inspect_market_data.executed.ipynb)
- [dot의 첫 검증 보고서](ICAIF2026_readiness_report_20261002.md)

공식 사이트 Overview는 체결 가격을 **09:30, 10:30, …15:30 ET에 시작하는 1분봉의 open**으로 명시한다. 현재 개발 데이터의 hourly open을 같은 회차의 체결 가격으로 사용할 수 없다. 같은 행의 close는 완성 시각을 알기 전 cutoff 이전에 이용 가능하다고 가정할 수 없다. 실제 공급 지연과 revision을 보여주는 available_at도 없다.

공식 입력 정책과 kit가 구별된다. kit는 참가자가 제공한 timezone-aware `{timestamp, available_at, close}` 관측을 받아 결정 파일을 만들고, evaluator는 이미 생성된 NAV·거래대금 궤적을 계산한다. 이 자체로 live feed나 공식 체결 ledger가 준비되는 것은 아니다.

다음 정책은 공개 설명만으로 미확인 상태다: bar 시작/종료와 실제 구간, timezone, 조기 종료일/장외 처리, OHLC split·dividend 조정, 조정 기준일, 공급자·revision, 실시간 입력 출처·지연, 공식 1분 체결 및 closing valuation 입력. `close == adj_close`는 비조정 가격이나 완전한 배당 조정 어느 쪽도 입증하지 않는다.

공식 근거: [대회 Overview/Data/Terms](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab), [kit README](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/tree/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit), 로컬 `docs/rule_based_agent.md`, `docs/rules.md`, `docs/evaluation.md`.

## 6. 당장 다음 실험 하나 — 입력·cutoff 전처리 검증

dot의 기존 보고서에는 정책 확인 후 실행할 turnover 임계값 성과 비교안이 있다. **현재 즉시 진행할 다음 작업은 그 앞단의 입력 검증 하나로 좁히는 것을 추천한다.** 성과 실험안은 아직 실행하지 않는다.

- 기간: 2025-10-01~2025-10-31. 후보: kit의 고정 momentum rule 1개(유효 close 6개, 5구간 양수 momentum 상위 최대 5종목, 각 0.20). 별도 학습이나 조정은 없다.
- cutoff: ET 09:10, 10:25, 11:25, 12:25, 13:25, 14:25, 15:25. timezone은 **ET라는 실험 가정**을 명시한다.
- 정책 가정 2개를 구분해 비교: label+60분을 완료 시각, 그 후 1분을 availability로 둔 경우와 label+120분/+1분인 경우. 이는 실제 정책이나 실제 point-in-time availability의 검증이 아니다. 지연에 대한 코드 민감도·정보 경계 검증용 가정이다.
- 최대 실행: 고정 시나리오 2회. 미래 기록 추가, availability 지연, 누락·stale 입력, timezone 누락, weights 제약의 작은 실패 사례를 검증하고 추가 후보를 만들지 않는다.
- 완료 조건: 회차별 사용 가능 관측 수·최신 시각·비중·두 시나리오 차이 기록; 입력 시각과 availability가 cutoff를 넘지 않음; 미래 값 변경이 과거 결과를 바꾸지 않음; 모든 출력이 30개 유한 비중, 각각 0~0.30, 합계 ≤1; 누락을 미래 데이터로 채우지 않음; 정상 경로와 실패 경로가 이유를 기록함.
- 보고 범위: 코드의 입력 규칙과 결과 민감도만 평가한다. 수익률·Sharpe·공식 순위로 전략 우열을 주장하지 않는다. 고정 실험 2회를 끝내면 보고하고 종료한다.
- 공식 체결 성과 비교는 미확인 정책과 정렬된 1분 체결/closing valuation 입력 확보 후 별도 단계로 진행한다.

이번에 이 후속 실험을 실행한 것은 아니다. 요청된 첫 검증과 실험 설계 보고서까지만 완료했다.

## 7. 재현 코드와 파일

추가 집계 코드: `scripts/audit_market_structure.py`. 원본 read-only, 새로운 출력 폴더만 생성한다.

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
.venv/bin/python scripts/audit_market_structure.py \
  --output docs/market_structure_reproduction
```

Git blob 대조를 재현하려면 출처 clone을 확보하고 `--reference-clone <clone 경로>`를 추가한다. clone 없이 실행하면 데이터 구조 집계만 재현하고 kit 동일성은 확인했다고 표시하지 않는다.

추가 결과: `docs/market_structure_review_20261002/market_structure_audit.json`, `observed_grid_gaps.csv`, `core_label_grid_gaps.csv`, `core_label_gaps_by_date.csv`, `irregular_time_rows.csv`, `early_close_labels_after_1300.csv`, `requirements.lock.txt`(추가 집계 당시 환경), `environment_restored.json`(최종 복원 환경). 최종 재현에는 앞서 지정한 readiness lock을 사용한다.

VS Code의 다음 실행에서는 Kernel에서 `.venv/bin/python`을 선택한다. 원래 CommandLineTools의 3.9 kernel로 계속 실행할 필요는 없다. 원본 notebook은 보존했고, 성공한 실행 결과는 위 별도 파일에서 확인할 수 있다.

모델 학습, 시장 성과 실험, 유료 API, 등록·제출, 외부 연락, 정기 예약은 실행하지 않았다. 원본 Parquet SHA256은 최초·재검증·최종 확인에서 동일하다.
