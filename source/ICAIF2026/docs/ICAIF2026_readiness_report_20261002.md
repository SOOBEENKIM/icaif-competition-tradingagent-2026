# ICAIF2026 실행·데이터·starter kit 검증 보고서

검증일: 2026-10-02 UTC. 작업 위치: `/Users/soobeenkim/Projects/ICAIF2026`.

**판정: Mac에서 실제 파일 읽기·Python 실행·프로젝트 쓰기가 가능하며, 다음 실험을 설계할 준비는 되었다. 원본 notebook과 kit의 오프라인 경로도 검증했다. 다만 현재 hourly Parquet만으로 공식 7회차 체결 백테스트나 실전 입력 준비가 완료됐다고 판단할 수 없다.** 아래 실험은 제안만 했으며 실제 시장 데이터로 전략 비중 산출, 모델 학습, 성과 실험은 실행하지 않았다.

## 1. 실행 환경과 데이터·코드 버전

- `START_HERE.txt`, `README_KO.txt`, `manifest.json`, 기존 `docs/ICAIF2026_data_audit.json`, `ICAIF2026_inspection_inventory.json`, `ICAIF2026_dot_plan.html`을 먼저 활용했다. 기존 audit의 비교 가능 18개 항목이 모두 재현됐다. 관련 상위/프로젝트 `AGENTS.md`, `.agents`, `.codex` 지침은 발견되지 않았다.
- 호스트: macOS 27.0.1, Apple arm64. 최초 기본 Python은 CommandLineTools의 3.9.6으로 kit의 Python 3.10+ 요구사항에 미달했다. 프로젝트 `.runtime/`에 CPython 3.11.17, `.venv/`에 검증용 환경을 준비했다. 시스템 Python 설정은 변경하지 않았다.
- 최초 검증 실행기: `/Users/soobeenkim/Projects/ICAIF2026/.venv/bin/python`. pandas 3.0.6, pyarrow 25.0.1, httpx 0.28.1, nbclient 0.11.0, ipykernel 7.4.0. 전체 패키지 버전은 `reports/readiness_20261002/requirements.lock.txt`, 환경은 `environment.json` 참조. 다운로드는 환경 준비에 필요한 PyPI 패키지와 uv의 Python 배포로 한정했다.
- 원본: `data/raw/hourly_market_data_2021_2026.parquet`, 7,158,693 bytes. SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`가 실행 전후 동일하며 기존 manifest와 일치한다.
- kit `competition.json`의 버전은 1.0.0. manifest에 기록된 출처 commit은 `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`. 현재 프로젝트와 kit에 `.git`이 없어 그 commit과 파일의 동일성/최신성은 이번에 원격 대조하지 않았다. **기록된 출처 commit과 독립 검증된 Git 상태를 구분한다.** 실제 사용한 kit 파일별 SHA256은 `source_hashes_before.json`으로 고정했다.

## 2. 실제 실행과 점검 결과

원본 `notebooks/01_inspect_market_data.ipynb`의 코드 셀 4개를 nbclient/IPython kernel로 각각 1회 실행했다. 오류 셀 0개. 원본 notebook은 보존하고 결과만 `01_inspect_market_data.executed.ipynb`에 저장했다. kernel 사양도 결과 디렉터리에만 두었으며 사용자 Jupyter 설정을 수정하지 않았다. 추가 Python 집계와 kit 합성 계약 검증은 `scripts/verify_readiness.py`로 1회 실행했다. 전체 Parquet/로그를 대화에 출력하지 않았다.

### 관찰 사실: 데이터

| 점검 | 결과 |
|---|---|
| 크기 | 263,001행 × 10열, 30종목, 6개 sector group |
| timestamp 범위 | 2021-01-04 09:30:00 ~ 2025-12-31 15:00:00 |
| 관측 거래일/시각 | 1,255일 / 8,805개 고유 timestamp |
| 날짜·sector 일치 | timestamp 날짜와 trading_date 불일치 0행; kit sector 매핑 불일치 0행 |
| 결측·중복 | 모든 열 null 0; ticker/timestamp 중복 0; 전체 행 중복 0 |
| 패널 빈칸 | 65개 timestamp에 일부 종목 부재; 관측 timestamp × 30 격자 대비 1,149칸 부재 |
| 가격 | 비양수/비유한 가격 0행; low ≤ open,close ≤ high 관계 위반 0행 |
| 조정 열 | 263,001행 모두 close == adj_close; 비율의 min/max/평균 모두 1 |
| 거래량 | 음수·0·비유한 volume 각각 0행 |
| 거래일별 고유 bar 시각 수 | 7개인 날 1,245일; 9개인 날 10일 |

스키마: `timestamp_et`, `trading_date`는 `timestamp[ns]`이며 timezone metadata가 없다. `ticker`, `sector_group`은 string; open/high/low/close/adj_close는 double; volume은 int64. Parquet metadata에 pandas 스키마 정보가 있으나 공급자·bar 구간·availability·조정 정책을 설명하는 항목은 확인하지 못했다.

| bar 표기 | 행 수 |
|---|---:|
| 09:30 | 37,644 |
| 10:00 | 37,588 |
| 11:00 | 37,571 |
| 12:00 | 37,571 |
| 13:00 | 37,571 |
| 14:00 | 37,512 |
| 14:30 | 23 |
| 15:00 | 37,488 |
| 15:30 | 33 |

14:30/15:30 표기는 10개 날짜, 총 56행에 나타났다. 날짜·종목 목록은 `unusual_bar_times.csv`에 저장했다. 휴일 주변/단축 거래일과 관련됐을 가능성은 **추정**이며 공식 거래소 달력이나 원천 데이터와 대조하지 않아 원인·유효성을 확정하지 않는다. 같은 날 7개 또는 9개 고유 시각이 있다는 관찰은 모든 종목이 그 시각을 갖는다는 뜻이 아니다. 격자의 부재 1,149칸도 정상 거래 일정상의 실제 결측 1,149개라는 단정이 아니다. 결측 자동 보간이나 예외 bar 삭제를 하지 않았다.

종목은 AAPL, AMZN, BA, BAC, CAT, CRM, CVX, DIS, GE, GOOGL, GS, INTC, JNJ, JPM, KO, LLY, META, MSFT, NEE, NKE, NVDA, PFE, PYPL, T, TMO, TSLA, UNH, V, WMT, XOM이며 kit universe와 정확히 일치한다. 종목별 행 수는 8,746(TMO)~8,785 범위다. 전체 및 연도별 집계는 `data_audit.json`, `rows_by_year_ticker.csv`에 남겼다. 2026이라는 파일명에도 이번 파일에 2026년 관측 행은 없다.

### 관찰 사실: starter kit 입출력·실행 경로

`vendor/starter-kit`를 작업 폴더로 지정하고 `.venv` Python으로 아래를 실행했다. 시장 데이터를 이용한 전략 실험이 아닌 kit의 합성 예제 검증이다.

1. `agents/rule_based_agent.py --data examples/synthetic_prices.json --as-of 2026-10-08T09:00:00-04:00 --phase validation --round-id validation-2026-10-08-r1 --output <임시 decision.json> --demo`: 정상 생성. 30개 weights, 양수 종목 AAPL/BAC/CAT/CRM/GE 각각 0.2, 합계 1.0. 출력 필드만 남기고 credential 필드는 결과 구조 파일에서 제거했다. demo 결정 파일은 임시 디렉터리 종료와 함께 제거했다.
2. 생성 파일을 `tools/validate_submission.py --allow-placeholders --submitted-at 2026-10-08T09:00:00-04:00`로 검사: 통과. 정확한 마감 09:10에서 거부, 일반 validator에서 placeholder 거부, 동일 출력 경로 덮어쓰기 거부를 확인했다.
3. 합성 관측의 future `available_at`를 cutoff 뒤로 옮기면 해당 AAPL 신호가 제외됨을 확인했다. 중복 timestamp와 timezone 없는 timestamp는 거부됐다.
4. `tools/evaluate.py examples/evaluation.json`: cumulative return −0.01, Sharpe 0, MDD 0.2, turnover 0.4. 계산 버전 `decision-period-sharpe1764-turnover-mean-shared-ties-decimal40-v2`.
5. `tools/auto_submit.py --help`: import/CLI 진입 성공. 네트워크 API 조회·인증·등록·제출·watch는 실행하지 않았다.

총 10개 검증 모두 통과. 명령, cwd, exit code와 짧은 stdout/stderr는 `starter_checks.json`에 저장했다. 정상 경로와 제한적인 실패 경로를 검증한 것이며 exhaustive 테스트나 서버 인증·체결 검증은 아니다.

**입력 경계:** agent는 Parquet을 직접 읽지 않는다. `observations`에 종목별 `{timestamp, available_at, close}` 목록을 제공해야 하며 timestamp/available_at는 timezone-aware여야 한다. 유효한 cutoff 이전 최근 6개 완료 close로 5구간 momentum을 계산한다. 현재 Parquet에는 `available_at`와 bar 완료 시각이 없으므로 즉시 연결 가능한 어댑터가 검증됐다고 주장할 수 없다. evaluator 입력도 가격/목표 비중이 아니라 완료 period의 `nav_before`, `nav_after_period`, `traded_notional`과 `valuation_points`다. 즉 **NAV·거래대금 궤적을 생성하는 백테스트/체결 엔진은 별도로 필요하다.**

### 재현 방법

최종 확인에서 `.venv` 설정·패키지가 성공한 검증 당시와 달라져 있음을 발견했다. 변경 주체는 확인하지 못했다. 현재 `.venv`를 덮어쓰지 않고 `.venv-readiness/`를 새로 만들어 잠긴 47개 패키지를 오프라인 캐시에서 설치했다. Python 3.11.17 및 pandas/pyarrow/nbclient/ipykernel import와 전체 lock 일치를 확인했다. 원 notebook/데이터 검증은 반복하지 않았다. 최초 실행 환경은 `environment.json`, 현재 재현 환경은 `environment_recovery.json`으로 구분한다. 앞으로 재현 명령은 별도 환경을 사용한다.

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
# 준비된 환경 사용. 새 출력 폴더를 지정해야 하며 기존 결과를 덮어쓰지 않는다.
PYTHONDONTWRITEBYTECODE=1 .venv-readiness/bin/python scripts/verify_readiness.py \
  --output reports/readiness_reproduction
```

다른 환경에서는 Python 3.11로 venv를 만들고 `reports/readiness_20261002/requirements.lock.txt`의 패키지를 설치한 뒤 실행한다. 본 스크립트에는 학습·백테스트·외부 제출 호출이 없다. notebook 결과에는 제한된 head/집계만 저장되어 있다. 원본 snapshot과 해시가 있으므로 재실행 시 과거 파일 변경 여부도 비교할 수 있다.

## 3. 공식 근거와 미확인 사항

공식 사이트는 웹 검색 도구에서 접근 오류가 발생하여 **Codex 내장 브라우저(IAB)**의 비로그인 읽기 전용 화면으로 Overview/Data/Evaluation/Terms를 확인했다. 경쟁 의사결정에 dot/LLM을 연결하지 않았다. 기존 문서의 다른 프로젝트·개인 자료·광범위 연구 관련 항목은 조사하지 않았다.

| 구분 | 근거와 결론 |
|---|---|
| 공식 설명 | [Competition 99, Overview/Data](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab): 30종목, 개발 기간 2021-01-01~2026-01-01, hourly OHLCV. 파일의 실제 관측 시작/끝은 앞 절과 다르지만 주말·휴일/기간 경계 문제인지 공급 누락인지 별도 확인 없이 결론내리지 않는다. |
| 공식 설명 | 같은 Overview: 09:30, 10:30, …15:30 ET에 시작하는 **1분봉 시가** 체결, 0.1% 총 매수+매도 거래대금 비용, long-only, 종목당 최대 0.30, 총 주식 비중 ≤1, 초기 현금 USD 1,000,000. |
| 공식 설명 | 같은 Evaluation: 4개 지표별 순위 평균; 회차 Sharpe 배수 42, overnight 포함, daily 16:00 valuation은 MDD 점검에 포함하며 별도 return이 아님. kit evaluator 구조와 일치한다. |
| 공식 설명 | 같은 Terms: LLM은 선택 사항; 실제 Official weights는 등록 agent가 생성하고 사람의 생성·선택·수정 금지. 이번 제안은 가격 기반 Python 후보만 사용한다. |
| 추가 확인 범위 | [Dataset 1833](https://hackathon2.deepintomlf.ai/datasets/1833/): bar/조정 설명 유무만 확인했다. Description은 데이터 이름뿐이고 표시는 MIT, 업로드 2026-09-24, Verified No. 이름과 플랫폼 표시가 공급 정책이나 품질 보증을 대신하지 않는다. 재다운로드하지 않았다. |
| 공식 kit 코드 | [기록된 commit의 starter kit](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/tree/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit): 현재 로컬 코드의 입력 계약과 evaluator 동작을 검증했다. 원격 최신 버전 동일성은 이번 점검 범위 밖이다. |
| 관찰→추정 제한 | 데이터의 시각 표기와 공식 체결 시각은 대부분 다르다. 같은 행 open을 공식 회차 체결가로 사용하거나 모든 timestamp에 임의 1시간을 더하는 것은 정당화되지 않는다. |
| 미확인 | bar 시작/끝 표기, 첫 09:30 구간과 마지막 구간, 실제 timezone, 정규장/장외 및 예외 날짜 원인, 실시간 available_at/지연·revision. `timestamp_et` 이름만으로 ET timezone이 증명되지 않는다. |
| 미확인 | OHLC split/dividend 조정 여부, adj_close 정의, 조정 기준일, 공급자와 수정 이력, 실시간/공식 체결 가격과의 기준 일치. close==adj_close는 비조정 가격이나 이미 조정된 가격 어느 쪽의 증명도 아니다. |
| 미확인 | 공식 live market 입력 전달 경로·권한·지연, 1분 체결/16:00 valuation 데이터, fee 반영 목표 수량 산정과 corporate actions 세부 ledger, 실제 서버 인증·응답·최신 schedule. |

추가 외부 출처는 경쟁 페이지가 직접 연결한 dataset 상세만 사용했다. 이유는 핵심 미확인인 bar/조정 정책 설명의 존재를 확인하기 위해서이며, 외부 메시지나 문의는 보내지 않았다. 원천 공급자 문서/주최자 답변 및 공식 가격 입력이 확보되어야 미확인 사항을 해소할 수 있다.

## 4. 다음 실험안 단 하나 — momentum의 거래 임계값 효과

**가설(제안):** kit의 5구간 양수 momentum 전략에 목표 비중 변경 임계값을 추가하면 수익을 크게 희생하지 않으면서 비용과 회전율을 줄일 수 있다. 성능 근거는 아직 없다.

**실행 전 조건:** historical bar 시작/종료·timezone·가격 조정 정책을 확인하고, 완료/이용가능 시각을 별도 어댑터에 기록한다. 공식 7회차 체결 1분 가격과 종가 NAV를 계산할 입력이 확보되어야 한다. 같은 hourly open을 공식 체결로 대용하지 않는다. 조건이 충족되지 않으면 성과 실행 0회로 종료하고 차단 원인만 기록한다. 현재 이 조건은 미충족이다.

**후보는 아래 4개로 고정한다.** 동일 universe, 시작 현금, 공통 비용·ledger·정보 cutoff를 사용하고 후보를 추가하지 않는다.

| 후보 | 고정 규칙 |
|---|---|
| C0 현금 | 모든 종목 0.0; 성과·비용 대조군 |
| C1 분산 보유 | 첫 유효 회차에 30종목 동일 비중 배분, 이후 수량 유지; 거래 없이 drift 허용, 제약 위반 시 공통 사전 정의 처리 |
| C2 kit momentum | 완료·이용가능 close 6개로 5구간 수익률; 양수 상위 최대 5종목 각 0.2, 나머지 현금; 동점 ticker 순 |
| C3 임계값 momentum | C2 목표와 거래 직전 현재 주식 비중의 L1 차이가 0.10 이상일 때만 C2 목표로 재균형; 미만이면 기존 수량 유지. 초기 현금 배분·제약 안전 처리는 명시적으로 동일하게 적용 |

C1의 drift로 0.30 cap을 넘으면 다음 유효 회차에 초과 종목을 0.30 목표로 축소하고 나머지 현금으로 둔다. 모든 후보에 같은 cap 안전 처리를 우선 적용한다. 가격/관측 부족은 0비중 청산으로 바꾸지 않고 그 회차 기존 수량 유지 및 이유 기록으로 처리한다. 충분한 신호가 없는 kit 정상 cash 규칙과 데이터 장애를 구분한다.

**데이터 구간:** 2021~2023은 어댑터·엔진 구현 검증 및 warm-up 전용(모델 학습 없음), 2024는 사전 정의 후보 비교, 2025는 후보·임계값·정책 고정 후 holdout 평가. 각 평가 연도 시작은 독립 현금 USD 1,000,000으로 reset하고 과거 close만 warm-up에 사용할 수 있다. 무작위 분할·미래 행/미래 수정 정보를 넣지 않는다. 먼저 2024 4개 결과를 완료·동결한 뒤 2025 4개를 1회씩 실행하며 holdout으로 다시 조정하지 않는다.

**최대 실행 횟수:** 후보×평가 기간 8회(4×2). 구현 오류로 중단한 실행의 재시도는 전체 최대 2회, 실패 시도 포함 총 10회 이하. 성공 결과 재실행·추가 후보·추가 hyperparameter 검색은 금지. 15거래일 비중첩 구간별 요약은 기존 NAV 궤적을 집계할 뿐 전략 재실행으로 확장하지 않는다.

**완료 기준:** 네 후보의 2024/2025 결과표, 비용 포함 4지표·거래대금·회차 누락/예외·15거래일 구간 분포, 입력/코드 해시와 결정 로그를 저장한다. C3 vs C2의 회전율 및 순수익 변화와 Pareto 관계를 보고하고, 다른 팀 데이터 없이 공식 순위를 주장하지 않는다. C3는 2024에서 turnover 감소, 누적수익 열위 1%p 이하, MDD 악화 1%p 이하를 모두 만족할 때만 채택 후보로 표시한다(이는 연구상의 사전 기준이며 공식 규칙이 아니다). 2025는 최종 확인 보고만 하고 재선택하지 않는다. 기준 미충족도 정상적인 완료 결과다.

**즉시 종료 기준:** 원천 정책/체결 입력 미확보, cutoff 누수, 가격 기준 불일치, 제약/ledger 불일치, 보호 원본 hash 변경, 최대 횟수 도달. 오류가 남으면 후보 확대 없이 실행 실패/미완료를 보고한다. 등록·제출·유료 API·정기 예약·LLM 의사결정은 이 실험에 포함하지 않는다.

## 5. 원본 보존 및 변경 파일 목록

검증 시작 전 보호 대상 `data/`, `vendor/`, 원본 `notebooks/`, 기존 `docs/` 52개 파일의 SHA256을 저장하고 실행 직후 다시 비교했다. **원본 데이터·kit·기존 문서·원본 notebook 모두 byte 단위 무변경**, 삭제 없음. 이번 결과는 추가 파일로 저장했다. 최종 확인은 `project_changes.json` 참조. `.runtime/`, `.venv-readiness/`는 새 환경이므로 개별 라이브러리 파일을 본문에 나열하지 않고 디렉터리 단위로 기록한다.

- 추가: `docs/ICAIF2026_readiness_report_20261002.md` (이 보고서)
- 추가: `scripts/verify_readiness.py` (재현 코드)
- 추가: `reports/readiness_20261002/`의 `data_audit.json`, `environment.json`, `source_hashes_before.json`, `preservation.json`, `starter_checks.json`, `synthetic_decision_structure.json`, `synthetic_evaluation.json`, `rows_by_year_ticker.csv`, `incomplete_timestamps.csv`, `unusual_bar_times.csv`, `requirements.lock.txt`, `01_inspect_market_data.executed.ipynb`, `official_sources.json`, `environment_recovery.json`, `project_changes.json`
- 추가: 같은 결과 디렉터리의 로컬 Jupyter kernel 사양·IPython runtime 파일. credential-bearing 결정 파일은 보존하지 않는다.
- 추가: `.runtime/` Python 배포, 최초 `.venv/` 환경 준비와 별도 `.venv-readiness/` 재현 환경. 최초 `.venv`는 이후 외부 변경이 관측돼 최종 버전을 보증하지 않는다.
- 기존 파일 수정/삭제: 없음. 환경 설치를 제외한 notebook/데이터/kit 검증은 한 번만 수행했고, 모델 학습·시장 성과 실험·공식 제출은 0회다.
