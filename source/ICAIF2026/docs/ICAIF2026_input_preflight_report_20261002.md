# ICAIF2026 전처리·agent 입력 품질 검증 완료 보고서

검증일: 2026-10-02 UTC. 프로젝트: `/Users/soobeenkim/Projects/ICAIF2026`.

**완료:** 실제 Mac 경로 접근을 다시 확인하고, 원본을 보존한 정렬·종목별 존재 여부·누락 및 예외 label 표시·입력 품질 검증 코드를 구현하여 실행했다. 미확인 정책 없이 가능한 검증을 마쳤다. **실제 Parquet의 agent 입력 변환은 차단 상태**이며, 정책을 추정해 timestamp/available_at를 생성하지 않았다. 모델 학습·시장 성과 실험·전략 비중 생성·외부 문의 전송·등록·제출은 0회다.

## 우선 자료 및 이전 보고서와의 차이

`docs/ICAIF2026_review_conclusion_20261002.md`를 가장 먼저 읽고 우선했다. 이전 readiness 결과, `docs/market_structure_review_20261002/market_structure_audit.json`, `environment_restored.json`, 기존 구조 집계 코드와 kit 입력 guide를 재사용했다. 원 notebook, 전체 kit smoke test, 거래소 달력 조사, Git clone 대조를 반복하지 않았다.

- 이전 보고서의 `.venv` 변경 주체 미확인 표현은 review의 후속 설명(두 대화의 환경 준비가 겹쳤으며 복원 완료)으로 보완됐다. 이번에는 보존된 `.venv-readiness`만 사용하여 새 환경 설치·기존 `.venv` 변경을 하지 않았다. **이번 새 전처리와 합성 품질 테스트가 `.venv-readiness`에서 실제 실행됐다.** 이전에 이 환경에서 전체 원 notebook 재현까지 검증한 것은 아니며, 이번에도 notebook을 재실행하지 않았다.
- kit commit 동일성은 review의 45개 Git blob byte 대조 완료 기록을 근거로 재사용한다. 기존 readiness의 'manifest commit 독립 미검증'은 당시 범위의 한계였고 후속 review에서 보완됐다. 이번에는 Git 최신성/원격 clone을 추가 조사하지 않았다.
- 누락 1,149칸은 진단 격자의 부재다. review의 기본 label 605칸/예외 label 544칸 구분과 조기 종료 label 설명을 유지했다. 새 구현의 비교 가능 5개 집계가 기존 구조 결과와 모두 일치한다.
- review의 다음 단계는 성과 비교 이전 입력 검증이었다. 다만 review에 제안된 ET 및 label+60/120분, availability+1분 가정 시나리오는 **실제 정책이 아니며 이번에는 채택/실행하지 않았다.** 이번 승인 범위에 맞춰 정책 없는 정렬·표시와 합성 계약 검증으로 구현했다. 실제 데이터로 momentum을 호출하거나 비중을 만들지 않았다.

## 실제 실행 환경·명령·버전

호스트 macOS 27.0.1 arm64, Python 3.11.17. 실행기 `.venv-readiness/bin/python`, pandas 3.0.6, pyarrow 25.0.1. 환경·코드 SHA256·기록된 kit commit은 `docs/input_preflight_20261002/environment.json`, 패키지 pin은 같은 폴더의 `requirements.lock.txt`에 저장했다. kit 출처 commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`, kit version 1.0.0은 이전 검증과 동일하다.

실제 실행 명령은 아래 두 개이며 각각 1회 성공했다.

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-readiness/bin/python scripts/prepare_agent_inputs.py \
  preprocess --output docs/input_preflight_20261002
PYTHONDONTWRITEBYTECODE=1 .venv-readiness/bin/python scripts/test_agent_input_quality.py \
  --output docs/input_preflight_20261002/validation_tests.json
```

재현 시에는 새 출력 폴더와 새 테스트 결과 파일명을 지정한다. 출력 디렉터리/파일은 덮어쓰지 않는다. 전처리 명령에는 네트워크 호출이 없으며, `validate` CLI도 로컬 JSON만 읽는다.

## 전처리 결과와 자료 사용법

원본 263,001행 전부를 유지하고 `ticker`, `timestamp_et`, `source_row_index` 순으로 안정 정렬했다. 종목별 label 시각 단조 증가를 확인했다. source_row_index로 역정렬해 원본 10열의 값·dtype·행을 정확 비교했으며 일치했다. label은 원래 naive timestamp 그대로다. timezone localization/conversion, 시각 이동, 가격 조정, 관측 보간, 행 삭제·중복 제거를 수행하지 않았다.

| 산출물 | 용도와 관찰 결과 |
|---|---|
| `sorted_flagged_observations.parquet` | 원본 10열 + 원래 행 위치 + 12개 품질/정책 flag. 분석용이며 즉시 agent 입력 파일이 아니다. |
| `observed_time_ticker_presence.parquet` | 관측 label 8,805개 × 공식 30종목 = 264,150칸. 존재 여부 Boolean; 1,149칸 부재. |
| `core_label_ticker_presence.parquet` | 기존 관찰의 기본 7 label × 1,255일 × 30종목 = 263,550칸. 605칸 부재. 공식 기대 정규장 달력이 아닌 진단 격자. |
| `observed_label_absences.csv`, `core_label_absences.csv` | 각 격자의 부재 위치. 미래 값으로 채우지 않는다. |
| `ticker_presence_summary.csv` | 30종목 각각 관측 행 수·진단 격자 크기·부재 수. observed grid 대비 종목당 20~59칸 부재. |
| `exception_label_flags.csv` | 예외 label 또는 기존 확인된 조기 종료일의 13:00 경계/그 뒤 label의 위치·flag. 가격값 없이 표시. |
| `preprocessing_results.json` | 실행 집계와 이전 집계 비교 결과. |
| `real_data_agent_gate.json` | 실제 자료의 입력 export 차단 사유. |

새 flag 집계는 noncore label 56행, 기존 알려진 조기 종료일 2,020행, 그 날 13:00 뒤 label 520행, 13:00 경계 label 300행이다. 중복 key·가격 기본 조건·OHLC 관계·날짜·sector 매핑 이상 flag는 각각 0행이다. 시간/가격 정책 미확인 및 availability 부재는 **전체 263,001행**에 표시했다.

조기 종료 날짜는 기존 review의 거래소 1차 자료 대조 결과를 재사용했다. 실제 historical timezone/bar 구간이 미확인인 만큼 '13:00 뒤 label'을 정규장 위반·장외·오류·매매 불가로 자동 분류하지 않는다. `known_early_close_date`는 날짜에 대한 참고 정보다. 격자 flag에는 진단용이며 기대 거래 달력이 아니라는 표시가 포함된다.

## Agent 입력 계약 및 실패 처리

`prepare_agent_inputs.py`의 `validate_agent_input`은 kit 앞단에 둘 수 있는 **독립 검증 함수**다. 아직 live runner나 kit agent와 자동 연결하지 않았다. 가격 전략을 호출하지 않으며 제출 파일·비중을 생성하지 않는다.

기본 입력은 kit와 같은 `{"observations": {"<ticker>": [{"timestamp": ..., "available_at": ..., "close": ...}]}}`다. 시장 timestamp는 **완료 close 시각**, available_at는 그 관측/선택한 revision이 실제 이용 가능해진 시각, 두 시각은 명시적 UTC offset 포함, close는 양의 유한 JSON 숫자여야 한다. numeric string·bool·NaN/Infinity·중복 JSON key·동일 종목의 중복 시장 시각·알 수 없는 종목·잘못된 envelope/필드를 거부한다. offset가 달라도 동일 UTC instant면 중복으로 본다. 미래 행을 포함한 모든 제공 행의 형식과 가격을 검사한다.

추가로 이번 프로젝트 검증기는 다음을 요구한다. 이는 **공식 규칙을 새로 선언한 것이 아니라 입력 품질 gate의 명시적 구현 선택**이다.

1. 30종목 모두 제공하며 각각 cutoff 이전 완료/이용가능 close 6개 이상. kit는 subset과 짧은 이력을 허용하여 zero target을 만들 수 있지만, 이 gate는 입력 장애로 인한 청산을 막기 위해 전체 입력을 차단한다.
2. `bar_completion`, `timezone`, `price_convention`, `availability_revision`, `session_calendar` 정책마다 confirmed 값·설명·근거 reference가 있어야 한다. 빈 `unconfirmed_policy.template.json`을 제공했다. 값이 없으면 임의 정책을 채택하지 않는다. **confirmed/evidence는 호출자의 선언이고 프로그램이 문서의 진실성을 인증하지 않는다.** 실제 근거 검토가 별도 필요하다.
3. 호출자가 근거 있는 `expected_grid`(완료 시각, 순서·중복·cutoff 검사)와 `max_age_seconds`(명시적으로 정한 신선도 기준)를 제공해야 한다. 시간 간격·정규장 달력·stale 한계에 자동 기본값을 두지 않는다. 최근 6개 eligible 시각을 기대 grid의 마지막 6개와 비교하여 충분한 행 수만으로 놓칠 수 있는 관측 gap도 차단한다.
4. 정상 미래/지연 행은 timestamp와 available_at가 모두 cutoff 이하여야만 eligible이다. 미래/지연 행은 제외 수를 기록하고, 제외로 이력이 부족해지면 입력 전체를 차단한다. 자동 보간·latest-only 대체·늦게 공개된 revision 채택을 하지 않는다.

실패 결과는 `status=BLOCKED`, `action=DO_NOT_CALL_AGENT`, `eligible_observations=null`이며 종목별 이유·입력 수·eligible 수·제외 수·최신 완료 시각·age를 기록한다. CLI exit code는 2다. 성공 상태도 '선언된 입력 계약 검사 통과'일 뿐 공식 정책·실제 거래 가능성·정시 제출·체결 가능성을 보증하지 않는다. 통합 caller가 BLOCKED 결과를 준수해야 하며 자동으로 현금 비중이나 기존 비중을 출력하는 기능은 없다. 공식 무제출의 기존 수량 유지 규칙과 zero target의 청산 효과를 혼동하지 않도록 했다는 설계다.

`validate_weights`는 별도의 출력 형식 검사만 제공한다: 공식 30개 ticker 정확히 포함, bool/string/nonfinite 거부, 각 0~0.30, Decimal 합계 ≤1. 값을 계산·수정하지 않는다. agent envelope export에는 credential을 넣지 않는다.

## 실제 검증 커버리지

`validation_tests.json`에 **합성 검사 31개 / 31개 통과**를 저장했다. synthetic fixture 시각/가격/정책은 의도적으로 만든 검증 자료이며 원본 label에서 추정해 만든 데이터가 아니다.

- 30종목 정상 입력과 역순 입력 정렬의 동일성.
- 미래 행 추가·미래 close 변경에도 과거 선택 관측이 동일함. 전략 weights나 수익률이 아닌 입력 선택의 불변성 검사다.
- 종목 누락, 6개 미만, 6개가 있어도 기대 grid gap, 중복 시장 시각, unknown ticker.
- naive timestamp/cutoff, availability가 완료보다 빠름, 최신 행 공개 지연, stale.
- 문자열/bool/음수/nonfinite close, malformed 미래 행, JSON duplicate key 및 NaN literal.
- 정책·grid·freshness 설정 부재, 미래 grid 차단.
- zero weight 합성 형식의 통과 및 cap/합계/universe/bool 위반의 거부.
- `validate` CLI 실제 호출에서 미확인 정책의 exit 2와 usable observations 없음 확인.

정렬·flag 전처리 1회, 합성 테스트 묶음 1회만 실행했다. 정책 가정 시나리오·학습·market momentum·성과 비교·notebook 전체 재실행은 하지 않았다. 실제 availability 원천 증빙, 허위 evidence 판별, 수정 이력 재구성, 실제 회차 업로드 창/마감 eligibility, 서버 응답·live feed·체결 ledger는 이 검증으로 다뤄지지 않는다.

## 공식 정책 확인 결과와 성과 실험 전 입력

대회 URL의 웹 도구 접근 오류 후 **Mac Codex 내장 브라우저(IAB), 비로그인, 읽기 전용**으로 Overview/Data와 그 페이지에서 연결된 Dataset 1833을 확인했다. 연결된 공식 kit의 해당 commit `docs/rule_based_agent.md`는 웹 도구와 로컬 파일로 확인했다. 로그인·다운로드·외부 메시지·등록·제출을 하지 않았다. 확인 범위와 시각·URL은 `official_sources.json`에 기록했다.

- [Competition Overview/Data](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab)는 개발 자료를 hourly OHLCV라고 설명하고 공식 체결은 회차별 **1분봉 open**이라고 명시한다. historical label의 시작/끝, 실제 구간과 조정 정책을 설명하는 근거는 해당 화면에서 확인되지 않았다.
- [Dataset 1833](https://hackathon2.deepintomlf.ai/datasets/1833/)은 Description에 파일 이름만 있다. bar·가격 정책 설명이 없다.
- [공식 kit 입력 guide](https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/rule_based_agent.md)는 timestamp를 완료 close 시각, available_at를 관측/revision의 이용가능 시각으로 정하고 일관된 가격 convention을 요구한다. 이는 **agent가 원하는 입력 계약**이며 제공 Parquet의 timestamp_et가 그 완료 시각이라는 증거가 아니다.

성과 실험 전에는 (a) historical bar 실제 구간·timezone·session/단축일 정책, (b) OHLC/adj_close의 split/dividend 조정·기준일·live/체결 가격과의 기준, (c) 당시 availability 및 revision 이력 또는 그 한계를 명시하는 승인된 대체 평가 범위, (d) 날짜/종목별 기대 완료 관측 grid와 명시적 freshness 기준, (e) 정렬된 공식 1분 체결 가격·closing valuation 자료·비용/수량 ledger 사양이 필요하다. hourly open을 공식 체결가로 대체하지 않는다. 현재 a~c는 미확인/부재이므로 실제 agent 입력 export도 미완료다. 정책 없는 독립 검증의 완료를 성과 실험 준비 완료로 확대하지 않는다.

주최자 질문은 `docs/ICAIF2026_organizer_questions_draft_20261002.md`에 **초안만** 저장했다.

## 원본 보존·변경 목록

원본 SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`는 전후 같고 manifest와 일치한다. 원본 데이터·kit·notebook·우선 review/집계·manifest 보호 대상 50개 파일 모두 byte 무변경이며, 기존 보고서는 덮어쓰지 않았다. 이전 52개 검증과 이번 50개는 snapshot 대상 집합이 다르므로 개수 차이를 변경 발생으로 해석하지 않는다.

이번 추가 파일은 아래뿐이다. 개별 산출물 파일/크기/hash는 `docs/input_preflight_20261002/changed_files.json`에 저장했다.

- `scripts/prepare_agent_inputs.py`, `scripts/test_agent_input_quality.py`
- `docs/ICAIF2026_input_preflight_report_20261002.md` (이 보고서)
- `docs/ICAIF2026_organizer_questions_draft_20261002.md`
- `docs/input_preflight_20261002/`의 정렬·존재 여부 Parquet, 부재·예외 CSV, 집계·정책 gate·합성 테스트·환경/lock·원본 보존·공식 출처·변경 목록 JSON

파생 sorted Parquet은 원본 가격을 포함하므로 로컬 분석 산출물로만 사용한다. 대화에는 스키마/집계/검증 결과만 전달했다. 미확인 값은 채우지 않았으며 제출 가능한 실전 decision 파일은 생성하지 않았다.
