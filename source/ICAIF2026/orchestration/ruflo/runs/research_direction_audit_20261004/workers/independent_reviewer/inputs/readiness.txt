# ICAIF2026 데이터·starter kit 최종 준비 점검

## 판정과 범위

Mac 프로젝트 `/Users/soobeenkim/Projects/ICAIF2026`의 읽기, Python 실행, 결과 쓰기가 실제로 가능하다. **다음 실험 설계 준비는 완료했으나 공식 체결 성과 실험의 입력 준비는 미완료다.** 이번 위임에서는 모델 학습·시장 성과 실험·등록·제출을 실행하지 않았다. 기존 프로젝트의 과거 모델 결과는 이번 검증 실행과 구분한다.

기존 `docs/ICAIF2026_readiness_report_20261002.md`, audit, `START_HERE.txt`, manifest 및 공식 확인 기록을 먼저 활용했다. 최초 검증의 보호 파일 52개 중 현재 notebook의 해시와 코드 셀이 달라졌으므로, 현재 notebook과 합성 kit 계약을 기존 검증 코드로 한 차례 재검증했다. 기존 데이터·kit 해시는 유지됐다. 프로젝트 관련 별도 AGENTS.md/.agents 지침은 기존 조사에서 없었고 프로젝트에 .agents 디렉터리도 없다. 개인 자료·다른 프로젝트는 조사하지 않았다.

## 1. 실행 환경·버전

- macOS 27.0.1 arm64; 실제 실행기 `.venv-readiness/bin/python`, Python 3.11.17, pandas 3.0.6, pyarrow 25.0.1. 환경 추가 설치나 기존 환경 수정 없음. 이번 패키지 lock과 환경 정보는 새 결과 디렉터리에 저장했다.
- 데이터 7,158,693 bytes, SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`. 실행 전후·기존 manifest 모두 일치.
- kit 자체 버전 1.0.0; manifest 기록 출처 commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`. 로컬 Git 메타데이터가 없어 원격 commit 동일성/최신성을 독립 검증하지 않았다. 사용한 실제 파일 버전은 `source_hashes_before.json`으로 고정했다.
- 현재 원본 notebook SHA256 `c74294cbabc1204aef13d120b6b8cb0daed60e6752aa8fc85b8988679da2ee02`. 최초 보고서 당시 원본 SHA와 다르며 변경 주체/이력은 확인하지 않았다. 이번 실행은 현재 원본을 수정하지 않았다.

## 2. 실제 점검 결과와 재현

현재 notebook의 코드 셀 4개를 nbclient/IPython kernel로 1회 실행했고 오류 0개였다. 이어 Python 집계와 합성 kit 검증 10개 모두 통과했다. 원본 notebook 대신 새 `01_inspect_market_data.executed.ipynb`에 실행 출력을 남겼다.

| 관찰 항목 | 결과 |
|---|---|
| 데이터 | 263,001행 × 10열, 30종목, 6 sector group |
| 실제 기간 | 2021-01-04 09:30 ~ 2025-12-31 15:00; 2026 관측 없음 |
| 시간 | 1,255 거래일, 8,805 고유 timestamp; timezone metadata 없음 |
| 스키마 | timestamp_et/trading_date: timestamp[ns]; ticker/sector_group: string; OHLC/adj_close: double; volume: int64 |
| 결측/중복 | 모든 열 null 0; ticker/timestamp 및 전체 행 중복 0 |
| 패널 | 65 timestamp에 일부 종목 부재; 관측 timestamp×30 격자 대비 1,149칸 부재 |
| 가격 | 비양수·비유한 0; low≤open,close≤high 위반 0 |
| 조정 열 | 모든 행 close==adj_close; 조정 정책의 증명은 아님 |
| 거래량 | 음수·0·비유한 각각 0 |
| bar 분포 | 09:30 37,644; 10:00 37,588; 11/12/13:00 각각 37,571; 14:00 37,512; 14:30 23; 15:00 37,488; 15:30 33 |
| 날짜별 bar | 7시각 1,245일, 9시각 10일; 예외 14:30/15:30 총 56행 |
| universe | kit 30종목과 정확히 일치; 날짜·sector 매핑 불일치 0 |

65 timestamp의 부재는 실제 거래 가능한 일정상의 결측인지 미확인이다. 예외 bar의 단축 거래일 관련성은 추정이다. 삭제·보간을 하지 않았다. 종목 목록과 연도별 행 수, 예외 bar 목록은 JSON/CSV 집계로 저장했다.

kit은 Parquet 직접 입력이 아니라 `observations`의 종목별 timezone-aware `{timestamp, available_at, close}` 목록을 받는다. 합성 agent→decision JSON→validator 경로가 통과했다. 30개 weights, 양수 5종목 각각 0.2, 합계 1.0을 확인했다. 미래 available_at 제외, 중복/naive timestamp 거부, deadline·placeholder·덮어쓰기 거부도 확인했다. `tools/evaluate.py examples/evaluation.json`은 return −0.01, Sharpe 0, MDD 0.2, turnover 0.4를 재현했다. auto_submit은 `--help`만 호출했다.

Evaluator는 완료 period의 nav_before/nav_after_period/traded_notional/valuation_points를 받으므로 가격→거래→NAV 엔진은 별도로 필요하다. 현재 Parquet에는 available_at가 없어 공식 입력 어댑터의 정확성을 보증할 수 없다.

재현 코드: `scripts/verify_readiness.py`. 아래 명령은 학습/백테스트/제출 없이 검증만 수행하며 새 출력 폴더를 요구한다.

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-readiness/bin/python scripts/verify_readiness.py \
  --output reports/readiness_reproduction_new
```

실제 이번 실행 출력은 `reports/readiness_delegation_recheck_20261003/`에 있다. 최초 실행과 달리 현재 notebook 버전을 검증한 것이므로 기존 결과를 덮어쓰지 않았다.

## 3. 공식 근거·추정·미확인

[공식 competition 99 페이지](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab)는 이번 웹 도구에서 접근 오류였다. 이번에 브라우저를 새로 사용하지 않았으며, 기존 `reports/readiness_20261002/official_sources.json`의 **Codex 내장 브라우저(IAB), 비로그인 읽기 전용** Overview/Data/Evaluation/Terms 확인을 사용했다. 아래는 그때 공식 설명의 기록으로, 현재 사이트 최신성의 새 확인은 아니다.

- 공식 설명 기록: 개발 기간 2021-01-01~2026-01-01 hourly OHLCV, 30종목; 09:30/10:30/…/15:30 ET 시작 1분봉 시가 체결; 총 매수+매도 대금 0.1% 비용; long-only, 종목 cap 0.30, 합계≤1, 초기 현금 USD 1m.
- 공식 설명 기록: 수익/회차 Sharpe/MDD/turnover 순위 평균. Sharpe 배수 42, overnight 포함, daily16:00 valuation은 MDD에 포함하며 별도 return 아님. 로컬 합성 evaluator와 정합적이다.
- 공식 Terms 기록: LLM은 선택 사항, Official weights는 등록 agent가 생성한다. 이번 점검/제안에는 dot/LLM 의사결정을 연결하지 않았다.
- 관찰 사실: timestamp metadata에 timezone/시작·종료/available_at 정책이 없고 모든 close==adj_close다. **bar 시작 또는 종료 의미, ET 시간대, split/dividend 조정 여부를 확정하지 않는다.**
- 추정: 예외 시각의 단축 거래일 관련성. 원천·달력 대조 없이 원인 확정 금지.
- 미확인: bar 구간, availability 지연/revision, 공급자·가격 조정 기준일/corporate actions, 공식 1분 체결/16:00 가격 입력과 실시간 전달 경로, kit 원격 최신성, 서버 인증·체결.

기존에 직접 연결된 [dataset1833](https://hackathon2.deepintomlf.ai/datasets/1833/) 설명에서도 bar/조정 정책 설명을 확보하지 못했다. 이번 추가 외부 출처 조사는 없다. 미확인을 해소할 최소 자료는 원천 정책과 공식 체결·valuation 입력이다.

## 4. 다음 실험안 단 하나: momentum 재균형 임계값

**제안만 하며 이번 실행 횟수는 0이다.** 가설은 kit 5구간 양수 momentum의 비중 변경 임계값이 비용과 turnover를 줄이는지다. 정책/입력 미확인 상태에서는 실행하지 않는다.

고정 후보 4개: C0 현금, C1 30종목 동일비중 최초 매수 후 수량 유지, C2 완료·이용가능 close 6개 기반 양수 momentum 상위 최대5종목 각0.2(ticker 동점 처리), C3 C2 목표와 직전 실제 비중 L1 차이≥0.10일 때만 재균형. 공통 cap0.30 안전 처리 우선, 가격/관측 장애 시 청산 대신 수량 유지+사유 기록. C1 drift cap 초과는 다음 유효 회차 초과분만 축소해 현금 유지한다.

데이터: 2021~2023 어댑터/엔진 검증·warm-up, 2024 고정 후보 비교, 2025 동결 후 별도 기간의 기술적 비교. **프로젝트에 이미 2025를 사용한 과거 결과가 존재하므로 2025를 미열람 독립 holdout으로 주장하지 않는다.** 이 실험으로 독립 일반화 성공을 인증하지 않는다. 각 연도 USD1m 독립 reset; warm-up은 당시 과거 이용가능 관측만 사용한다.

예산: 4후보×2기간=8 성과 계정 실행(현금/동일비중 대조군 포함). 실패·smoke·재시도까지 모두 포함 총10회 이하; 추가 모델/후보 없음. 실행 전 잠금 원장으로 각 호출을 예약하고 한도에서 차단해야 한다. 기존 NAV로 15일 구간 집계를 만드는 것은 새 실행이 아니다. 이번 승인으로는 실행하지 않으며 미래 실행에는 별도 승인이 필요하다.

선택/완료: 비용 포함4지표·fee·거래대금·누락·구간 분포·코드/입력 해시와 결정 로그를 저장한다. 2024에서 C3가 C2보다 turnover 감소, return 열위≤1%p, MDD 악화≤1%p를 모두 만족할 때만 채택 후보로 표시한다. 이는 연구 기준이고 공식 기준이 아니다. 2025는 보고만 하고 재튜닝하지 않는다. 미충족도 정상 완료다.

즉시 종료: bar/조정·공식 가격 미확보이면 성과0회; cutoff 누수, 가격 기준/ledger/제약 불일치, 원본 hash 변화, 총10회 한도 도달이면 중단한다. 현재 실행 전 조건은 미충족이다.

## 5. 보존·변경 목록·차단 기록

이번 검증 전후 data/vendor/notebooks/기존docs 보호90파일 모두 byte 무변경, 데이터 manifest 일치, 삭제 없음(`preservation.json`). 최초52파일 스냅샷과의 차이는 이미 존재했던 원본 notebook 한 파일이며 이번 변경으로 계산하지 않는다.

이번 추가: 이 docs 보고서와 `reports/readiness_delegation_recheck_20261003/`의 실행 notebook, audit, environment, requirements.lock, 원본hash, preservation, starter_checks, synthetic 구조/evaluation, 종목·연도/불완전 timestamp/예외시각 CSV, 로컬 Jupyter/IPython 부속 파일, 최종 변경 목록·공식 접근 상태. 기존 코드·데이터·kit·과거 보고서를 수정하지 않았다. 결정 credential-bearing 임시 파일은 보존하지 않았다.

세션 복원 요약에 포함된 후속 연구 지시와 현재 위임의 제안-only 범위가 충돌하여 새 calibration 실험 호출을 잘못 시도했다. **자동 승인 검토가 현재 위임의 학습/실험 금지를 근거로 프로세스 생성을 거부했다. 모델/실험은 시작하지 않았으며 우회하지 않았다.** 이후 실제 실행은 현재 notebook와 합성 kit 검증으로 한정했다. 이 첫 점검 완료에는 추가 승인이나 Mac 권한 조치가 필요 없다. 모델 실험 재개는 현재 승인 범위 밖이며 별도 명시적 승인 전에는 실행하지 않는다.
