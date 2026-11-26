# ICAIF 2026 대회 규칙과 starter kit 구현 기준

2026년 10월 8일 기준으로 대회 참가 조건, 실행 일정, 평가식, 제출 계약, 자동 제출 코드와 현재 LW_RISK25 후보의 연결 지점을 정리했다. 대회의 목표는 실제 15거래일 동안 만들어 낸 네 지표의 상대 순위를 평균하여 낮추는 것이다. 수익률 예측의 정확도, 전략의 금융 성과, 제출 시스템의 안정성, 실제 대회 등수는 각각 따로 평가해야 한다.

확인한 버전은 공식 저장소 commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`이다. 저장소 전체 46개 파일 중 starter kit는 45개이다. 노션 규칙 페이지의 Overview, Data, Evaluation, Terms 텍스트와 Files 및 Phases 이미지, 현재 구현 기록 2026.10.07을 확인했다. 공개 일정 API는 2026-10-08 13:56:06 KST 응답 기준으로 번들 일정의 119개 라운드와 모두 일치했다. 계좌 거래와 개인 인증이 필요한 서버 조회는 이 규칙 검토에 포함하지 않았다.

## 참가 조건과 대회 단계

팀은 최대 5명이다. 팀장도 명단에 있어야 하며, 전원이 서로 다른 활성 Codabench 계정을 가지고 있어야 한다. 이메일은 각 계정과 일치해야 하고 한 계정은 여러 팀에 속할 수 없다. 팀 이름은 고유해야 한다. 별도 Organization 생성이나 초대 페이지는 필요하지 않다.

공식 기간의 포트폴리오 결정은 등록한 에이전트가 생성해야 한다. 사람이 파일을 업로드하는 것은 가능하지만, 사람이 비중을 만들거나 여러 출력 중 하나를 수동 선택하거나 출력 비중을 수정해서는 안 된다. LLM은 필수가 아니다. 최종 순위와 수상에는 방법·코드·모델 제출과 재현성 심사 통과가 필요하다. [공식 Terms](https://hackathon2.deepintomlf.ai/competitions/99/)

| 단계 | ET 기준 | 한국시간과 의미 |
| --- | --- | --- |
| 등록 시작 | 9월 20일 00:00 | 9월 20일 13:00 |
| 검증 참가 자격 등록 종료 | 10월 8일 00:00 미만 | 10월 8일 13:00 미만 |
| 실시간 검증 | 10월 8일과 9일 미국장 | 14라운드, 별도 100만 달러 계좌 |
| 공식 참가 등록 종료 | 10월 12일 00:00 미만 | 10월 12일 13:00 미만, 공지의 12:59에 대응 |
| 공식 대회 | 10월 12일부터 30일까지 미국장 | 15거래일, 105라운드, 새 100만 달러 계좌 |
| Final 접수 시작 | 10월 30일 16:00 | 10월 31일 05:00 |
| Final 최종 접수 시각 | 11월 3일 23:59:00까지 포함 | 11월 4일 13:59:00까지 포함 |
| 수상 발표 | 11월 10일 | 발표 시각은 명시되지 않음 |

Validation 성과와 포지션은 Official로 이어지지 않는다. 통합 Codabench Phase의 종료 표시인 11월 11일 14:00 KST는 등록·거래·Final 제출 마감을 연장하는 근거가 아니다. Final에는 11월의 ET 오프셋 -05:00이 적용되므로 10월의 ET+13시간을 그대로 사용하면 한 시간 틀린다. [전체 일정](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/competition.json)

수상 팀에는 ICAIF 발표 기회와 UCL 환급 정책에 따른 팀당 750파운드, 총 최대 1,500파운드의 여행 지원이 공지되어 있다. 실제 지원 절차와 자격은 주최 측 공지를 따른다. [공식 Overview](https://hackathon2.deepintomlf.ai/competitions/99/)

## 거래 대상과 포트폴리오 제약

| 그룹 | 종목 |
| --- | --- |
| 기술 | AAPL, MSFT, NVDA, INTC, CRM |
| 금융 | JPM, BAC, GS, V, PYPL |
| 헬스케어 | LLY, JNJ, UNH, PFE, TMO |
| 소비재 | AMZN, TSLA, WMT, NKE, KO |
| 산업재와 에너지 | CAT, GE, BA, XOM, CVX |
| 통신과 유틸리티 | GOOGL, META, DIS, T, NEE |

섹터 구분은 종목 목록을 정리하기 위한 것이다. 섹터별 필수 배분 규칙은 없다. 모든 결정에는 30종목이 정확히 한 번씩 있어야 하며, 미보유 종목도 0으로 포함한다. 현금은 별도 31번째 키가 아니라 1에서 주식 비중 합을 뺀 잔여분이다. [종목 원본](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/universe.json)

- 초기 현금은 Validation과 Official 각각 USD 1,000,000이다.
- 매수 포지션만 허용하고 공매도와 레버리지는 금지한다. 소수점 수량은 허용한다.
- 종목별 목표비중은 0 이상 0.30 이하이며, 주식 비중 합은 1 이하이다.
- 숫자 문자열, boolean, NaN, 무한대, 중복 JSON 키와 알 수 없는 종목은 허용하지 않는다.
- 매수금액과 매도금액을 모두 합한 실제 체결 금액에 0.001의 수수료가 붙는다. 최초 매수도 포함한다.
- 남은 포지션은 야간과 주말을 넘어 다음 거래일로 이어진다. 마지막 날 강제 청산은 없다.

목표비중은 주문 금액이나 주식 수가 아니다. 서버가 실제 기존 수량과 공식 체결 가격에서 매수·매도를 정한다. 키트에는 실제 체결 엔진이 없으므로 수수료 차감 후 목표비중을 수량으로 환산하는 세부 방식은 starter kit만으로 완전히 재현할 수 없다. 실제 체결 회신과 ledger로 검산해야 한다. [거래 규칙](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/rules.md)

## 매일 제출과 체결 일정

10월 검증·공식 기간의 ET는 EDT이며 한국이 13시간 빠르다. 아래 날짜 D는 미국 거래일이다.

| 라운드 | 제출 창 열림 ET | 마감 ET 미만 | 체결 ET | 한국 마감 미만 | 한국 체결 |
| --- | --- | --- | --- | --- | --- |
| R1 | 직전 거래일 마지막 활성 체결 후 10분, 보통 15:40 | 09:10 | 09:30 | D 22:10 | D 22:30 |
| R2 | 09:40 | 10:25 | 10:30 | D 23:25 | D 23:30 |
| R3 | 10:40 | 11:25 | 11:30 | D+1 00:25 | D+1 00:30 |
| R4 | 11:40 | 12:25 | 12:30 | D+1 01:25 | D+1 01:30 |
| R5 | 12:40 | 13:25 | 13:30 | D+1 02:25 | D+1 02:30 |
| R6 | 13:40 | 14:25 | 14:30 | D+1 03:25 | D+1 03:30 |
| R7 | 14:40 | 15:25 | 15:30 | D+1 04:25 | D+1 04:30 |
| 종가 평가 | 해당 없음 | 해당 없음 | 16:00 | 해당 없음 | D+1 05:00 |

제출 창은 시작을 포함하고 마감을 제외한다. 예를 들어 R1은 09:10:00 ET에 도착하면 늦다. 파일 생성 시각이나 worker 처리 완료 시각이 아니라 플랫폼 업로드 시각이 기준이다. 마감부터 다음 제출 창이 열릴 때까지는 제출 공백이다. [창 정의](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/automatic_submission.md)

현재 첫 검증 라운드는 `validation-2026-10-08-r1`이다. 한국시간 10월 8일 04:40에 창이 열렸고 22:10 전에 도착해야 하며 22:30에 체결된다. 첫 공식 R1은 10월 12일 미국장이고 창은 직전 거래일인 10월 9일 15:40 ET, 한국시간 10월 10일 04:40부터 열린다. 주말을 가로지르는 창이다. [공개 live schedule](https://hackathon2.deepintomlf.ai/extensions/icaif2026/99/backend/api/v1/schedule)

공식 체결 가격은 예정 시각에 시작하는 **1분봉 시가**이다. 개발 데이터가 시간봉이라는 사실과 구분해야 한다. 모든 팀에 동일한 가격이 적용된다. 16:00에는 종가 평가만 하고 추가 주문은 없다. 조기 폐장 시 해당 시각 또는 이후 체결 라운드는 취소되고, 마지막 활성 포트폴리오를 조정된 종가에 평가한다. 실제 제출 전 live schedule을 다시 확인한다. [공식 거래 절차](https://hackathon2.deepintomlf.ai/competitions/99/)

## 제출 한 번의 의미와 HOLD

각 라운드 안의 첫 번째 팀에 귀속 가능한 제출이 슬롯을 차지한다. 첫 제출이 무효여도 그 라운드를 다른 파일로 고칠 수 없다. 중복 파일은 기존 결정을 교체하지 않는다. 창 밖의 명시적인 NOT_ELIGIBLE 제출은 유효한 창의 슬롯을 소모하지 않는 것으로 문서와 클라이언트가 구분한다. [선택과 복구 규칙](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/guide.md)

| 행동 | 결과 |
| --- | --- |
| 유효한 비중 제출 | 기존 계좌에서 목표비중으로 재균형 |
| 30종목 전부 0 제출 | 기존 주식을 팔아 현금으로 전환하고 실제 매도 비용 발생 |
| 미제출 또는 선택된 제출이 무효·지연 | 기존 주식 수량 유지, 그 라운드 거래비용 0 |
| 직전 목표비중을 다시 제출 | 가격 변동으로 현재 비중이 달라졌다면 추가 거래 가능 |
| 중복 제출 | 첫 선택을 교체하지 못함 |

HOLD는 서버의 제출 type이 아니다. 제출 가능한 JSON에 HOLD 필드는 없고, 진짜 수량 유지를 구현할 때는 거래하지 않는 동작으로 처리한다. 미거래여도 보유 자산의 시장 수익률은 계속 평가되고 라운드는 K에 포함된다. 취소된 라운드만 평가 횟수에서 제외한다.

## 평가 지표와 순위

B_k를 k번째 체결 직전 NAV, E_k를 해당 기간 종료 NAV로 두면, 각 수익률은 r_k = E_k / B_k - 1이다. E_k는 다음 체결 직전이며 다음 거래의 수수료는 포함하지 않는다. 현재 라운드의 비용은 포함한다. 연속 경계는 E_k = B_(k+1)이다.

R1부터 R6까지는 다음 시간별 체결 전까지, R7은 다음 미국 거래일 09:30 체결 전까지이다. R7에는 야간·주말이 포함된다. 마지막 날 마지막 기간만 공식 종가에서 끝난다. 일일 16:00 NAV를 새 수익률로 추가하면 Sharpe 계산이 달라진다. [평가 정의](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/evaluation.md)

| 지표 | 계산 | 유리한 방향 |
| --- | --- | --- |
| 누적수익률 | 최종 E_K / 초기 1,000,000 - 1 | 큼 |
| Sharpe | 42 × 기간수익률 평균 / 표본표준편차 | 큼 |
| MDD | 초기 NAV·각 기간 끝·일일 종가를 시간순으로 모아 고점 대비 최대 하락률 | 작음 |
| Turnover | 각 라운드의 매수+매도 금액 / 체결 전 NAV를 K개 전체에 평균 | 작음 |

Sharpe의 표준편차 분모는 K-1이며 무위험 수익률은 0이다. 변동성이 0이거나 완료 기간이 1개면 Sharpe는 0이다. 취소로 K가 줄어도 연율화 계수 42는 유지한다. 완료 기간이 0개면 지표를 만들지 않는다.

MDD는 일별 종가만으로 계산하지 않는다. 기간 종료점도 포함하며 동일 시각의 마지막 종가는 한 번만 포함한다. 다음 거래 직후 수수료 차감 NAV를 별도 경계로 추가하지 않는다. Turnover는 반을 곱하는 정의가 아니며 연율화하지도 않는다. 초기 매수와 양방향 거래 금액 모두 포함하고, 미거래 라운드의 금액은 0이다. [실제 계산 코드](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/kit/evaluation.py)

네 지표를 각각 정렬해서 순위를 만든 다음 네 순위의 산술평균을 Overall Rank Score로 사용한다. 지표 값이 같으면 차지하는 등수의 평균순위이다. Overall이 같으면 누적수익률, Sharpe, 낮은 MDD, 낮은 turnover 순으로 동점을 해소한다. 네 값도 같으면 1, 1, 3처럼 공동 등수를 부여한다. 팀 ID는 표시 순서용이다. [순위 규칙](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/evaluation.md)

예를 들어 A의 지표별 순위가 1·1·10·10이면 평균 5.5이고, B가 4·4·2·2이면 평균 3이다. B가 더 높은 최종 순위를 얻는다. 지표 절대값을 합산하는 대회가 아니다.

Validation 지표는 완료된 기간만 포함한 잠정치이다. 최신 계좌 평가 시각과 완료 기간의 as_of는 다를 수 있다. Official private metrics는 공개 전 서버 정책으로 제한되며, 최종 순위는 Final 자격과 주최 측 검토까지 끝나야 확정된다. 다만 본인 계좌와 ledger가 제공되면 별도의 수익률 검산은 가능하다.

## 데이터와 LLM 허용 범위

개발용 데이터는 2021년 1월 1일부터 2026년 1월 1일까지 30종목의 시간봉 OHLCV이다. 노션 Files 이미지에는 starter kit와 hourly_data_2021_2026 다운로드 항목이 있다. 현 버전 starter kit 자체의 가격 예제는 합성 데이터이며 실제 개발용 데이터와 다르다. 실시간 수집기도 포함되어 있지 않다. [키트 개요](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/README.md), [공식 과거 데이터](https://hackathon2.deepintomlf.ai/datasets/1833/)

외부 시장·기업·뉴스 정보는 무료로 공개 접근 가능해야 하고 해당 결정 마감 이전 또는 그 시점에 이용 가능했던 정보여야 한다. 비공개·유료·독점·일반에 공개되지 않은 피드는 금지한다. Yahoo Finance와 SEC EDGAR는 예시이며 허용 목록 전체가 아니다. 사용한 출처·접근 방법·약관을 최종 자료에 공개한다.

| LLM 유형 | 규칙에 명시된 모델 |
| --- | --- |
| 가중치 공개 | Llama 4, Qwen3, DeepSeek-V3, DeepSeek-R1, Gemma 3, Mistral Large |
| 호스팅 API | GPT-5, GPT-5-mini, Claude Opus 5, Sonnet 5, Haiku 4.5, Gemini 2.5 Pro, Flash, Grok 4 |

이는 대회의 명시 목록이다. 같은 제공업체의 다른 모델을 자동으로 허용된 것으로 해석하지 않는다. LLM을 실제로 사용하면 이름·버전·제공업체·프롬프트·추론 설정·API 설정을 공개한다. API 크레딧은 제한적으로 지원될 수 있으나 보장되지 않으며 키트의 신청 URL·기간은 null이다. 제공업체 이용약관과 대회 자료 전송 조건도 따른다. [LLM과 외부 데이터 정책](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/llm_and_external_data.md)

예제는 봉의 시장 시각과 available_at을 함께 검사한다. 완결 봉의 close라면 시장 시각도 봉 종료 시각이어야 한다. 과거 수정 데이터를 나중에 받았다는 기록만으로 그 값이 과거 결정 때도 공개됐음을 입증할 수는 없다. [예제 데이터 처리](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/agents/rule_based_agent.py)

## 세 가지 JSON과 자동 제출

| 파일명 | submission_type | 정확한 최상위 필드 |
| --- | --- | --- |
| register.json | register | submission_type, team_name, team_members, contact_email |
| decision.json | decision | submission_type, team_id, team_token, phase, round_id, weights |
| final_submission.json | final_submission | submission_type, team_id, team_token, team_members, materials_url, materials |

한 번에 정확한 이름의 원본 UTF-8 JSON 한 파일만 제출한다. ZIP이나 프로젝트 폴더를 Codabench 결정 파일로 올리지 않는다. 멤버는 name·email·institution 세 필드를 가진다. 알 수 없는 최상위 필드는 금지한다. 로컬 파일 제한은 120,000바이트이며 문서상 서버 envelope는 128 KiB이다. JSON Schema만으로 비중 합과 최신 창·인증·슬롯 점유를 모두 확인할 수 없으므로 실제 검증기와 서버 상태를 함께 사용한다. [계약 검증 코드](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/kit/contracts.py)

Production profile은 Competition 99의 native Phase 120을 등록·검증·공식·Final에 공통 사용한다. 논리 phase와 filename으로 단계를 구분한다. guide의 별도 Phase 설명을 근거로 다른 native ID를 추정하면 안 된다. [Production profile](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/profiles/profile99-production.json)

CODABENCH_TOKEN은 플랫폼 업로드·receipt 조회용 개인 토큰, TEAM_TOKEN은 팀용 토큰이다. 둘은 서로 대체하지 않는다. 통합 gateway의 private GET은 플랫폼 인증과 팀 토큰 헤더를 함께 사용하고 별도 backend에서는 팀 Bearer 토큰을 사용한다. 등록의 첫 회신은 팀 토큰을 한 번 제공하므로 클라이언트가 먼저 private credentials에 저장한 후 화면에는 가린다.

원본 파일 SHA256·계정·profile·제출 ID를 checkpoint에 저장한다. 재시작은 같은 checkpoint와 원본 파일로 한다. GET과 같은 저장 객체에 같은 바이트를 보내는 PUT은 제한적으로 재시도하지만 dataset/submission 생성 POST는 자동 재시도하지 않는다. 응답이 끊기면 기존 제출 목록과 소유자·phase·파일명·해시로 기존 ID를 찾는다. 모호할 때 checkpoint를 삭제하고 다시 올리는 것은 복구 방식이 아니다. [클라이언트 구현](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/kit/original_client.py)

schedule·portfolio·ledger·decisions·round·metrics·fetch는 읽기 작업이다. 등록·decision·Final·watch는 업로드를 만들 수 있다. prepare_submission은 자격 정보를 넣어 파일을 준비할 뿐, 모델이나 전략을 실행하지 않는다. evaluate는 저장된 NAV 궤적의 지표를 재계산할 뿐 체결 엔진·백테스터·공식 순위 계산기가 아니다.

watch는 열린 창을 발견하면 즉시 전략을 호출하고 30비중을 제출한다. 기본 지속 시간은 1시간이다. R1 창은 전날 장 마감 전부터 열리므로, 일봉 완결 자료를 쓰는 전략은 창이 열렸다는 이유만으로 즉시 실행해서는 안 된다. 데이터 준비 시각과 제출 시각을 자체 운영 로직에서 정해야 한다. 또한 기본 watch에 HOLD 또는 SKIP 반환 계약은 없다. None을 반환하면 정상적인 미제출 처리가 되지 않으며, 전략 예외는 해당 watch를 종료한다. R1만 거래하고 R2–R7에 수량을 유지하려면 이 동작에 맞는 자체 스케줄러 또는 명시적인 건너뛰기 처리가 필요하다. [watch 코드](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/kit/original_client.py)

## Final과 재현성

공유 폴더에는 시연 영상, 전략·전처리·결정 생성 소스, 모델 파일, 환경 및 의존성, 실행 안내, 필요한 추가 데이터와 자원이 있어야 한다. 재현 코드의 seed와 버전, 실제 LLM 사용, 출처와 라이선스, API 실패 동작과 비결정성도 설명한다. 공유 폴더에는 source.zip이 있을 수 있지만 Codabench에는 final_submission.json 한 파일을 올리는 구조이다. [재현 패키지 안내](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/examples/final/README.md), [공개 항목](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/examples/final/disclosures.md)

materials_url은 추가 비밀번호나 접근 요청 없이 주최 측이 읽을 수 있는 HTTPS 주소여야 한다. materials의 파일 목록은 실제 공유 파일 전체와 일치해야 한다. 검토 완료까지 유지하고 마감 뒤에는 주최 측 요청 없이 수정하지 않는다.

Final도 **창 안의 첫 귀속 가능한 시도 한 번**만 가능하며 무효여도 슬롯을 소모한다. PENDING_SELECTION은 전체 업로드 목록을 정리하는 단계, PENDING_REVIEW는 선택된 유효 자료를 검토하는 단계이다. frozen receipt의 PUBLISHED_READY만으로 공개 순위를 확정하지 않는다. 주최 측 검토·순위 동결·원래 제출 ID의 재채점·검산·backend 공개·플랫폼 reveal 절차가 이어진다. [Final 처리](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/ad237b074d31dca39c5c975b3e5cb61cf85a8feb/starter-kit/docs/automatic_submission.md)

## 문서와 코드 차이

| 발견한 차이 | 구현에서 따를 기준 |
| --- | --- |
| 공식 Terms는 팀 최대 5명, schemas와 contracts는 최대 50명 | 5명이 참가 규칙이다. 로컬 검증 통과를 자격 승인으로 보지 않는다. |
| 이전 guide는 표준 라이브러리만 쓰며 Python 3.11+, 최신 README는 Python 3.10+ | 자동 제출은 httpx==0.28.1에 의존한다. 환경 재현은 실제 사용 버전을 고정한다. |
| 이전 guide는 논리 단계를 별도 Phase처럼 표현 | production profile의 native Phase 120을 따른다. |
| 원래 competition.json의 services.api_base_url은 null | 자동 transport는 production profile의 실제 gateway 주소를 사용한다. |
| rule_based_agent 설명은 output/을 gitignore한다고 표현 | 현재 .gitignore에는 output/ 항목이 없다. 생성한 비공개 파일이 자동으로 제외된다고 가정하지 않는다. |
| rules는 비중 합 1 이하, contracts는 1+1e-10까지 허용 | 생성 목표는 1 이하로 유지한다. 허용 오차를 추가 투자 한도로 쓰지 않는다. |

로컬 검증기에 실제로 가상 6명 명단을 넣어 통과하는 것을 확인했다. 이는 규칙 위반을 허용한다는 의미가 아니라 로컬 검증 범위의 차이이다. 자동 watch의 HOLD·실행 시각 문제와 함께, 구현 시 자체 점검이 필요한 부분이다.

## 현재 LW_RISK25 후보를 해석하는 기준

[2026.10.07 구현 기록](https://app.notion.com/p/2026-10-07-3f373946edee80cb98bfd65e8697978e)에 따르면 현재 후보는 seed 20261005의 보존된 Diffolio 평균 예측, 직전 63일 개장간 수익률의 Ledoit–Wolf 공분산, 75만 달러 고정 현금 예비금, 비용 후 로그 성장률 배분, 25% 부분 반영과 분산 제한으로 구성된다. 신경망 입력은 63일 asset 11특성과 market 8특성이며, 출력은 다음 개장부터 다음 거래일 개장까지의 100×30 수익률 시나리오이다.

R1에서만 거래를 판단하고 R2–R7은 수량 유지한다. 문서상 미제출의 보유 동작을 이용할 수 있으며, 105라운드 모두 거래해야 한다는 최소 매매 횟수 규칙은 확인한 자료에 없다. 이 경우에도 평가 수익률은 105기간으로 나눠야 한다. 일봉으로 만든 일일 수익률 Sharpe를 공식 Sharpe 대신 사용하면 안 된다.

Gemini 2.5 Flash는 허용 목록에 포함되지만 실제 제공업체와 모델 버전은 공개해야 한다. 현재 LLM은 익명 숫자 네 개의 위험 코드를 기록하고 비중에는 권한이 없는 보조 점검이다. 따라서 LLM 연결 성공이나 최신 위험 예산 조정으로 신경망 예측력이 개선됐다고 말할 근거는 없다.

내부 10개 비교군·44개 15거래일 구간의 평균순위는 LW_RISK25 4.443, 이전 LW_PAST 4.818, 현금 4.375이다. 평균 구간 수익률은 각각 LW_RISK25 +0.0882%, LW_PAST +0.1761%이다. 이 비교의 개선은 주로 노출·MDD·turnover 감소에 따른 것으로 기록되어 있다. 현금의 네 지표 평균순위가 더 좋으면서 LW_RISK25의 구간별 최종 등수 평균이 더 좋을 수 있다. 서로 다른 집계이므로 혼용하면 안 된다.

평가식에서 다음을 추론할 수 있다.

- 현금 100% 경로는 현금 이자 0 가정에서 수익률·Sharpe·MDD·turnover가 모두 0이다. 위험과 회전율 비교 기준으로 반드시 의미가 있다.
- 참가자 구성이 달라지면 동일한 절대 성과의 Overall Rank Score도 달라진다. 내부 평균순위를 실제 대회 예상 등수로 바꿀 수 없다.
- turnover를 절반으로 줄여도 상대 순서가 그대로면 그 지표 순위 개선은 없다. 연속적인 위험 감소와 불연속적인 순위 개선을 구분해야 한다.
- 이상적인 일정 비율 노출 축소에서 수익률과 변동성이 함께 같은 배율로 줄면 Sharpe는 그대로다. 현재처럼 고정 금액 예비금·거래비용·위험 상태가 있는 정책에는 정확한 불변성을 가정할 수 없다.
- 대회가 15거래일이므로 실제 시장 경로에 따른 변동은 크다. 반복해서 본 기간에서 고른 전략의 미래 우위는 별도 검증이 필요하다.

현재 성과 판단에서 가장 중요한 미해결 항목은 1분봉 공식 체결과 시간봉 연구 대용의 차이, 가격 조정 일관성, 거시·요인 자료의 과거 공개본과 수정 시각, 새 구간에서의 예측 추가 가치, 실제 서버 체결과 계좌 검산이다. 이는 노션에 적힌 상태를 규칙에 연결한 해석이며 현재 후보 소스와 로그를 새로 감사한 결과는 아니다.

## starter kit 전체 파일의 역할

아래 목록은 starter kit 45개 파일 전부이다. 상위 저장소 README.md까지 포함하면 46개이다.

| 경로 | 역할과 확인한 내용 |
| --- | --- |
| README.md | 전체 흐름, 최신 자동 제출, 독립 계좌, 재시작과 Final |
| .env.example | 플랫폼·팀 자격과 profile·전략 파일 환경 변수 |
| .gitignore | .env·.icaif·private 등 제외, output/ 제외 누락 |
| requirements.txt | httpx==0.28.1 |
| competition.json | 정책 날짜, ET 창, Final 경계, service 필드 |
| universe.json | 6그룹 30종목 원본 |
| schedule.json | Validation 14와 Official 105라운드의 모든 창과 체결 시각 |
| register.json | 루트 수동 등록 템플릿 |
| decision.json | 루트 수동 결정 템플릿, 예시 비중이며 전략 출력 아님 |
| final_submission.json | 루트 Final 템플릿 |
| agents/rule_based_agent.py | 완료·가용 시각 검사 후 양의 5구간 모멘텀 상위 최대 5종목 각 20% |
| docs/automatic_submission.md | 자동 제출 계약, 인증, checkpoint, 중단 복구, Python API |
| docs/automatic_submission_zh.md | 같은 흐름의 중국어 안내, 영문 원본과 대조 |
| docs/evaluation.md | 기간 경계, 4지표, 순위와 동점, 잠정 결과 |
| docs/guide.md | 수동 등록·검증·공식·Final, 상태 정의와 원래 도구 |
| docs/llm_and_external_data.md | 허용 모델, 무료 공개 자료, 공개 의무 |
| docs/rule_based_agent.md | 입력 레코드, 시간 처리, 예제 알고리즘과 실행 |
| docs/rules.md | 계좌·비중·비용·창·첫 제출·취소 라운드·단계 경계 |
| examples/automation/file_strategy.py | 현 라운드와 일치하는 본인 비중 파일만 읽는 strategy |
| examples/automation/python_api.py | schedule 조회와 명시적 decision 제출 예시 |
| examples/evaluation.json | 합성 2기간 NAV·거래금액·평가 궤적 |
| examples/evaluation_expected.json | 수익률 -0.01, Sharpe 0, MDD 0.2, turnover 0.4 |
| examples/final/README.md | 재현 패키지와 환경·실행·자원 작성 안내 |
| examples/final/disclosures.md | LLM·출처·소프트웨어·환경·재현 한계 공개 템플릿 |
| examples/final/final_submission.json | Final 원래 구조 예시 |
| examples/official/decision.json | official의 30종목 예제 비중 |
| examples/registration/register.json | 등록 예시 명단 |
| examples/synthetic_prices.json | 실제 시장과 다른 합성 시각·가용 시각·close |
| examples/validation/decision.json | validation의 30종목 예제 비중 |
| kit/__init__.py | 키트 버전 |
| kit/api.py | 원래 participant GET, URL·응답 검사와 일정 호환 확인 |
| kit/config.py | shell 평가 없는 .env 읽기, 종목·설정·일정 로더 |
| kit/contracts.py | JSON·명단·시간·비중·파일명 검사와 Decimal 직렬화 |
| kit/evaluation.py | Decimal 40자리의 완료 기간 지표 재계산 |
| kit/original_client.py | profile, private 저장, 인증, 파일 업로드, receipt, 복구와 watch |
| profiles/README.md | native phase mapping과 gateway 설정 안내 |
| profiles/profile99-production.json | Competition 99·Phase 120 production 주소 |
| schemas/decision.schema.json | 30종목·필드·범위, 합계와 창 검사는 별도 |
| schemas/final_submission.schema.json | HTTPS 자료 링크와 파일 목록, 명단 상한 50 |
| schemas/register.schema.json | 등록 구조, 명단 상한 50 |
| tools/api.py | 원래 읽기 전용 participant CLI |
| tools/auto_submit.py | 자동 등록·결정·Final·watch·복구·조회 CLI |
| tools/evaluate.py | 저장한 평가 궤적 지표 계산 CLI |
| tools/prepare_submission.py | 예제 자격을 실제 값으로 채워 새 파일 생성 |
| tools/validate_submission.py | 로컬 검사 CLI, 서버 인증·접수 승인 아님 |

규칙 기반 예제는 실제 성능 벤치마크를 제공하지 않는다. 부족한 데이터는 0비중으로 처리하므로 기존 보유가 있으면 의도치 않은 현금 전환이 될 수 있다. 전략을 수정할 때 이 기본값을 운영 실패 시 HOLD와 혼동하면 안 된다.

## 확인 결과

합성 예제의 모멘텀 출력은 AAPL·BAC·CAT·CRM·GE 각 0.20으로 문서와 일치했다. 평가 예제는 예상 JSON과 정확히 일치했다. 모든 119개 번들 라운드에 대해 날짜·ID·번호·시간순서·ET 마감·체결·종가·직전 체결 후 10분 창을 검사했고, live schedule의 모든 행과도 일치했다.

이 확인은 starter kit의 문서와 코드 동작에 대한 확인이다. 실제 거래 엔진, 현재 후보의 금융 우위, 팀의 Final 승인이나 대회 순위를 대신하지 않는다.
