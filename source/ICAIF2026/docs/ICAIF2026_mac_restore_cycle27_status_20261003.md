# Mac 실행 연결 복구·사이클27 상태와 차단 보고

## 판정

2026-10-03 UTC 현재 `/Users/soobeenkim/Projects/ICAIF2026`에 실제 접근하여 Python과 기존 봉인 검증을 실행했다. 사이클27은 이미 완료되어 중복 실행하지 않았다. 이번 새 학습·계좌·모델 추론·거래 LLM 호출은 모두 0회다. V4 상태를 변경하지 않았다. V5 지시문과 bundle은 계획으로 읽었으나 **자동 승인 검토가 실행을 차단했으므로 실행 승인·독립 리뷰 완료·성과 검증으로 표시하지 않는다.**

## 실제 완료된 사이클27

원본: `experiments/continuous_research_v3_20261003/cycles/27_pooled_session_calibration/`.

| 항목 | 실제 / 등록 한도 |
|---|---:|
| 계좌 전체(후보4·smoke1·retry0) | 5 / 6 |
| 보정 fit | 1 / 2 |
| 모델 예측 원점 호출 | 62 / 63 |
| 보정 probability pass | 2 / 2 |
| 모델 load | 2 / 3 |
| 전체 실행 단위 | 73 / 77 |

2022·2023 out-of-time 확률과 실제 수익으로 shared isotonic map을 보정하고 기존 동결 classifier를 적용한 `M6D_pooled2022_2023_calibrated`였다. 고정 2024 Jan/Apr/Jul/Oct 개발 창의 60결정이 모두 COST_GATE_HOLD였다. 평균 수익률·Sharpe·MDD·turnover 모두 0, 양수 수익 창 0개로 초기 채택 gate 실패다. 같은 비교의 incumbent 대비 평균 수익률 차이 −0.259187%p. 새로운 holdout 검증은 하지 않았다. 원래 출력 표시명 오류는 `selection_normalized.json`과 보존된 correction으로 교정되어 있으며 실제 checkpoint와 60예측 해시가 일치한다는 기존 감사 결과를 사용했다. 이번에 새로 60예측을 재생성한 것은 아니다.

현재 V4 canonical 상태는 cycle76 후 `PAUSED_AFTER_BOUNDED_FOLLOWUP_REVIEW`, 승격0개, 전체 성과 목표 미달이다. 누적156계좌/34fit/3748forecast-origin와 별도246Chronos calibration endpoint는 **과거 누적값**이며 V5 신규 예산이나 이번 실행 횟수가 아니다.

## 실행 환경·보존·재현

실행기는 프로젝트 `.venv-model-comparison/bin/python`, Python3.11.17이다. 실제 CLI는 `/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex`이며 `--version`에서 0.159.0-alpha.12.1을 확인했다. shell PATH에는 codex가 없었지만 기존 앱 binary를 찾았다. CLI version 확인은 worker 실행을 의미하지 않는다.

`resume.py --verify`가 등록 소스47개와 계좌 봉인152개를 읽기 전용으로 검증했다. 추가로 원본 Parquet, V4 상태, 사이클27 등록/완료/검증/선택/checkpoint, V5 지시문/bundle 총9파일의 실행 전후 SHA256을 비교해 무변경을 확인했다. 원본 데이터 SHA256은 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`로 기존 manifest와 일치했다. 이9파일 검사는 전체 프로젝트 전후 스냅샷을 대신하지 않는다.

재현 코드 `scripts/verify_mac_restore_20261003.py`, 결과 `reports/mac_restore_audit_20261003/verification.json`. 이 코드는 원본을 읽고 새 지정 출력 디렉터리에 JSON만 쓰며 기존 출력이 있으면 거부한다.

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python \
  scripts/verify_mac_restore_20261003.py --output reports/mac_restore_reproduction_new
```

이번 추가 파일은 위 코드, 위 verification.json, 이 보고서 총3개다. 기존 모델·데이터·kit·환경·state·보고서를 수정하지 않았다. 원본 notebook의 재실행과 데이터263001행/30종목/가격·결측 검증은 기존 `docs/ICAIF2026_readiness_final_recheck_20261003.md`와 `reports/readiness_delegation_recheck_20261003/`의 실제 완료 자료를 재사용했다. 이번에 notebook/학습을 다시 실행했다고 주장하지 않는다.

## 읽은 V5 계획의 범위와 한도 — 실행 승인을 대신하지 않음

계획 원문 SHA256 `dd73c83b038791f588fc9f75fe37bc69610795e5bbb3a08cf185715a10c57880`, 초기 bundle SHA256 `74815117d550c8eb579e92842729b609992ef56d9e1f6afa3571f41ac32c7dd4`.

계획의 단계는 (1) 계약·방법론/격리 adapter·agent 제안/각 독립리뷰, (2) 네 family의 설치·3cutoff preflight와2023H2 전체 R1 진단, (3) 통과한 모델만2024 전체예측/고정 네15일창 성과, (4) 통과한 후보만 정책 비교·최대2가족 ensemble·적격 LLM 또는shadow, (5) 동결 확인/14round 재생·restart·clock·schema·계좌/운영 준비다. 최종 실제 등록·제출·이메일·유료API/GPU·개인정보/토큰 송신은 제외한다.

하나의 V5 비교 계획에 초기 family별 설정 하나: Chronos2-small 동일cutoff30종목 cross_learning True vs False, Moirai2small zero-shot, TimesFM3 license 불명확 시2.5 대체, Diffolio-inspired price-only30차원 공동 수익 DDPM이다. TimesFM license와 Diffolio 정확 수식/구현은 실행 전 공식 근거 및 리뷰가 필요하다. 후보 존재나 논문 설명을 실측 성과로 표시하지 않는다.

계획 전체 상한은 **새 계좌128·fit4(보정 포함)·fresh forecast-origin2400·거래LLM80·science12시간**, 종료시각2026-10-07 KST18:00(UTC09:00). 사이클당 계좌36·fit2·신규settings4·science180분·fit60분. smoke/mock/reference/retry는 해당 총량에 포함, 과거 정확한 캐시 재사용은 새 실행0이다. family초기설정1·근거수정최대1, 같은 결함2회면 family/목적 전환. 실행 전 정확한 driver/hash/분할/예산/기준의 독립 리뷰와 사전등록을 요구한다. 제안된 portfolio gate는 동일노출 대조 대비 평균 비용후 초과수익>0·네창 중3개 이상 개선·평균Sharpe 비악화·worstMDD 악화≤0.25%p이며 결과 후 완화하지 않는다. 예산/날짜 도달·누수·원장/데이터 불일치·확인 실패에서 중단/봉인한다. 이 한도를 자동 복제하거나 현재 V4 누적에 합쳐 해석하지 않는다.

원문은 초기 bundle 최대2worker/24GiB, 전체 heavy compute1slot을 요구한다. bundle의 실제6task는 method_mapper, contract_audit, 두 격리 model proposal 및 각각 별도 reviewer이며 의존 순서를 지킨다. 과학 실행은 금지된 설계 bundle이다. 신규 V5 실행 디렉터리/과학 ledger/실제 worker 결과는 아직 생성하지 않았다.

LLM 계획은 research Codex와 분리한 GPT5mini 위험모드 JSON·고정 exposure cap1/.5/.25·수치 fallback이며 예측 종목 비중을 직접 생성하거나 위험을 증액하지 않는다. 지원 크레딧/명시된 무료한도 확인 없이는 실제 호출하지 않으며 최대80회·30초·retry0·무료지출0원이다. 계획에 이름이 있어도 지원 allocation·provider/API·효과 검증이 끝난 것이 아니다.

데이터 계약은 완료·이용가능140시간봉/30종목/계좌 및 cutoff hash, supervised2021~2022Sep train/2022Q4 inner-validation/2023H1 calibration/2023H2 diagnostic과 label availability 경계 purge다. 2024/2025는 이미 본 구간이므로 blind라고 하지 않는다. bar ET-start+60분 및 hourly open 체결은 개발 가정이며 provider available_at·timezone·가격 조정·사전학습 중복은 미확인이다. price median 비율을 기대수익으로, marginal quantile 비율을 return quantile로 단정하지 않는다.

## 공식 근거와 미확인

이번 추가 출처 범위는 사용자 요청의 규정 대조에 필요한 공식 GitHub kit 문서2개뿐이다. 일반 브라우저를 실행하지 않고 **web 도구**로 읽었다. 공식 [LLM/외부 데이터 정책](https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/llm_and_external_data.md)은 LLM 선택사항, GPT5/GPT5mini 등을 허용하며 model/version/provider/prompt/settings 공개와 공급자·데이터 이용조건 준수를 요구한다. 지원 크레딧은 제한적이고 보장되지 않는다. 외부 데이터는 무료 공개이며 당시deadline 이전 이용가능해야 한다. 실제 무료 크레딧/외부 송신 권한은 미확인이다.

공식 [거래 규칙](https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/rules.md)은 30숫자비중·종목cap0.30·합≤1·0.1%매수+매도비용·수량 overnight유지·earliest invalid도회차소진을 명시한다. R1 deadline09:10ET/실행09:30ET, validation Oct8–9/official Oct12–30이다. kit는 합성가격만 제공하며 실시간 input은 참가자가 확보해야 한다. 역사 Parquet bar 정의/가격조정/availability나 실제2026 feed/auth/submit 준비 완료를 증명하지 않는다.

## 실제 차단·최소 필요한 결정

동일 Ruflo bundle 실행 요청은 프로세스 생성 전에 자동 승인 검토에서2회 거부되었다. 최초 사유는 사용자의 초기 단일 로컬 작업·추가 병렬 금지와 max_workers2가 충돌한다는 것이다. 이후 V5 원문112줄 및 복원된 승인 근거를 제시했으나 검토기는 그 승인을 신뢰된 직접 사용자 지시로 인정하지 않고 agent context/프로젝트 파일로 판단했다. 우회하거나 직렬 worker로 바꿔 실행하지 않았다. 연결 실패나 Codex binary 부재가 원인이 아니다.

**최소 조치:** 현재 대화에서 사용자가 V5 지시문과 bundle 적용, 초기 최대2 Ruflo/Codex worker 및 그 V5 전체 예산 내 후속 실행이 초기 병렬금지·LLM 제외를 해당 범위에서 변경한다고 직접 확인해야 한다. 이는 추가 모델/유료 서비스/실제제출 승인을 요구하는 것이 아니라 자동 승인 검토가 거절한 정확한 권한 충돌을 해소하기 위한 결정이다. 그 전에는 새 V5 worker·과학실험을 시작하지 않는다. 승인된 사이클27은 이미 완료되어 이 차단의 영향을 받지 않는다.
