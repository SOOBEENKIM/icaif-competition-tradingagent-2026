# Diffolio/STABLE 중단 복구 검증

확인 UTC 2026-10-04T18:23:11.433690+00:00. 현재 계약 SHA fc8834007012a0a48e629d4f801a17ea4f1eec7e5275a74f1ab255e3cbc92489와 원문 일치.

중단 PID7685의 종료 원인은 미확인이다. stdout/stderr0bytes, 종료 기록과 checkpoint 없음. 감독 PID7673은 회계 시각 코드 수정 연결을 위해 의도적으로 종료한 세션 exit143이 확인됐다. 학습 중단의 원인은 이 사실로 확정하지 않았다. 두 번째 시도 step30101/100000, 마지막 로그1485.43초는 FAILED_unsealed_D_20261004_train2023_attempt2에 보존했다. 시작부터 첫 PID부재 확인까지1915.20초를 보수적으로 fit_time에 추가 차감했다. 학습 호출3번째는 체크포인트가 없는 동일 설정의 새시도이며 총fit에 포함했다. 기존 첫 unlagged-factor 시도도 그대로 보존한다.

실제 복구 학습 PID8253, 감독 PID8349이며 detached session으로 실행 중이다. 감독은 기존 학습을 채택했고 중복fit은 만들지 않았다. 최신step 7201/100000, noiseMSE 0.107163, totalLoss 0.063055; 아직 금융 성과 결과는 없다. 과학 모델·데이터·config는 중단 당시 hash 그대로다. train.py만5000step마다 원자적 durability checkpoint 쓰기를 추가했다. 검증 checkpoint5000step SHA a32b6bb116bb7e5433c2462e3a8a39aa1692e549de847d0ff2d7a1bedf224ec8; 모든 모델값 유한, optimizer5000step·numpy/CPU/MPS RNG·scaler/config/sourcehash 존재를 CPU 읽기로 확인했고 이검증optimizerupdate0회다.

현재 누계 {"fits": 3, "accounts": 9, "origins": 3, "workers": 8, "active_seconds": 17639.9661968331}. 예약 fit7(최종4포함), 최종계정35, origin1000, 검증7200초, finalworker2 그대로 유지. 예상fitattempt10/12, 계정122/160. 예전사용 원장 환불·리셋없음.

미완료 회계 변경 연결: 일말close를 다음dayopen보다 먼저 carry하도록 수정한 코드는 이미 있었으며 이를 두 결측fixture 및 과거버전계좌 감사에 연결했다. 원 독립worker 검산기는 byte불변이고 신규checker는 root가 시간순서만 고친 별도파일이다. 최종금융review에 해당범위를 명시했다. 현재·보관 봉인계좌9개, 통제fixture3개(과거1+새2) 전부통과, 최대오차2.3283064365386963e-10. 과거대조군3개와 수정대조군3개의4지표·fee·노출은 정확히 같았다. 새대조군3+fixture2는 실제계정시도에 차감했다. 모델학습/추론에 영향없음.

증거: recovery_diagnosis_20261005.json, recovery_supervisor_launch_20261005.json, verification/recovery_checkpoint_integrity.json, verification/recovery_integration_account_audit.json, reviews/temporal_close_carry_amendment.json. 모두 experiments/research_diffolio_stable_v1_20261005 아래. 변경source원본은 versions/pre_durable_fit_checkpoint 및 pre_recovery_integration에 보존. 수정 train.py·study.py·finalize.py·audit_all.py는 compile통과, 회계9계좌 검산통과; 최종 독립 core/financial 리뷰2명은 아직 실행 전이며 이 내구성·시간순서 변경까지 검토한다. 원본data/model/config/과거결과/원 독립검산기 변경없음.

현재 단계는 FIT이며 비교완료아님. study.py는 등록된 두모델두seed2024개발→freeze→최종4fit과2025평가→전체검산→최종2독립review로 이어간다. V5·cycle27·대회등록/제출·이메일·유료서비스·금융LLM 실행없음.
