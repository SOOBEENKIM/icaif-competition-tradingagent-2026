# Diffolio/STABLE 실제 실패 복구 체크포인트

2026-10-04T22:21:08.015068+00:00 UTC. 전체 연구는 미완료이며 아래 상태는 이 시점의 관찰이다.

Diffolio 두 seed의 개발 fit은 각 100000 update, 6000.192초/6254.520초로 120분 한도 내 완료했다. STABLE seed20261004는 4600 update, 334.762초로 완료했다. 학습·예측 cache는 재실행하지 않았다.

기존 감독8349는 22:10:40UTC S 첫 연간 계좌의 2024-02-05 비중 합계 assertion 실패로 이미 종료된 상태였다. 저장된 예측 재사용으로 SLSQP 해의 합 1.000000000019를 재현했다. 1e-10 입력 허용 오차와 1e-14 최종 합 검사 차이가 원인이다. 허용된 수치 초과분만 최대비중에서 1e-12 단위로 제거했다. 최대 비중 변화 2.000000165480742e-11, 수정 합 0.9999999999989999. 물질적인 위반은 계속 거절하며 모델 출력 clipping·날짜 삭제·손익 튜닝은 없다. 모델/손실/가용시각/자료대체 설정은 변경하지 않았다.

기존 25개 완료 계좌 1092개 타깃에서 이전/신규 제약 함수의 결과가 정확히 일치한다. 원래 identity와 seal은 보존하고 등록된 정확한 25개 봉인 hash에 한해서만 이전 agent 소스 호환을 허용한다. 이전 소스·실패 계좌는 versions/pre_weight_sum_roundoff에 보존하고 파일별 hash를 기록했다. 실패 계좌1회는 환불하지 않고, 실패 경과는 이전 D 완료 계좌부터의 보수적 시간으로 추가 차감했다. 재시도는 신규 계좌 실행으로 계수한다. 이는 모델 과학 variant가 아닌 일반 실행 오류 수정이며 최종 독립 검산·리뷰가 아직 필요하다.

현재 감독 PID14287의 동일 연구가 이어진다. 상태 {"phase": "FIT", "updated_utc": "2026-10-04T22:20:41.558205+00:00", "driver_pid": 14287, "actual": {"fits": 5, "accounts": 37, "origins": 759, "workers": 8, "active_seconds": 46878.996043461346}, "comparison_complete": false, "current_fit": "S_20261005_train2023", "pid": 14324, "elapsed_seconds": 3.604099038057029e-05, "latest_log": null}

실제 원장 {"fits": 6, "accounts": 37, "origins": 759, "workers": 8, "active_seconds": 46888.74059237833, "current_conservative_active_seconds": 46914.18670937834}. 최종 refit4개·2025 계좌/추론·검산·최종 worker2개 예약 유지. 전체 완료/실시간 운영 준비를 주장하지 않는다.

Diffolio seed20261005 2024 연간 CR−1.301178%, Sharpe0.027074, MDD17.506248%, 회전율0.029936, 수수료51325.13. 첫 seed CR7.493512%와 함께 모두 fallback 포함 정책 계좌 결과이며 정상 생성 예측만의 성과가 아니다. 두번째 seed HOLD38일과 첫 seed 물리하한 위반97일은 서로 다른 seed 결과다. 원시 bar 의미·가격 조정/배당 정책·개정 거시자료의 실제 PIT는 계속 미확인이다.

재현/근거: rounding_recovery.py, verification/S_weight_roundoff_recovery.json, verification/agent_roundoff_cache_compatibility.json, verification/roundoff_recovery_checkpoint_20261004T2220.json, study_failures.json. 재현 코드는 이미 적용된 복구를 보호하기 위해 중복 실행을 거절한다. 예측 단위/noise schedule/DDIM 계산은 기존 diagnose_support.py 및 D_invalid_support_source_diagnosis.json에 있고 새 모델 보정을 정당화하는 확정 오류는 확인되지 않았다.
