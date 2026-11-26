# Diffolio/STABLE 두 seed 개발 비교 및 동결 체크포인트

2026-10-04T22:56:47.889631+00:00 UTC. 두 모델의 두 seed 개발 학습·2024 평가·등록된 원인 분리 대조를 완료했다. 전체 연구와 최종2025 검산·리뷰는 아직 미완료다. 현재 상태 {"phase": "ACCOUNT", "updated_utc": "2026-10-04T22:56:40.867206+00:00", "driver_pid": 14287, "actual": {"fits": 6, "accounts": 70, "origins": 1267, "workers": 8, "active_seconds": 51015.23575879446}, "comparison_complete": false, "current_account": "B2_2025_annual"}.

| 모델/seed |2024 CR|Sharpe|MDD|round 평균 turnover|fee|HOLD|
|---|---:|---:|---:|---:|---:|---:|
|D/20261004|7.493512%|0.473068|14.025696%|0.034876|62991.53|97|
|D/20261005|-1.301178%|0.027074|17.506248%|0.029936|51325.13|38|
|S/20261004|-5.797177%|-0.352188|14.708593%|0.170301|297355.78|0|
|S/20261005|-9.351262%|-0.598105|12.638327%|0.168854|285577.91|0|

Diffolio 두번째 seed는252origins 중38일, 756000sample elements 중48개(0.006349%)가 simple return≤−1이다. 첫 seed는97일/229개(0.030291%). 모든 저장 sample은 보존했고 전체forecast를 거절해 실제 shares HOLD했다. 두 수익률은 fallback 포함 정책 성과이고 정상예측만의 수익이 아니다. HOLD일 평균 실제 현금비중은 seed1 0.1026%, seed2 0.5222%로 대부분 기존 주식을 유지했다. 정상 단위/scaler/inverse/표준DDIM oracle은 통과했으며 ε오차의terminalalpha증폭은 가능한 메커니즘일 뿐 확정 원인이 아니다.

선택한 진단 가설은 STABLE의 일별 BL 목표 교체에 따른 비용 영향을 저장된 동일 target path cost0 및 target노출 대응EW로 분리하는 것이다. 추가 정책을 탐색하지 않았다.

|STABLE seed|native CR|cost0 CR|cost0−native CR|matched EW CR|native fee|
|---|---:|---:|---:|---:|---:|
|20261004|-5.797177%|27.041249%|32.838426%|22.963233%|297355.78|
|20261005|-9.351262%|21.937849%|31.289111%|22.963233%|285577.91|

비용을 끈 native 경로는 +27.04%/+21.94%로, 비용 포함 −5.80%/−9.35%와 차이가 크다. 두 seed의 종목 선택 우위가 일관되게 입증된 것은 아니다. 노출 대응EW는 약+22.96%/fee4285.94다. 공통 first-step GOP의 fee는353440.29/321432.56으로 native보다 높았다. 따라서 비용항을 넣은 GOP가 자동으로 회전을 줄였다고 해석하지 않는다. 이 대조는 native20일 view와 달리 첫 단계·다른 배분기를 함께 쓰므로 단일 원인의 인과효과는 아니다. 공급된 frozen target path는 동일하고, 반복 12자리 floor 후 수치 차이는 development_core_cost_review_2024.json에 공개했다.

STABLE 실제 fitted checkpoint 두 개에서 Conv1D U-Net20→10→20, shared/full 동일 network 두 평가, gate[0,2], MLG식 및 gate0=macro/gate1=full 경계를 확인했으며 최대 오차0(허용1e-5)이다. 실제gate범위 seed1[0.98471,1.04827], seed2[1.01042,1.07715]다. 이는 원문의 exact author 층수나 성능을 재현했다는 뜻이 아니다. 채널32/64·padding·gate sigmoid·linear noise schedule은 등록된 구현 선택이다. Kalman은 source 검수한 재귀 filter(Q1e-5/R.01/P0.1), 이전 완료일의 β를 사용한다. 전처리 전체를 다시 생성해 독립 PIT인증한 것은 아니다. 시장/달러/금 ETF proxy, VIX, 45일 지연 월간Goyal termspread 대체와 revised-vintage 불확실성을 유지한다. 종목별 조건부 product noise는 learned crossasset residual correlation을 보장하지 않는다. MSE mean/벡터L2 sum 상대 스케일의 원문 미상도 확인된 오류로 단정하지 않았다.

추가 과학 변경을 선택하지 않았다. D 한 가지 가용시각 변형은 최초 금융평가 전 이미 사용했고 단위/역변환/schedule 확정 버그를 찾지 못했다. S의 수익 저조만으로 비용계수·거래빈도·guidance·L2를 탐색하지 않는다. 일반 실행 오류인 SLSQP 합계1.9e-11 수정만 적용했고 25개 기존완료계좌의1092타깃은 이전/신규 제약 함수 결과가 정확히 같다. 실패계좌·소스·과금은 보존했다.

고정50/50 앙상블은 수익성gate 없이 usable-valid target을 만들 수 있는 adapter 기능으로 실행했다. D원sample의 물리유효성 PASS와 구분한다. 한쪽target=None이면 E전체를 수량HOLD하고 날짜를 삭제하지 않는다. 동결 UTC 2026-10-04T22:53:36.065043+00:00, 모든 등록 source/hash일치를 확인했다. 2025는 이전 연구에 노출된 기간으로 unseen holdout이 아니며 결과 보고 튜닝하지 않는다.

시간 snapshot: wall 27053.333059초 + 명시stage 23753.095002794442초 = 보수상한 50806.428061794446초. wall안의stage를 의도적으로 중복 차감하며 idle/연결 간격도 포함하므로 실측GPU시간이 아니다. S실패계좌의 원장시작→실패 timestamp창은 8.669523초지만 복구시 이전D계좌완료→실패의775.000261초를 추가 차감해766.330738초 과대계수를 유지했다. 환불0. 예약은 미사용 미래 용량이며 실사용 횟수/시간으로 더하지 않았다. 현재 원장실사용 {"fits": 6, "accounts": 71, "origins": 1267, "workers": 8, "active_seconds": 51193.63889671143}. 최종fit4와worker2 예약을 보호하고 전체36h 상한을 넘지 않는다.

근거/재현: analysis_results.py의 development_review/time_accounting(현재 driver가 실행한 결과), verification/development_core_cost_review_2024.json, verification/time_accounting.json, model_validity_2024.json, support_fallback_by_date_2024.csv, freeze_manifest.json. 모델/계좌/예측을 다시 실행하지 말고 저장 JSON/CSV를 먼저 재사용한다. 원시bar시각·가격조정/배당·실제available_at는 아직 미확인이고 실시간운영준비를 주장하지 않는다.
