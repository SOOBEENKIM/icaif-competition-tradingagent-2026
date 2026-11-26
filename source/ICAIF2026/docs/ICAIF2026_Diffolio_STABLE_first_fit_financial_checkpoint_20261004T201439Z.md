# 첫 Diffolio 완성 학습·2024 금융 비교 checkpoint

확인 UTC 2026-10-04T20:14:39.710676+00:00. 연결 알림 후 같은 PID8253이100000step을 완료했다. MPS fit6000.192초(100.003분),120분 상한 통과. parameter410241, 변화L2=14.2925. checkpoint SHA 4b8412841f307d7918e61943ec3b6d1b2e76bd2b9433c1190757cad6a343b2f0, CPU로 모든parameter유한성과 hash·started/currentsource5개 일치를 확인했다. stdout COMPLETE가 있고 PID8253은 종료했다. detached fit를 비부모 감독이 채택했으므로 OS exitcode는 수집되지 않았으며0으로 추정하지 않는다. 연결 단절로 fit중단/재시작된 흔적은 없고 속도영향은 확정할 수 없다.

2024유효252R1의100×30forecast252개를 완성하여 cache봉인/실행identity에 따라 재사용했다. 연간1755round, fee.001; 원본hourlyopen은 연구체결proxy이며bar 의미/조정정책 미확인. 일부2024·2025는 과거연구에서 이미 본 기간이라 blind가 아니다.

| 계좌 | CR% | Sharpe | MDD% | round평균양방향turnover% | fee | 평균주식노출% |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.0000 | 0.000000 | 0.0000 | 0.000000 | 0.00 | 0.0000 |
| B1 | 24.7690 | 1.802619 | 9.5549 | 0.056923 | 999.00 | 100.0000 |
| B2 | 22.9632 | 1.738402 | 9.0811 | 0.223624 | 4285.94 | 100.0000 |
| D_20261004 | 7.4935 | 0.473068 | 14.0257 | 3.487556 | 62991.53 | 99.9205 |

첫D seed의비용후수익·Sharpe는 B1/B2보다 낮고 MDD·회전율·fee는 높다. 전체두seed두모델 비교완료나채택판정이 아니다. 비용0 및노출일치대조·S/앙상블·2025는 아직 후속단계다. 네짧은창은 별도reset계좌이며 아래CR의평균을 연간누적으로 취급하지 않는다.

| 창 | CR% | Sharpe | MDD% | turnover% |
|---|---:|---:|---:|---:|
| 2024-01 | -0.9028 | -0.755243 | 4.3118 | 6.206381 |
| 2024-04 | -4.5198 | -7.024323 | 5.6020 | 1.341785 |
| 2024-07 | -2.0503 | -3.029850 | 5.3828 | 4.132056 |
| 2024-10 | -3.5315 | -2.591596 | 4.5166 | 4.771045 |

중요원인: fallback97일은 SLSQP불수렴이 아니라 **단순수익률sample≤−1 물리제약 실패**다. 756000elements 중229개(0.03029%),97forecast origins에 발생, min−6.982707/max7.220191. 사전등록대로 해당forecast전체HOLD했고 sample을clip/drop하거나 재튜닝하지 않았다. 모델loss감소는 샘플의물리적지원영역이나투자품질을 보증하지 않는다. 방금중간표현의‘최적화실패’는기술적solver오류로 읽히지않도록 이원인으로정정한다.

독립수식wrapper가현재·보관 봉인26계좌를검산: passedTrue/실패0/최대오차4.6566128730773926e-9(abs1e-7,rel1e-9). 원독립worker작성검산기 보존, 신규시간순서만root수정한별도checker는 최종financialreview에서검토해야한다. 같은성과엔진재실행0. 검산subprocess의파일open→마지막출력시간 약27.720초를 verification_time에차감(원장방법 및conservativewall추가차감 유지).

감독 PID8349와 다음D seed20261005학습 PID12537실행중; 최신step6201/100000. 원장 {"fits": 4, "accounts": 26, "origins": 255, "workers": 8, "active_seconds": 30692.94602503907}. 남은mandatoryfit6(최종4포함), 최종계정35/origin1000/verification7200sec/finalworker2 보호. 감독은중단하지 않았고 새중복fit을수동실행하지 않았다. 아직COMPARISON_COMPLETE=False. 기존study.py가2model×2seed2024→freeze→최종4fit·2025→전체검산·최종2review로계속한다.

증거(새연구root아래): verification/first_fit_completed_after_reconnection.json, first_completed_model_account_audit.json, first_D_physical_support_diagnostic.json; fits/D_20261004_train2023/completed.json·checkpoint.pt·training_log.json; forecasts/D_20261004_train2023/; accounts/*2024*/. 상태status.json와 budget_ledger.json. 원본data/기존결과/source변경없음(이번보고/검산JSON/원장verification시간·mutablestatus만추가갱신). V5·cycle27·금융LLM·제출/등록/이메일·유료서비스실행0.
