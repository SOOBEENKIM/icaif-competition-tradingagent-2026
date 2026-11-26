# 사이클27: 두 과거 연도의 보정 통합 결과

2026-10-03 11:24 KST 실행 완료. 연구 전체는 **IN_PROGRESS**이며 이번 사이클은 **검증 완료·개선 실패**다. 최초 readiness 과제로 돌아가지 않았다.

## 가설·고정 조건

완료 세션 feature를 사용하는 기존 classifier를 재학습하지 않고, classifier2021→2022와 classifier2021~2022→2023의 out-of-time 확률·실제 절대 보유 수익률 27,420표본을 합쳐 한 isotonic map을 학습했다. 배포 classifier는 사이클25 동결본이다. 서로 다른 학습 연도 확률의 비교 가능성은 가정이다. 최대 label endpoint는 2023-12-29 16:00 ET이며 2024/2025 fit은 없다.

원래2024 1/4/7/10월 첫15관측 거래일만 개발 평가했다. 하루 실제 다음 open/최종close 보유 horizon,140입력,top10,부분반영0.25,margin0.0002,fee0.001과 long-only·cap0.30·USD1m를 유지했다. 참조 B0/B1/수정된 최초M1 및 기존 incumbent 결과는 재사용했다. 새2025 또는 별도 평가를 소비하지 않았다.

## 결과·해석

네 창 모두 거래0,비용0,최종NAV USD1m이며 평균 비용 후 수익0%,Sharpe0,MDD0,turnover0이다. 동일 quartet 평균순위2.125(최초M1 3.3125)지만 양수 평균수익·2개 이상의 양수 창 조건을 실패했다. 동결 incumbent 대비 수익 −0.259187%p다. 현금과 같은 결과를 모델 성공으로 표시하지 않는다.

60개 개발 forecast의 예측 수익 범위는 −0.148660%~+0.049431%였다. 60개 실제 결정 모두 COST_GATE_HOLD다. gate 비용·margin을 변경하지 않았다. 2022보정 표본 평균 실현수익 −0.0677%,평균 확률0.5311;2023은 +0.1007%,0.5079다. 연도간 확률의 정렬과 절대 수익 기준이 불안정할 가능성이 있으나 이 집계만으로 원인을 확정하지 않는다. 보정 단일 연도 의존성을 이번 통합으로 해소하지 못했다.

## 예산·검증·보존

실제 계정5/6:후보4,참조0,smoke1,재시도0. 계산68/71:feature matrix1,확률pass2,isotonic fit1,모델load2,예측origin62(60+미래삭제검사2). 합계73/77,900초 한도 이내에 완료했다. 완료단계 재실행0,실패시도를 현금으로 치환0.

독립 계정 검증5개PASS,forecast target/실제보유 endpoint 일치,동일hourly평가지표·15일마감 포함,ledger·제약·공식수식 대조PASS. 미래 관측 삭제시 예측차이0. 전체v3 계정87개 봉인·budget/추가후보차단PASS. 원래 보호8,577파일·원본Parquet·환경lock 무변경. bar 시각/실제availability/가격조정과 공식1분 체결 동일성은 여전히 미확인이다.

## 메타데이터 정정

원본 출력의 후보 이름은 import된 사이클25 함수의 label을 상속하여 M6D_completed_session_features로 잘못 표시됐다. 등록된 실제 후보는 M6D_pooled2022_2023_calibrated다. 60개 prediction checkpointSHA 모두 사이클27의 `f218b47af0ed9fc104317ca9188773597d632d4b303941a1404a485f4b600335`와 일치했다. 원본코드·registry·계정 경로·봉인·CSV·selection은 보존하고 `corrections/cycle27_candidate_label.json`, `comparison_effective.csv`, `fixed_quartet_ranks_effective.csv`, `selection_normalized.json`을 추가했다. 이름 정정을 위해 성과를 다시 실행하지 않았다.

## 결과물·재현 경로

모든 결과는 `experiments/continuous_research_v3_20261003/cycles/27_pooled_session_calibration/`에 있다:
- comparison_effective.csv / 원본comparison.csv, fixed_quartet_ranks_effective.csv
- nav_2024_01.png, nav_2024_04.png, nav_2024_07.png, nav_2024_10.png
- predictions/*.json, runs/*/attempt1의 predictions·decisions·trades·periods·valuation·nav CSV와validation/completion JSON
- hypothesis.json,execution_ledger.json,model_provenance.json,causality_probe.json,report_verification.json

실제 실행 명령:
```sh
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 .venv-model-comparison/bin/python experiments/continuous_research_v3_20261003/pooled_session_calibration.py
```
완료 상태에서 이 driver는 새fit/계정 없이 종료한다. 현재 재현·검증 보고 코드는 `scripts/report_cycle27.py`이며 모델load/추론/성과재실행이 없다. 독립 원장·봉인 감사는 `experiments/continuous_research_v3_20261003/audit_checkpoint_v2.py`다.

## 이후 연구와 이번 승인 범위

이번 직접 승인은 사이클27의 고정 보정·성과 실험과 검증·보고를 완료했다. 연속 연구 전체의 성공·종료 조건을 바꾸지 않는다. 기존 incumbent와 개발 유망 후보20/25는 유지한다. 다음 설명 가능한 가설은 절대 수익 확률 보정 대신 일일 종목간 상대 순위 과제의 안정성을 검증하는 것이다. 이후 사이클은 별도 유한 config/총budget/선택기준을 실행 전에 등록하고 기존 연속연구의 적용 가능한 승인 범위를 확인해야 한다. 이번에는 사이클28을 등록·학습·실행하지 않았다. 이미 본2025를 성공할 때까지 소비하지 않는다. 적응적후보선택·독립평가 부족·foundation사전학습 중복 한계는 유지한다. 외부문의/유료API/대회등록/제출은 수행하지 않았다.
