# FinCast V5 비용 검증 결과

기록 UTC 2026-10-03T21:28:49.631116+00:00. 실제 Mac 접근 및 CPU 실행 완료. FinCast는 2023H2·2024 전기간 진단을 통과했으나 2024 비용·노출 대조 게이트 실패로 중단한다. 2025 평가·승격은 하지 않았다. V5 전체는 새 방법 사전 검토를 계속한다.

## 실행 및 버전

Mac arm64, 24 GiB, CPU float32. 기존 `.venv-model-comparison` Python 3.11.17·Torch 2.14.1·NumPy 2.4.6·Pandas 3.0.6. 기존 환경 무변경, FinCast 부가 패키지는 V5 `sources/fincast/deps`에만 설치. 공개 코드 commit `488b19d1d85fa2b3d4b93469530cefdcf1cc97a4`, 공개 가중치 HF revision `2d7d90b159db8961d27c2cf165d51195902ef92b`, SHA256 `d5ca999b02c944effa60d2b94174dc4d5a0cd2c0543ae289b2e36f37431492a8`, 3,966,703,063 bytes. 공개 무인증 다운로드 942.77초로 20분 준비 한도 내. 991,436,960 파라미터, 로딩 peak RSS 8.16 GB. 패딩 20+실정보 140, 실제 v1 experts4/top2, hourly freq0, horizon16, 채널60 묶음, median price ratio. 이는 기대수익률·공동 수익률 분위수의 보장이 아니다. 파라미터 float32와 역정규화 출력 float64를 구별한다.

## 실제 결과

- 첫 strict load 실패는 expert3/실제4 불일치. 0 forecast·0 fit, 8.11초를 과금했다. 원본 보존 후 공식 코드 근거로 한 번만 수정했다.
- 3 cutoff preflight: fresh13, 미래 NaN/extreme/append·순서 불변성·가격 역정규화·shape 통과, p95 0.686초.
- 2023H2: 126 origins, 125 next-open+1 final-close, fresh123+봉인 캐시3. rank IC 0.02394, top10−EW 0.0003203. C0 개선 진단 통과하나 여러 CI가 0을 포함하여 성과 승격 근거로 사용하지 않았다.
- 2024: 252 origins, IC 0.02350, top10−EW 0.0002996, 양의 분기 3/4로 연간 진단 통과. 마지막 close 별도 유지.
- 비용 대조: 각 4×15일 FINCAST/C0FALSE/B_VOL/B_MATCH 16 계정 엔진, B0/B1 기존 봉인 8개 재사용. 평균 노출 대응 순초과수익 +0.0010649 (0.1065%p), 개선 2/4, 평균 Sharpe 조건 실패. 95% block3 CI [−0.00434845, 0.00645786]. 회전율·수수료·MDD 조건 통과만으로 전체 실패를 뒤집지 않는다.
- 009 단계는 실제 FINCAST Jan 엔진 완료 뒤 순수 후검증에서 list×float TypeError로 실패했다. 318 forecast와 실패 계정 예약을 모두 과금·보존했다. 010은 ndarray 후검증 수정, 동일 캐시·최초 봉인 계정 순수 검증 재사용, 나머지 15 엔진만 실행했다. 모델·첫 엔진 재실행·환불 없음.
- JSON의 NumPy bool 문자열은 봉인 원본 그대로 보존한다. 새 `fincast_cost_aggregate_audit.py`가 원시 bool로 모든 조건·24행 집계·일별 NAV block3 CI를 독립 재계산하여 실패 결론을 확인했다. 모델/fit/계정 엔진을 실행하지 않았다.

누계(추가 후보 과학 실행 전): `{"account": 19, "fit": 1, "forecast_origin": 1527, "trading_llm": 0, "science_seconds": 430.9407544560672}`. 보호 데이터·기존 결과·cycle27 재실행 없음. 마지막 전체 보호 manifest 검증은 이전 증거이며, 최종 종합 시 다시 무변경 검증한다.

## 재현 및 검토 범위

V5 폴더 `immutable_preregistrations/007_fincast_threecutoff_preflight_v3.json`, `008_fincast_full2023_diagnostic.json`, `009_fincast_full2024_cost_comparison.json`, `010_fincast_cost_completion.json`에 코드·입력·가중치·시각·예산이 봉인되어 있다. 해당 기존 cycle은 재실행하지 않는다. 모델 호출 없이 재집계:

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/research_v5_20261004/fincast_cost_aggregate_audit.py
```

근거: V5 `cycles/010_fincast_cost_completion/selection.json`, `aggregate.csv`, `model_comparison.csv`, `prior_result_reuse.json`, `local_verification/fincast_cost_aggregate_audit.json`, `local_verification/fincast_full2024_audit.json`. Ruflo 사후 검토 `orchestration/ruflo/runs/v5_inv_pre_fc_post/workers/fc_cost_post/response.json` decision approve, digest `ce2273a5e76bf9d8a2e61a300edfd329233b8d5b8063aa463286399119132455`. 이는 제한된 집계·소스 검토 승인이다. 독립 reviewer가 원시 시장 가격, 실제 계정 엔진, 최신 원장, 일별 NAV CI를 재생한 것은 아니다. 원시 가격·입력 hash·시각·참값은 별도 로컬 Python 감사, 엔진 회계는 각 local cc.verify로 검사했다. 로컬 CI 재계산과 외부 제한 집계 검토를 혼동하지 않는다.

## 공식 설명·추정·미확인

[공식 FinCast 논문](https://arxiv.org/html/2508.19609v1)은 금융 시계열 예측 및 US71/US14L benchmark를 설명한다. 그 benchmark의 MSE/MAE 주장을 대회 수수료 후 성과로 대체하지 않았다. [공식 구현](https://github.com/vincent05r/FinCast-fts)과 [공개 가중치](https://huggingface.co/Vincent05R/FinCast) 버전은 로컬 metadata·hash에 남겼다. 소스 Apache2/HF card apache-2.0 관찰과 README 연구·교육 문구는 실운영 자격 확정이 아니다.

관찰: 기존 Parquet 2021–2025만 존재, `close==adjclose`. 공식 자료에서 데이터 공급자의 bar 시작/끝·확정 공개 시각·가격 조정 정책은 확인되지 않았다. 연구는 ET label+60 완료와 09:09 cutoff를 명시적 가정으로 사용했다. 공개 XNYS schedule의 기간 grid 일치가 공급자 semantics를 증명하지 않는다. 사전학습 중복 여부 미확인, 기존 연구에서 2024/2025 일부가 이미 관찰되어 blind라 주장하지 않는다. 2026 실입력·계정·무료 크레딧·실제 LLM 운영은 미확인/이번 외부 실행 제외. browser는 GUI 없이 web 조회 도구를 사용했다.

다음 단일 가설: iTransformer-inspired 소형 모델이 30종목 간 attention과 보유기간 수익률 직접 MSE 학습으로 marginal-price-ratio 한계를 줄이는지 검증한다. [원 논문](https://arxiv.org/abs/2310.06625v4), [공식 repo](https://github.com/thuml/iTransformer)에서 방법·MIT repo를 확인했으나 금융 portfolio 우위는 미확인이고 FinCast Table3에도 iTransformer는 없다. 2026 신기법·저자 재현이라고 주장하지 않는다. 최대 30분/3개 일차 출처 검토 완료, 새 등록 011 v2를 독립 사전 검토 중이다. 학습1·forecast≤160·과학≤1800초, 2021–2022Sep 학습/2022Q4 내부선택/2023H2 진단. 성공 후에만 별도 봉인 2024 비용 대조, 실패 시 구체 결함의 한 번 수정 이상은 하지 않는다.
