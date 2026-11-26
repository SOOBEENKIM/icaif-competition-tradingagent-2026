# ICAIF2026 V5 실행·검증 최종 보고서

기록 UTC 2026-10-03T21:47:15.981777+00:00. 실제 Mac 접근, 승인된 초기 Ruflo bundle과 후속 모델 비교·연구 agent 검토·LLM shadow·로컬 운영 검증을 완료했다. **고정 성과 기준을 통과한 후보는 없으며, 실제 대회 운영 준비는 미완료다.** FinCast 비용 게이트 실패 후 최대 30분/6개 일차 출처의 다른 방법 검토와 단일 소형 모델의 초기 시도+한 번의 오류 수정을 실행했다. 등록된 family 종료 조건을 충족했으며 추가 튜닝·강제 앙상블·2025 확대를 하지 않는다. 남은 예산은 성공 근거 없이 소진하지 않는다. 과거 단계 보고서의 FinCast 미실행·다운로드 제외·제안-only 문구는 현재 직접 승인과 실제 완료 결과로 대체하며 원본 단계 보고서는 V5 local_verification에 보존했다.

## 1. 실행 환경과 데이터·코드 버전

Mac `/Users/soobeenkim/Projects/ICAIF2026`의 읽기·Python 실행·승인된 쓰기를 확인했다. macOS27.0.1 arm64, 물리24 GiB, Python3.11.17. 기존 `.venv-model-comparison`: numpy2.4.6/pandas3.0.6/torch2.14.1/chronos2.3.2/transformers5.18.0/scipy1.17.1/pyarrow25.0.1. CPU float32; 실제 MPS/MLX 전환을 검증하지 않았다. 기존 환경 무변경, FinCast 공개 추가 패키지만 V5 `sources/fincast/deps`에 고정 설치했다. 모델 파라미터 dtype와 역정규화 출력 dtype(float64)는 구별한다. seed20261004, 실제 source/dependency SHA·package version·checkpoint SHA는 각 immutable_preregistration에 있다.

원본 Parquet 7,158,693 bytes, SHA256 `d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a`. 263001×10, 30종목,1255일, 2021-01-04~2025-12-31, **2026 관측 없음**. Kit1.0.0, manifest 출처 commit `ad237b074d31dca39c5c975b3e5cb61cf85a8feb`; 로컬 Git 메타데이터 부재로 원격 byte동일성·최신성은 미확인이다. 실제 kit 파일 SHA를 사용했다. V5 지시문 SHA `dd73c83b038791f588fc9f75fe37bc69610795e5bbb3a08cf185715a10c57880`, 초기 bundle SHA `74815117d550c8eb579e92842729b609992ef56d9e1f6afa3571f41ac32c7dd4` 유지.

| 계열 | 고정 버전·실행 구성 |
|---|---|
| Chronos | checkpoint ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a; open/close·140 완료 bar·crossFalse/True 비교 |
| TimesFM2.5 | source e51928e27119cb17bebc005be2696b75e0a9e688; weight revision1d952420fba87f3c6dee4f240de0f1a0fbc790e3; SHA2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8 |
| Diffolio 차용 축소 | 저자 재현·기존D4 아님;101761params/hidden64/4heads/2blocks/dropout.1/AdamW1e-4/noiseMSE+.01alignment/cosine100/DDIM20/64samples |
| FinCast | source488b19d1d85fa2b3d4b93469530cefdcf1cc97a4; HF2d7d90b159db8961d27c2cf165d51195902ef92b; v1.pth3966703063bytes/SHA d5ca999b02c944effa60d2b94174dc4d5a0cd2c0543ae289b2e36f37431492a8;991436960params/expert4/top2/140情報+20maskedpad/horizon16/60channels/medianprice ratio |
| 소형 inverted-return | iTransformer 아이디어 차용 직접 구현·저자 재현 아님;76929params/30asset tokens/140history+11pastfeatures+3knownhorizon/hidden64/4heads/2blocks/AdamW1e-4/MSE/batch32/max2000update |

## 2. 점검 결과·실제 실행·재현 코드

기존 `docs/ICAIF2026_readiness_final_recheck_20261003.md`와 `reports/readiness_delegation_recheck_20261003/`의 현재 notebook 4code셀 실행·오류0·합성kit10검사 결과를 먼저 재사용했다. 이번에는 notebook·cycle27·과거 성과를 재실행하지 않았다. Parquet schema: timestamp_et/trading_date timestamp[ns], ticker/sector_group string, OHLC/adj_close double, volume int64. 원본 null·키중복·비양수/비유한가격·OHLC관계위반0. 8805 timestamps, 65시각의 일부 종목 부재로 관측 timestamp×30 격자1149칸 누락. 예외14:30/15:30 bar56행/10일 보존. `close==adj_close` 전체 관찰은 조정 정책의 증명이 아니다. 종목/sector universe 일치, 거래량 음수·0·비유한0.

Kit 입력은 원본 Parquet 직접이 아니라 timezone-aware observations(timestamp,available_at,close)이다. 합성 agent→decision JSON→schema/semantic validator→evaluator 경로 검증을 재사용했다. 원본 Parquet에 available_at가 없으므로 실제 공식 입력 adapter의 정확성은 미확인이다. 연구에서 만든 전체 XNYS1255일/조기폐장10일 grid 일치를 매 실행 전 검사하고, label+60 completion·09:09 cutoff·140완료bar를 명시적 연구 가정으로 사용했다.

| 실제 실행 | 신규 forecast | fit | 신규 계정 엔진 | 판정 |
|---|---:|---:|---:|---|
| Chronos2023H2 crossFalse/True |272|0|0|True 진단만 통과·CI0 포함 |
| TimesFM2.5 2023H2 |136|0|0|IC−.02368/selection−.0003264 실패 |
| Chronos 전체2024 |252|0|0|IC−.001018/양의분기2/4 실패 |
| Diffolio 최초 |277|1|0|134866/241920 samples≤−1·risk 실패 |
| Diffolio 단일 고정x0 보정 |136|0|0|물리하한 통과, IC−.00814/CRPS·ES 모두대조보다악화 |
| 합성14round 운영 |0|0|3|재시작·연속참조·수수료·schema·20장애 통과 |
| FinCast 최초 expert3 load |0|0|0|실패·8.113초 과금; 공식4expert 한 번수정 |
| FinCast 수정3cutoff |13|0|0|shape/유한/역변환/future/permutation 통과·p95.686초 |
| FinCast 전체2023H2 |123|0|0|126origins 중캐시3; IC.02394/selection.0003203 진단 통과 |
| FinCast 전체2024+고정 비용 시작 |318|0|1|annual IC.02350/selection.0002996/양의분기3/4 통과; 첫계정완료뒤 후검증list TypeError로cycle실패 |
| FinCast 비용 완료 |0|0|15|기존forecast/첫계정재사용; 비용게이트 실패 |
| inverted-return 최초 |14|1 실패|0|untrained 통과 후 첫update 비유한 label 실패 |
| inverted-return 한 번 label 수정 |154|1|0|전후causality 통과;126origin IC−.005172/selection+.0007052로고정게이트 실패 |

누계 **계정19/128·fit3/4·forecast1695/2400·거래LLM0/80·science453.208546/43200초**. 잔여109/1/705/80/42746.791454초. Failed fit/계정/준비와 과학 child 초기화→종료 walltime도 차감·환불0. 미정산예약0·실행중 science0·research worker0. Science와 별도 공개 모델 다운로드942.768초(20분 이내), 연구 검토 worker 누적 시간은 `research_execution_summary.json`에 구분한다. 최대 worker2/heavy1, legacy 계정cycle25상한, exact source+registration pre-review, 독립 watchdog/시작장벽/부모종료 감지/전체 deadline UTC2026-10-07 09:00 유지. 연결 단절 뒤 cycle012 예약·폴더·승인 봉인이 전혀 없음을 확인한 후 최초 실행했으며 완료 FinCast 또는 cycle27을 재실행하지 않았다.

FinCast 비용 결과는 4개 독립 reset 15일 계정의 평균이지 연속 연간 수익이 아니다. 후보/C0FALSE/B_VOL/B_MATCH 16 엔진과 B0/B1 기존8봉인 대조를 사용했다. 평균 노출 대응 순초과수익 **+.0010649 (0.1065%p)**, 개선 **2/4**, 평균 Sharpe 차이 **−.15126785**, block3 95%CI **[−.00434845,.00645786]**. 전체 조건 실패로 family중단·2025미사용·승격없음. 최초 FINCAST Jan 엔진은 이미 봉인 완료됐고 cycle 실패 과금은 유지; 010에서 순수 ndarray 후검증만 수정하고 해당 엔진·120캐시조회 재사용, 나머지15엔진만 실행. NumPy bool 문자열 원본을 바꾸지 않고 새 canonical boolean 감사가 집계·CI를 재계산했다.

대체 방법 검토는 UTC21:15:03 시작, 마지막 출처 기록까지 보수적 경과1228.920초(20분29초, 교차 수행 작업 포함)로30분 이내 완료, 성공한 일차 출처4개/접근 시도5개/429재시도0/후보1개. 누적 시간·출처 증거는 `local_verification/methodology_review_final.json`에 저장했다. 최초 fit의 NaN은 원본null이 아니라 grid 재색인 후 일부 final-close 패널칸 부재였다. 모델 재실행 없는 감사로 2021-04-19/2021-10-25/2022-01-24의 close21/20/17개 부족을 확인하고 날짜의 두 endpoint·30종목 전체 제외. 분할 경계2022-09-30/2022-12-30도 whole-origin purge. 원본/실패·14forecast·fit1·4.458초 과금 보존. 수정 fit은 train332일×2=664tasks, inner62일×2=124tasks, train-onlyglobalrobustscaler, innerMSE 기준best250update 선택,1000에서고정patience3종료(12.655초). 평가기간 손익으로 checkpoint를 고르지 않았다. 이후14fresh전후불변성+126diagnostic 완료, 원시가격·입력SHA·label·분할·154예약을 저장 출력만으로 감사해 최대지표오차9.89e−17. IC양수조건 실패로 양의top10성과/최종close를 이용해 승격하지 않는다. 한 번 오류 수정 후 추가fit·seed/손실/context 탐색없음.

운영은 합성14round/2R1TARGET/12HOLD/3엔진, cash/shares/fees 재시작 복원·uninterrupted 일치, earliestinvalid 불대체·UNKNOWN/ACKED/REJECTED 재시도 차단·strictasof<deadline·Draft202012와kit semantic·20장애 검증. fee/gross=.001. agent_v3 32shadow/parser fixture와 정상/주의/방어 exposure상한1/.5/.25·timeout numericfallback·stale HOLD는 구현 증거이다. **실제 거래LLM 기여나2026live/feed/auth를 증명하지 않는다.** HOLD는 all-zeroTARGET가 아니다.

재사용할 산출물: `experiments/research_v5_20261004/immutable_preregistrations/`, `reviews/`, `cycles/`, `supervisor_logs/`, `science_ledger.json`, `api_ledger.json`. 완료·실패 cycle은 자동 재실행을 거부한다. 모델·엔진 호출 없는 재현 감사:

```sh
cd /Users/soobeenkim/Projects/ICAIF2026
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/research_v5_20261004/fincast_cost_aggregate_audit.py
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/research_v5_20261004/inverted_results_audit_v3.py
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/research_v5_20261004/verify_preservation.py
```

원래 데이터/notebook/kit 재현 코드는 `scripts/verify_readiness.py`이며 새output폴더를 요구한다. 이미 통과한 검증을 이번 상태 확인 때문에 반복하지 않았다. 오래된 937forecast 하드코딩 audit는 현재 상태용으로 실행하지 않는다.

## 3. 공식 근거·독립 검토·미확인

초기6worker 포함 실제 CodexCLI **45회**, 최종 Ruflo 연결 성공·backend실패0. 일부 과거 긴agentId 오류의 serialfallback 기록은 성공으로 바꾸지 않았다. 현재 ChatGPT로그인 연구 Codex가 code/publicdocs/생성forecast/파생집계 최소 패킷을 검토했으며 실제 tradingGPTAPI와 다르다. read-only는 완전한 filesystem 읽기 격리를 뜻하지 않는다. 원본가격·참값·Parquet·weights·개인자료·계정인증·secret은 reviewer패킷에 넣지 않았다. 추가 유료/시장/tradingAPI·제출·이메일·등록0. 실패 과학/정적review 거절과 권한auto-review 거절을 구별한다.

FinCast 마지막 review `orchestration/ruflo/runs/v5_inv_pre_fc_post/workers/fc_cost_post/response.json` approve/digest ce2273a5e76bf9d8a2e61a300edfd329233b8d5b8063aa463286399119132455는 24행 집계·소스 검토이다. 원시가격/원장/일별NAVCI를 reviewer가 재생한 것은 아니며 원시가격은 로컬 감사, 회계는 각cc.verify,CI는별도local순수감사로 확인했다. 새후보 마지막 review `orchestration/ruflo/runs/v5_inv_post/workers/inv_post/response.json` approve/digest `6dba986c4efa83252371a195a9f660754d1f0c75ceebe83e35cf3a7a38d44d84`는154생성배열/hash/불변성/CSV/학습identity/복사원장검토이다. 외부 reviewer의 원시가격·checkpoint·scaler 재생이라고 주장하지 않는다. A/C/D와 합성운영 기존postreview도 제한범위결론이다. Approve는 **실패 결론·검토 범위 승인**이며 모델성과·실거래승인이 아니다.

**관찰 사실**: 실제 기간·naive시각·null/패널누락·가격관계·close==adj_close·로컬실행 결과. **공식 설명**: [대회](https://hackathon2.deepintomlf.ai/competitions/99/#/pages-tab), [규정](https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/rules.md), [평가](https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/evaluation.md), [LLM정책](https://raw.githubusercontent.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/main/starter-kit/docs/llm_and_external_data.md)에서30long-only/개별.30/합≤1/거래금액.001/earliestattempt·invalid교체불가/validationOct8~9ET14round를 대조한 기존기록을 재사용했다. 사이트 초기직접오류와 기존IAB읽기자료 사용은 이전readiness문서에 남겼다. 후속논문·공개모델조회는 web도구, Safari/Chrome GUI 사용없음.

**연구 가정**: America/New_York label+60분 completion/availability,09:09cutoff,140완료bars,next-modeled-open 체결 proxy. **미확인**: providerbar시작/끝·actualavailable_at/revision/가격조정split/dividend기준·공식1분체결/16:00valuation·2026실입력·계정/auth/무료credits·사전학습중복. 달력 일치나close열일치로 확정하지 않는다.2024/2025일부는 기존연구에서 이미관찰되어 blind라고부르지 않는다.

[FinCast논문](https://arxiv.org/html/2508.19609v1)의 금융가격 MSE/MAE benchmark는 대회 비용 후 투자 우위가 아니다. [공식code](https://github.com/vincent05r/FinCast-fts)·[HFweight](https://huggingface.co/Vincent05R/FinCast)의 Apache2card/README연구교육문구를 구별하고 운영license자격은 단정하지 않는다. [iTransformer원논문](https://arxiv.org/abs/2310.06625v4)·[공식MITrepo](https://github.com/thuml/iTransformer)의 invertedvariateattention 방법을 차용했다. FinCastTable3에는iTransformer가 없다. [2025수정 금융portfolio논문](https://arxiv.org/abs/2408.03320v3)은 hedgefund·외생indices/FX/commodity+PolyModel조합의저자성과주장이며 본30equityhourlylongonly비용실험의재현이아니다. 2026신규모델/검증된calibration/jointreturns/attention단독기여를 주장하지 않는다. [iTransformer-FFC2025](https://www.mdpi.com/2079-9292/14/12/2378)는429접근실패로성과근거로사용하지 않았다. Moirai2Rsmall CC-BY-NC4.0 대회·운영 적합성 미확인으로inference0보류. 두 적격family가 없어 앙상블을 강행하지 않는다.

## 4. 종료·다음 실험안 단 하나·보존

완료 기준은 등록된 진단·비용·runtime검사·오류수정 한도·후검토·보존 검증이며 모두 기록했다. **성과 후보 없음, 실제 운영 목표 미달**을 정상 실패결과로 남긴다. 남은1fit/705forecast가 새근거 없는 재튜닝 허가를 뜻하지 않는다. FinCast·소형대체모델의 초기+한 번수정·고정게이트실패로 해당계열을중단하고2025평가·live전송으로진행하지 않는다.

다음 실험안은 **공식2026입력/as-of 계약의 단일 로컬 dry-run**이다. 후보는 현재 numeric검증경로와 안전HOLD경로이며 모델훈련·다른성과후보추가는없다. 자료는 공식validation2026-10-08~09ET의14round에 해당하는 실제available_at가포함된140완료bar snapshot/계정asof/공식schedule이다. 원천bar의미·공개시각·조정정책·계정입력확인이 선행돼야 한다. 현재자료없음으로 **이번실행0**. 최대로컬batch1회·14round검사, model/fit/financialengine/tradingLLM/제출0회,후속오류전체재실행0회. 완료는모든cutoff·asof·140bars·누락·계정clock·schema와HOLD/TARGET구분일치; 불일치/정책미확인/입력누락이면즉시HOLD보고·중단. 이단일안은실제가격성과평가나비밀번호제공을요구하지않는다. 최소해소자료는공식입력snapshot과provider시각·조정정책및계정asof설명이다. 제외된시장수집·계좌/auth/API·제출은실행하지않았다.

`local_verification/protected_final_verification.json`: **13800기존파일변경0/누락0**, 원본dataSHA동일,V4stateSHA `158cba52d361694767ac46930fec8a8cb20077c94f68f57cd91de1d2f8ecec30`,cycle27재실행0. 변경은V5신규코드·등록·결과·로그·공개모델source/deps·안전review패킷·V5mutable상태·새V5docs에한정. 파일별크기/SHA/목록은 `changed_files_v5.json`, 최종 봉인/원장/프로세스 증거는 `local_verification/final_metadata_checks.json`, `final_process_state.json`. 원본과기존결과는보간·삭제·덮어쓰기하지않았다. 전체Parquet/로그덤프없고secret은보고서에포함하지않는다. 상세FinCast기록은 `docs/ICAIF2026_V5_FinCast_cost_verification_20261004.md`이다.
