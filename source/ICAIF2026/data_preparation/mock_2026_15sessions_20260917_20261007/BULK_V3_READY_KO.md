# 사용자 직접 전체 수집 — v3 준비 완료

```bash
cd /Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007
python3 collect_twelvedata_manual.py --stage collect --remaining-credits 90
```

실제 남은 무료 quota90이상을 직접 확인한 후 숨김 키 입력·SEND를 진행합니다. agent 인증호출/키조회/자동수집0. 추가 MSFTprobe는 요구하지 않습니다. 기존 probe·boundary·daily 진단의 원본·메타데이터·해시·Oct7 OHLCV일치를 preflight로 재검사합니다. 실패하면 키 입력 전에 차단합니다. 전체30종목 권한은 사전 인증하지 않고 각 실제 응답에서 검증합니다.

30종목×(분봉2구간+일봉1구간)=90호출/예상90credits. Basic 공개한도8/min,800/day이며 다른도구 사용량은 unknown입니다. 최대90시도·동시성1·8.5초간격·재시도0. 89간격=756.5초(12분36.5초), 응답포함 약13~20분 추정; 지연 시 더 길고 각 요청 timeout30초. 공식요청에 credentialURL/query 없음, Authorization헤더만 사용, 리다이렉트 모두거부, 키저장/환경·history조회 없음.

분봉 구간은 Sep16 09:30~Sep25 15:59와 Sep28 09:30~Oct7 15:59 ET. 각각8세션3120행<5000, 합16세션6240분, 중복0입니다. Sep17 첫09:10cutoff 입력용 Sep16 마지막30분이 포함됩니다. 일봉은 Jun23~endOct8로 요청하되 완료labelJun23~Oct7(75세션)만 사용: 초기warmup60+평가15=75,30종목2250행. 평가기간Sep17~Oct7 변경없음. Oct8라벨은 제외·원본보존.

인증·quota·불명확403·연결/redirect/server오류는 중단합니다. 명확한 개별symbol/plan 권한오류와400/404, semantic누락/범위실패는 원본과오류를 남기고 잔여요청 계속. APIkey/auth/quota문구는 plan문구보다 우선해 중단합니다. 유효한 exact행만 정규화하고 대체·보간·기존parquet재사용0입니다. 결측-only 응답은 확보행을 보존하되 range완전성false, 다른semantic오류는 요청자료를 제외합니다. 오류가 있는 실행은 exit2이고 정상로그만으로완료라하지 않습니다.

결과는 새 `twelvedata_user_runs/<UTC>_collect/`에 raw, source metadata, normalizedinput, exactexecution/sessionclosepanel, asof, missing/errors, raw검증, bulk_manifest/stage_result, SHA256를 분리합니다. [SCHEMA_BULK_README_KO.md](SCHEMA_BULK_README_KO.md) 참조. source검증성공과 organizer/auctionunknown을 별도flags로 유지합니다. EOD후보는 계속격리, 마지막분봉close대용0. 입력 originalpublished/received와 safeearliestunknown, available_at_verified=false 유지.

실제 인증bulk runtime은 사용자실행 전 미검증입니다. 보안26·bulk오프라인40·기존회귀32/16/26 PASS, 네트워크0·실제키조회0. 변경전코드+해시는 `versions/20261008_before_bulk_v3/`에 보존했습니다. 기존 연구/사용자원본은 수정하지 않았습니다. `manifest.json.bulk_execution_preparation`이 현재실행준비상태이며 과거보고서의 bulk차단은 당시판단입니다.

무료·정의근거: https://twelvedata.com/pricing , https://twelvedata.com/terms , https://twelvedata.com/docs , https://support.twelvedata.com/en/articles/9935903-us-equities-market-data , https://support.twelvedata.com/en/articles/6374888-why-close-and-ohlc-prices-can-differ .
