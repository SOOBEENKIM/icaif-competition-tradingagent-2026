# boundary와 gate 독립 검증

AAPL 9월16~17일 1분봉 접근은 성공했다. 원본780행, 정확780분 grid, null/숫자부정합/중복/범위밖0, 17일7개executionOPEN 원본·정규화 일치. 원본 timestamp는datetime문자열이고 meta.exchange_timezone=America/New_York이며 EDTUTC−04:00으로변환했다. 16일마지막30완료분봉 예열도확보됐다. 이는AAPL표본이며30종목권한·계정Basic등급·잔여quota는미인증이다.

| 원본 datetime | ET | UTC | 원본OPEN문자열USD |
|---|---|---|---|
|2026-09-17 09:30:00|2026-09-17T09:30:00-04:00|2026-09-17T13:30:00+00:00|334.75500|
|2026-09-17 10:30:00|2026-09-17T10:30:00-04:00|2026-09-17T14:30:00+00:00|333.47000|
|2026-09-17 11:30:00|2026-09-17T11:30:00-04:00|2026-09-17T15:30:00+00:00|333.13000|
|2026-09-17 12:30:00|2026-09-17T12:30:00-04:00|2026-09-17T16:30:00+00:00|336.029999|
|2026-09-17 13:30:00|2026-09-17T13:30:00-04:00|2026-09-17T17:30:00+00:00|335.44000|
|2026-09-17 14:30:00|2026-09-17T14:30:00-04:00|2026-09-17T18:30:00+00:00|335.79999|
|2026-09-17 15:30:00|2026-09-17T15:30:00-04:00|2026-09-17T19:30:00+00:00|337.0050049|

체결분봉과종가는분리했다. 10월6일dailyclose333.63000은독립날짜label가격이다. 7일daily는미확보. 두EOD응답의timestamp1791403140 반복·의미미정 문제가남아있어 해당EOD가격은evaluation_use_approved=false로격리했다. 15:59분봉close 대체0. actualasofavailability와organizerfeedmatch는미확인이다.

현재gate의boundary는true지만recentprobe는daily1행때문에false이므로전체수집은blocked다. 기존gate는요약행수/플래그를신뢰하며전체rawdategrid·동일중복·비대상null·EODepoch를재검증하지않는다. 오프라인AST시험에서누락/중복/범위밖auditflag와EODepoch문제를추가해도기존표현식은그항목을읽지않는다. 이는실제추가daily가격을확보했다는뜻이아니다. 메모리에서원본구조만변형한9개negativecase는독립strictchecker가모두거부했다. fake가격dataset/인증/network호출은없다.

최소수정제안: raw기반gate, source_date/epoch/derivedsessionmap/semanticunknown분리, 모든중복보존경고, calendarclose조회, 2호출dailyboundary진단과검증된보완run참조. 운영수집기·normalizer는아직수정하지않았다. 보완시험설계는상위daily_boundary_diagnostic_plan.json, 원인보고는daily_gap_EOD_timestamp_diagnosis_ko.md이다. 먼저사용자가별도승인·직접실행할두일봉요청을설계했으며실행stage/명령은아직추가하지않았다. 전체수집시작0,키조회0,원본수정0.
