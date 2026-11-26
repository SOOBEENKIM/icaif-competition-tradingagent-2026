# 일봉 누락·EOD epoch 진단 — 인증 요청 없이 확인

원인 확정은 아직 불가하며 수집기는 수정하지 않았다. 우선 가설은 **날짜-only end_date의 종료일 제외/자정 경계 처리**다. 공식 historical 도움말의 end_date=2020-05-06 일봉 예시는 5월5일까지 반환한다. 이번 요청 start_date=2026-10-06,end_date=2026-10-07도 6일만 반환한다. 이는 지지 근거이며 통제된 재요청/경계확장을 하지 않아 원인 확정은 아니다.

정확한 기존 파라미터: symbol=AAPL,country=United States,interval=1day,start_date=2026-10-06,end_date=2026-10-07,timezone=America/New_York,outputsize=5000,prepost=false,adjust=none,order=asc,format=JSON. 2행 목표에서 outputsize5000이 누락 원인이라는 근거는 없다. daily timezone 파라미터는 공식 문서상 무시되고 exchange-local 날짜를 사용하며 응답 exchange_timezone도America/New_York다. 일봉 datetime은 2026-10-06이라는 **날짜 문자열**이고 epoch는 없으며 close는333.63000이다. 날짜를 다른날이나 다른시각 가격으로 치환하지 않는다.

조회 시각은 2026-10-08 02:51:42.877483 EDT다. 공급자의 일반 historical/EOD 제공 정책인 다음거래일00:00ET보다 늦고 같은probe의 Oct7 EODclose336.67001도 존재하므로 ‘자정 이전에 조회했기 때문’은 맞지 않는다. 하지만 endpoint별 업데이트·cache·거래소 조정 확정 지연은 여전히possible/unknown이다. EOD 제품 문서는 초기미확정가격과 일별재조정후확정가격을 구분한다. 실제 응답에는 개별 publication/reconciliation timestamp나확정등급이 없어 최초누락원인을 특정하지 못한다.

EOD 실제 필드명은 symbol,exchange,mic_code,currency,**datetime,timestamp,close**다. 요청의 date는 각각2026-10-06과2026-10-07, 응답의 datetime도 각날짜를 따른다. 그러나 timestamp는 둘다1791403140 =2026-10-07T15:59:00-04:00이다. 공식API 문서의 /eod responsefield 목록·예시에는 **timestamp가 없으며 정의도 없다**. datetime은 bar-open 관련 시간으로 일반설명되지만 실제응답은 날짜-only다. timestamp가 요청일세션시간인지 최신거래정보인지 캐시/소스오류인지unknown이다. 다른endpoint의 timestamp 정의를 EOD에옮겨 적용하지 않는다. 원본epoch·date label·calendar16:00close를별도보존하며 경매시각 인증하지 않는다.

최소 보완 진단은 **사용자가 별도로 실행하는2호출**이다. A는 기존일봉범위를 그대로 반복하고 B는 다른모든파라미터를 유지하여 end_date만2026-10-08로 바꾼다. 단일요청,8.5초간격,자동재시도0,개인저장,기존getpass/Authorizationheader/redirect금지 보안흐름을 유지한다. plan은daily_boundary_diagnostic_plan.json에 저장했으며 현재수집기에 새로운실행stage를 추가하지 않았다.

| A: 기존경계 | B: 종료일8일 | 해석 |
|---|---|---|
| 6일만 | 6·7일 | 종료일경계원인의 강한동시대비근거; 응답사이업데이트가능성은 명시 |
| 6·7일 | 6·7일 | 최초누락은 지연/cache/갱신가능성; 경계원인으로확정못함 |
| 6일만 | 6일만 | 경계확장으로해결안됨; backend가용성등unknown,전체수집중단유지 |
| 오류/불일치 | 어떤응답이든 | 상태·원인보존,자동재시도/우회없음 |

B가현재일8일을추가반환해도raw는보존하고의도한6·7일만matching한다. 8일가격을7일가격으로대체하지않는다. 단1회B만실행하면7일접근확인은가능하나원래요청과시간도달라져경계vs공개지연을분리할수없으므로원인진단에는2회대비가최소다.

제안된최소수정은 (1)별도2호출진단stage, (2)검증뒤전체수집daily종료경계를8일로하고필수세션coverage확인, (3)보완run증거를bulk gate에서명시적으로참조하며원래stage_result는보존, (4)EODtimestamp/날짜필드/일치warning분리보존이다. 아직적용하지않았다. 기존boundary-probe1호출명령은변경없으며사용자실행대기다.

공식근거: [날짜경계](https://support.twelvedata.com/en/articles/5214728-getting-historical-data), [API문서](https://twelvedata.com/docs), [US historical/EOD 제공](https://support.twelvedata.com/en/articles/9935903-us-equities-market-data), [EOD 확정절차](https://support.twelvedata.com/en/articles/12682324-end-of-day-eod-pricing-market-data). 원문은rawresponses에보존했다. 키조회·인증요청0, 사용자원본변경0.
