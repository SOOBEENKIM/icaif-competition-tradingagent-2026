from pathlib import Path
import datetime as dt,json,hashlib
from zoneinfo import ZoneInfo
import pandas as pd
R=Path(__file__).resolve().parent
# Aggregate each completed scenario, including the mapping-only ablation.
rows=[json.loads(p.read_text()) for p in sorted((R/'experiments').glob('*/*/summary.json'))]
(R/'all_candidate_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n');pd.DataFrame(rows).to_csv(R/'all_candidate_results.csv',index=False)
controls=['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95','original_submission'];directions={'cumulative_return':False,'sharpe_ratio':False,'maximum_drawdown':True,'turnover':True};comparisons=[]
for sc in sorted({x['scenario'] for x in rows}):
 scene=[x for x in rows if x['scenario']==sc];base=[x for x in scene if x['policy'] in controls]
 for cand in [x for x in scene if x['policy'] not in controls]:
  f=pd.DataFrame(base+[cand])
  for m,asc in directions.items():
   f[m+'_rank']=f[m].rank(method='average',ascending=asc);f[m+'_rounded_rank']=f[m].round(10).rank(method='average',ascending=asc)
  f['mean_metric_rank']=f[[m+'_rank' for m in directions]].mean(axis=1);f['mean_metric_rank_rounded_1e10']=f[[m+'_rounded_rank' for m in directions]].mean(axis=1);f['comparison_candidate']=cand['policy'];comparisons.extend(f.to_dict('records'))
(R/'fixed_baseline_comparisons.json').write_text(json.dumps(comparisons,ensure_ascii=False,indent=2)+'\n');pd.DataFrame(comparisons).to_csv(R/'fixed_baseline_comparisons.csv',index=False)
actual=json.loads((R/'official_validation_summary.json').read_text());dry=json.loads((R/'stage6_live_dryrun.json').read_text());tests=json.loads((R/'stage6_offline_tests.json').read_text());schedule=json.loads((R/'private/live_schedule.json').read_text());official=[x for x in schedule['rounds'] if x['phase']=='official'];kst=ZoneInfo('Asia/Seoul');ts=lambda x:dt.datetime.fromisoformat(x).astimezone(kst).isoformat()
lines=[f'본대회 준비 6단계 검토·실행 보고서 — {dt.datetime.now(kst).isoformat()}','',
'결론',
'기존 제출본을 보존하고 입력·계좌·운영의 오류를 수정했다. 새 예측기, PPO 추가학습 2개 seed, 실제 Camelhub LLM 후보 및 비중 반영 상한 실험을 실행했다. 새 모델/LLM이 모든 비교에서 기존 DeepAries를 능가하지는 않았다. 성능 개선 달성이라고 표시하지 않는다.',
'운영 후보는 기존 DeepAries 가중치 + 현재가 입력 보완 + 실제 수수료 후 거래 판단이다. LLM/새 예측기/재학습 가중치는 운영 후보에 아직 채택하지 않았다. 입력 수정의 수익률 우위도 입증되지 않았다.',
'본대회 실제 서버 dry-run과 격리된 production 경로 GET 점검은 통과했다. 실제 업로드 0회. 본대회 자동운영 프로세스는 아직 시작하지 않았다.',
'',
'1. 입력 수정 — 완료',
'- 위치: '+str(R/'agent/context.py'),
'- 기존 일중 수익률은 마지막 시간봉 종가를 당일 현재가처럼 참조했다. 현재는 마지막 수신 완료 분봉 종가 / 직전 거래일 일봉 종가 −1로 계산한다.',
'- 전날 시간봉은 다음날 R2 이후 당일 수익률·범위·거래량 입력으로 사용하지 않도록 마스킹한다. 마지막 완성 시간봉의 실제 나이를 전달한다.',
'- 시간봉 종료시각은 입력 as_of 이하이고 제출마감 미만이어야 한다. 일봉은 직전 거래일까지만 사용한다. 당일 종가/미래 체결가는 입력에 없다.',
'- 분봉의 숫자 OHLCV를 보존하고, 연속한 60개 분봉(마감 구간30개)이 모두 있는 경우만 시간봉을 만든다. 누락을 보간하지 않는다.',
'- 저장된 사전검증 관측13개 재검사 통과. 10/9 LLY R2~R7의 전날 봉 마스킹을 확인했다. 현재 세션 분봉이10분 이상 오래됐으면 거래 제출을 중단한다.',
'- 수정 전 파일44개 SHA256 불변 확인: '+str(R/'original_preservation_verified.json'),
'',
'2. 모델 실험 — 실행 완료, 새 모델 승격 없음',
'- 기존 구조: 30종목+현금 입력, 일봉20×6, iTransformer d_model64/n_heads4/d_ff128/e_layers1/dropout0, 128차원 종목 표현 + 종목ID +10개 메타 지표 + 종목 간4-head attention.',
'- 1·5·20거래일 보조 예측3개, 6개 일중 특성, 계좌4개 상태를 결합한다. 151→96→64 local MLP, 기간 embedding4×64, 조건부 기대수익/분산 head, pooled 기간·가치 head.',
'- 기존 μ는 통계 prior + 신경망 잔차 + 조건부 offset의 혼합이다. 현재 round_cost 추론은 기간head0을 사용한다. 하루 한 번 강제규칙은 없다. 이 head의 예측단위는1거래일이며, 정확한1시간 예측으로 부르지 않는다.',
'- 새 예측기: 47개 특성 Ridge, horizon1/7; 2021~2023 학습,2024 alpha 선택,2025 회고적 감사 후2021~2025 재학습. alpha 후보1/100/10000, 최종10000.',
'- 2025 IC: H1 약0.01091, H7 약0.02499. RankIC 약0.01757/0.03127. 이미 열어본2025 자료이므로 새 미관측 test가 아니다.',
'- 학습 라벨은 제공된 원본 시간봉 OPEN 격자이다. 대회10:30 등의 정확한 과거 분봉 체결가 학습과 일치한다고 주장하지 않는다.',
'- PPO 추가학습 seed20261013/20261014 각16 epoch 실제 완료. 기존 가중치 warm-start, risk0.5/budget1/round_cost, encoder lr1e-5/기타 lr1e-4, AdamW weight_decay0.001, PPO clip0.2, gradclip0.5. 수집한 행동 u의 logprob를 재계산한다. 새 행동을 다시 샘플링하지 않는다.',
'- 모델 가중치로 사용된 기간은2021~2025. 2026 결과는 선택·검토에 재사용했고 성능의 미관측 검증으로 부르지 않는다.',
'- 새 예측기 및 checkpoint: '+str(R/'agent/intraday_head_h1.json')+' ; '+str(R/'agent/intraday_head_h7.json'),
'- 추가학습 checkpoint: '+str(R.parents[1]/'work/deeparies_joint_v2/fits/hybrid_20261013_risk0.5_budget1_roundcost/epoch_16.pt')+' ; '+str(R.parents[1]/'work/deeparies_joint_v2/fits/hybrid_20261014_risk0.5_budget1_roundcost/epoch_16.pt'),
'',
'3. 전략·거래 판단 — 수정·검사 완료',
'- 위치: '+str(R/'agent/base_optimizer.py'),
'- long-only, 종목별 최대30%, 주식 합계≤100%, risk0.5. 남은 비중이 현금이다. 수익률을 낮추기 위한 고정 현금 비중을 새로 추가하지 않았다.',
'- SLSQP가 기대수익−위험−거래비용으로 후보 비중을 구한다. 이후 NAV_after +0.001×매수·매도 총액 = NAV_before를 수치적으로 풀어 거래 이득을 다시 계산한다.',
'- 수수료 이후 효용 개선이1e-9보다 큰 경우 TRADE, 그렇지 않으면 HOLD. 사용한 uncertainty_margin은0. 하루1회·작은 거래 금지 같은 별도 빈도/금액 규칙은 없다.',
'- 원래 실제 계좌에 제출한 비중을 재체결해 서버 계좌·수수료와 최대 약1.16e-10 USD 차이로 일치했다. 공식4개 지표의 계산식은 Decimal로 정확히 일치했다.',
'',
'4. LLM — 실제 연결·실험 완료, 프롬프트v2는 작성만 완료',
'- 키 제공자: 대회 제공 Camelhub. 주소 https://api.camel-hub.com/v1/chat/completions, 실제 모델 gemini-2.5-flash, temperature0, max_tokens3500, strict JSON schema, timeout30초.',
'- 실제 성공 호출17회: 모의기간15일 + 별도 승인된 사전검증2일. 과거 입력을 현재(10/10)에 재호출한 회고적 실험이다. 그 과거 날짜에 LLM 답변을 받았다고 표시하지 않는다.',
'- 보내는 입력: 종목을0..29 익명ID로 바꾸고 직전 일봉의5/20/60일 로그 모멘텀·20일 변동성·60일 낙폭만 전달. 팀·보유량·종목명·날짜·미래가격·뉴스 없음.',
'- 원래 연결은 LLM의 reversal 판정에 새 H7 예측기를100% 반영했다. 판정confidence는 예측 신뢰도가 아니므로 이 연결은 근거가 약하다.',
'- 같은 실제 LLM 출력으로 반영 상한25%만 바꾼 실험도 수행했다. 추가 API 호출0회. 프롬프트 변화와 혼동하지 않는다. 이 경우 거의 고정25% 혼합과 같은 결과로 LLM의 추가 가치가 확인되지 않았다.',
'- 프롬프트v1은 숫자의 정의·단위·판정기준을 더 명확히 쓸 여지가 있었다. 프롬프트v2에 정확한 로그수익 기간, 변동성 단위, 상승/하락 추세 구분, 반전 판정, evidence 검사를 명시했다. 위치: '+str(R/'LLM_개선프롬프트_v2.txt'),
'- v2 새 API 호출·성능 비교는 아직 하지 않았다. 개선 프롬프트를 썼다는 것만으로 개선된 결과라고 주장하지 않는다.',
'- 숫자의 부호 규칙만 분류하면 동일 작업을 코드로 할 수 있다. 예측력을 추가하려면 LLM이 유용할 비정형 공개 정보와 사전 가용성을 검증한 뉴스 입력을 별도 평가해야 한다. 뉴스 실험은 수행하지 않았다.',
'',
'5. 공식 사전검증 지표·동일 조건 비교 — 완료, 제한은 아래 명시',
'실제 공식 계좌 결과 (14라운드):']
for k,v in actual['metrics'].items():lines.append(f'- {k}: {v}')
lines += ['- 최종 NAV992,878.355045 USD, 현금99,402.905782 USD, 수수료916.780302 USD.',
'- 마지막 보유: NVDA1292.681595843777주, LLY253.8713978431615주, XOM1762.20249576127주.',
'- 실제 서버14개 snapshot의30종목 가격은 NAV와 대조했고 실제 거래10개 체결가격과도 일치했다.',
'- 반사실 재실행과 실제 체결 계좌는 별개다. 실제 계좌4TRADE, 비교 엔진에서 원 모델을 재판단한 결과는3TRADE로 미세한 계좌/판단 조건 차이가 있다. 실제 비중으로 다시 체결한 계좌 결과는 별도 검산했다.',
'- 사전검증 R2(10/8)의 원본 의사결정 관측은 없다. 비교하는 모든 정책에 그 라운드는 HOLD로 적용했다. 그 라운드 체결가격은 평가에 포함했다.',
'- 수익률·Sharpe·회전율에 쓰는14개 체결/기간 끝 가격 및 최종 종가는 공식 계좌 API 가격이다. 중간10/8 일봉 마감은30종목 공식패널이 없어 Twelve Data를 사용했다. 최대낙폭의 완전 동일 피드 비교에는 이 제한이 있다.',
'- Twelve Data10/8 마감으로 실제 NVDA/LLY 포트폴리오 NAV를 계산하면 공식 마감과 약0.00514 USD 차이였다. 30종목 전체 공식 종가가 일치한다는 증거는 아니다.',
'- Diffolio는2026 OHLCV로 입력을 다시 계산했지만 기존 factor/monthend+45 가정과2025년까지의 거시자료를 유지했다. 최신 거시자료를 모두 갖춘 최상의 Diffolio와 비교했다고 부르지 않는다.',
'- 모의15일은 GS9/22 R5 체결가 누락으로 그 한 라운드를 모두에게 동일하게 제외한104기간. 결측 없는11일 구간77기간도 별도로 비교했다. 두 구간은 겹치며 독립 test2개가 아니다.',
'- 가격·사전가용성의 공급자 일치는 기존 모의자료 한계로 남아 있다. 본대회 순위·자격을 확정하는 표는 아니다.',
'',
'비교표: 수익률[%] / Sharpe / 최대낙폭[%] / 평균 라운드 회전율[%] / 수수료[USD]']
for sc in ['complete_11_sessions','15_sessions_one_round_cancelled','actual_validation_dates_replay']:
 lines.append('\n'+sc)
 for x in [x for x in rows if x['scenario']==sc]:
  lines.append(f"{x['policy']:28} {x['cumulative_return']*100: .6f} / {x['sharpe_ratio']: .6f} / {x['maximum_drawdown']*100: .6f} / {x['turnover']*100: .6f} / {x['total_fees']: .4f}")
lines += ['','順位計算: 각 지표의 동률은 점유 순위 평균,4개 지표 순위의 평균이 낮을수록 좋다. 비교집단 변경 효과를 피하려고 고정 baseline5개 + 후보1개로 비교한 표도 저장했다. 부동소수점 차이에 따른 순위 민감도를 보려고1e-10 반올림 보조 순위도 저장했다. 공식 순위를 대신하지 않는다.',
'- LLM15일 수익률6.35%는 기존4.91%보다 높지만 Sharpe/낙폭/회전율3개가 나빠 평균 지표 순위는 개선되지 않았다. 마지막11일 수익률은0.10% 대 기존2.71%였다.',
'- seed14는 사전검증2일의 여러 지표를 개선했지만11일/15일 선택 자료에서 기존보다 나빠 일관된 승격 근거가 없었다.',
'- 순수H1 후보는 전부 현금으로 퇴화했으므로 본대회 후보로 거절했다.',
'- 비교 전체: '+str(R/'all_candidate_results.csv'),
'- 고정 baseline 별 평균 순위: '+str(R/'fixed_baseline_comparisons.csv'),
'',
'6. 본대회 운영 준비 — 실제 서버 dry-run 통과, 운영 시작 전',
'- official만 허용하는 운영기: '+str(R/'official_runner.py'),
'- validation/registration/final 제출 경로 차단. dry-run의 모든 mutation 차단. dry_run/production의 계좌·agent_state·제출checkpoint 분리. --check-only는 --upload와 함께 써도 GET만 허용한다.',
'- 105라운드 전체 처리 오프라인 시뮬레이션 + 슬롯/계좌/마감/복구/LLM실패/비용/입력 검사15개 통과. 모델·phase·mode가 바뀌면 기존 상태를 덮지 않는다.',
'- 매 라운드 공식 현재 계좌를 수집 완료 후 조회한다. 판단 후 계좌가 바뀌었으면 제출하지 않는다. 제출 후 SELECTED/EXECUTED/실패와 공식 계좌를 조회·저장한다.',
'- 네트워크 입력 실패는 창이 열려 있고 충분한 시간이 있을 때 재시도. 원래 제출이 불확실하면 원본 bytes/checkpoint로 복구한다. 소비된 슬롯에 새 파일을 덮어쓰지 않는다.',
'- Twelve Data 요청마다 크레딧을 먼저 저장한다. UTC 날짜별 local limit600, 요청 간격8.5초를 재시작해도 보존. 일반1일은 일봉30+분봉30×7=240credits,15일총3600(재시도 별도). 실제 계정 전체 quota를 보증하는 숫자는 아니다.',
'- 이전 거래일 일봉 및 완성 분봉의 일부 수집 성공을 캐시해 재시작에서 이어간다. 일봉은30종목이 검사를 통과한 다음 atomic publish. 분봉 캐시는 최근5분 수신자료만 재사용한다.',
'- 일반 수집 시각은1라운드 마감30분 전,나머지 마감15분 전. 월요일 최초 수집은'+ts(official[0]['deadline']).replace('22:10:00','21:40:00')+'.',
'- 실제 dry-run: '+str(R/'stage6_live_dryrun.json'),
'- 결과: NVDA30%, LLY30%, XOM15.7572563%, 현금24.2427437%. 이것은10/10 받은 금요일 마감 입력의 시험 결과다. 실제 월요일 제출을 고정한 파일은 아니다. 매번 새 입력/계좌로 재판단한다.',
'- 실제 업로드0회. official 계좌는 현금1,000,000/보유0인 상태에서 확인했다. production에는 dry-run의 준비된 decision/agent_state를 복사하지 않았다. 날짜 검사 통과한 시장입력 context만 복사했다.',
'- 백그라운드 caffeinate 분리실행 fixture 통과. 본대회 프로세스는 아직 시작하지 않았다. Terminal을 닫아도 살아있는 실행 방식이지만 Mac전원·인터넷·깨어 있는 상태는 필요하다. 화면잠금/화면꺼짐은 가능, 잠자기·덮개닫기·종료·재부팅은 실행을 중단할 수 있다.',
'',
'공식 서버에서 읽은 일정(KST)',
'- 최초 제출마감(시각 미만): '+ts(official[0]['deadline']),
'- 최초 체결: '+ts(official[0]['execution_time']),
'- 마지막 정규 마감: '+ts(official[-1]['close_time']),
'- Final materials 마감: '+ts(schedule['final_deadline']),
'',
'운영 시작 명령 — 후보 검토 후10/12 21:30KST까지 실행하도록 준비',
str(Path('/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python'))+" '"+str(R/'official_background.py')+"' start --upload",
'상태 조회(키 입력 없음):',
str(Path('/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python'))+" '"+str(R/'official_background.py')+"' status",
'운영 상세 상태:',
str(Path('/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python'))+" '"+str(R/'official_runner.py')+"' --status --upload",
'중단(기존 제출/복구 상태 보존):',
str(Path('/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python'))+" '"+str(R/'official_background.py')+"' stop",
'',
'주요 보존·결과 위치',
'- 원본 사전검증 폴더: '+str(R.parent/'DeepAries_지속개선'),
'- 현재 운영 후보 가중치(기존과 동일): '+str(R/'agent/model.pt'),
'- 프롬프트v1/호출결과: '+str(R/'agent/llm_signal.py')+' ; '+str(R/'llm_experiment')+' ; '+str(R/'validation_llm'),
'- 비공개 계좌 원본/설정/실행상태: '+str(R/'private')+' (공유자료에 포함하지 않음)',
'- 단계별 상태: '+str(R/'progress.json'),
'',
'참조한 공식 자료',
'https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/evaluation.md',
'https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/rules.md',
'https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/llm_and_external_data.md',
'https://api.camel-hub.com/en/guides/openai-sdk',
'https://support.twelvedata.com/en/articles/5615854-credits',
'',
'남은 사항',
'- 프롬프트v2의 새 API 응답 비교, 공개 뉴스의 과거 가용성 검증 및 효과 실험은 아직 하지 않았다.',
'- 새 후보의 일관된 성능 우위는 달성하지 않았다. 결과가 나쁘다는 이유로 평가 종료일·구간을 바꾸거나 나쁜 실험을 삭제하지 않았다.',
'- 실제 운영 시작 및 본대회 실제 제출은 아직 하지 않았다. Final materials도 아직 별도 준비 대상이다.']
(R/'6단계_검토실행_결과보고.txt').write_text('\n'.join(lines)+'\n')
print(json.dumps({'report':str(R/'6단계_검토실행_결과보고.txt'),'comparison_rows':len(rows),'real_uploads':0,'prompt_v2_api_tested':False},ensure_ascii=False))
