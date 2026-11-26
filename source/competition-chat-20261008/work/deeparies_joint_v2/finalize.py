from pathlib import Path
import json,hashlib,zipfile,shutil
import numpy as np,pandas as pd
R=Path.cwd();H=R/'work/deeparies_joint_v2';O=R/'outputs/DeepAries_지속개선';A=O/'agent';B=R/'outputs/ICAIF2026_모의대회'
accounts=json.loads((H/'mock/selected_deeparies_hybrid.json').read_text());ref=json.loads((B/'results.json').read_text())['accounts'];ab=json.loads((H/'ablation_selected_neural_off.json').read_text());rows=[]
for r in accounts:
 led=json.loads((O/'accounts'/r['scenario']/'selected_deeparies_hybrid/ledger.json').read_text());trade=[dict(round_id=l['round_id'],session_date=l['day'],round_number=l['round_number'],fee_usd=l['fee'],notional_usd=l['traded_notional'],cash_weight=l['agent']['cash_weight'],weights=l['agent']['weights']) for l in led if l['fee']>0];(O/f"거래기록_{r['scenario']}.json").write_text(json.dumps(trade,ensure_ascii=False,indent=2)+'\n')
 for x in [r]+[v for v in ref if v['scenario']==r['scenario'] and v['policy'] in ['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95','training_prior_risk_3']]:rows.append({k:x[k] for k in ('scenario','policy','cumulative_return','sharpe_ratio','maximum_drawdown','turnover','trade_rounds','average_stock_exposure')})
pd.DataFrame(rows).to_csv(O/'주요비교.csv',index=False)
report='''DeepAries 기반 개선 후보: 검증된 로컬 모의대회 결과

2026-09-23~10-07, 결측 없는 11거래일 77라운드가 주 평가입니다.
초기100만USD, 매수/매도 명목금액의0.1% 비용, 종목당 목표비중30% 상한,
동일한 TwelveData 정확한 체결시각 1분봉 OPEN과 날짜검증된 일봉 CLOSE를 사용했습니다.

모델                         수익률    Sharpe    최대낙폭    회전율
새 DeepAries 기반 후보         +2.7064%   5.0369     1.3054%    1.1819%
통계전략 risk3, 주식100% 허용   +2.4965%   4.2528     1.5492%    1.3643%
선택된 통계전략, 주식95% 허용   +2.4095%   4.2126     1.4189%    1.2487%
기존 Diffolio                 +0.0076%   0.5615     0.0469%    0.1774%
주식30종목+현금 동일비중 HOLD  -1.1139%  -3.3387     2.3394%    1.2556%
현금100%                      0.0000%   0.0000     0.0000%    0.0000%
회전율은 공식 kit의 라운드별 거래명목금액/NAV 평균입니다.

현금·동일비중·Diffolio·3개 통계전략·새 후보의7자 비교:
새 후보의4지표 상대순위 평균2.0, 로컬1위입니다. 두 고정 시나리오 모두1위입니다.
현금·동일비중·Diffolio·새 후보만 비교하는4자 비교는 평균순위가
현금/Diffolio/새후보 모두2.0입니다. 공식 kit의 수익률 동률처리로 새 후보가1위입니다.
원래4자 기준의 평균순위 자체가 더 낮아졌다고 주장하지 않습니다.

보조평가:2026-09-17~10-07의15거래일 중 GS9월22일13:30 체결가가 없는
1개 라운드를 모든 전략에서 함께 취소한104라운드입니다.
새 후보 수익률+4.9084%, Sharpe6.5138, 최대낙폭1.3244%, 회전율0.8741%입니다.
같은 보조평가의 기존 최고수익률은 선택된 통계전략의+3.9111%입니다.
이를 결측 없는15일105라운드 평가라고 부르지 않습니다.

구현은 DeepAries20기간 iTransformer/시간attention/공유표현을 출발점으로,
종목간attention,1·5·20일 수익률 보조예측, 수집 행동을 그대로 사용하는
공동 PPO를 학습하고, 기존 통계 사전분포와 비용 최적화를 결합한 변형입니다.
예측/backbone/공동 PPO의 학습 라벨은2021~2025까지만 사용했습니다.
통계 사전분포는 기존2021~2023 추정치를 보존했습니다.
새2026년 가격을 기울기 학습의 정답으로 넣지 않았습니다.
최종 설정은 risk0.5, neural residual gain1.25, allocation offset gain1,
주식 목표비중 총합 상한100%입니다. 현금은 비용 최적화 결과로 결정합니다.
선택된 모델은 첫 학습 seed20261010, joint PPO224번째 epoch입니다.

최종 agent는 매 라운드 비용을 반영해 비중 변경의 기대 순이익을 비교합니다.
매 라운드 실제 거래를 강제하지 않습니다. 하루1회 제한과 최소거래금액 규칙은 없습니다.
이 조건에서11일 동안5개 라운드,15일 보조평가에서3개 라운드에 거래했습니다.
학습된 보유기간 argmax를 그대로 따르는 설정보다 매라운드 재판단 설정이 나았습니다.
따라서 최종 후보의 거래간격이 PPO의 보유기간 head로 선택된다고 표현하지 않습니다.
round_cost 조건부 head는1일 예측을 사용하며, 이를1시간 예측이라고 표현하지 않습니다.

신경망 제거 대조실험(같은 risk/비용/제약/판단기회):
11일 수익률+2.3334%,15일 보조수익률+3.9196%입니다.
최종 후보의+2.7064%,+4.9084%보다 낮습니다.
예측 residual만 제거한 결과도 각각+2.2966%,+3.8936%입니다.
이 재사용 구간에서는 신경망 출력이 실제 결정과 성과에 기여했습니다.
평균 주식 노출은 아래 results 원본에 기록하며, 기존95% 전략보다 낮습니다.
수익률 향상을 예측 정확도만의 개선으로 귀속하지 않습니다.

검증:181개 판단을 패키지 코드로 재실행한 비중 차이0,
52개 일봉/메타/완성시간봉 입력 재구성 차이0,
독립 보유수량·현금·수수료 검산 및 공식/독립 지표 일치.
마감 경계, HOLD 재시작, 소비된 제출 슬롯, dry-run, 준비된 비중 재사용을
오프라인 fixture로 검증했습니다. 실제 HTTP 요청과 실제 제출은0건입니다.

해석:이2026년 구간을 반복 확인해 모델/epoch와27개 보정 설정을 선택했습니다.
다른 PPO seed와 학습 길이, 보유기간/예측 제거 시도도 함께 보존했습니다.
이는 개선을 위한 재사용 개발 모의대회이며, 새로운 미관측 테스트 성적이 아닙니다.
11일·15일 평가도 겹치는 구간이므로 독립적인 두 번의 검증이 아닙니다.
원 논문의 다른 시장/기간 성적을 직접 넘어섰다는 주장이나 실제 대회 순위 보장은 아닙니다.
주최 가격피드·공식 경매종가 일치와 당시 공급자의 실제 배포 시각은 아직 미확인입니다.
공개 DeepAries 소프트웨어의 명시적 라이선스는 확인되지 않아 패키지는 개인 로컬 연구용입니다.

파일:주요비교.csv,7자_통계전략포함_리더보드.csv,4자_리더보드.csv,
모든_신규시도_기록.csv,대조실험.csv,runtime_verification.json,
accounts/의 비중·원장·공식 지표,agent/의 동일 추론/실행 코드.
기존 Diffolio·통계모델은 원래 ICAIF2026_모의대회 폴더에 보존했고
기존모델_보존목록.json에 경로와 SHA256을 기록했습니다.
'''
(O/'결과와_검증_설명.txt').write_text(report)
runbook='''DeepAries 기반 개선 agent 실행 안내

이 패키지는 모델 비중 추론·원래 공식 client 연동·dry-run·제출 경로를 포함합니다.
실서버에 인증해서 실행하거나 실제 비중을 제출한 적은 없습니다.
모의대회의181개 결정은 이 agent와 동일합니다.
공개 소프트웨어 라이선스가 미확인인 DeepAries 일부 코드를 포함하므로 개인 로컬 연구용입니다.

1. 압축을 개인 작업 폴더에 풀고 agent 폴더로 이동합니다.
가상환경에서 requirements.txt를 설치합니다. 사용한 환경은 Python3.11,torch2.14 CPU입니다.
모델은 model.pt이며, 비밀키/조직 계정파일은 패키지에 포함되지 않습니다.

2. 매 거래일 첫 판단 전에 일봉 입력을 갱신합니다.
python refresh_context.py --context-dir context --before-session YYYY-MM-DD --remaining-credits 30
TwelveData 키를 숨김 입력하고 SEND로30개 읽기 요청을 승인합니다.
context는 평가용 미래 가격 저장소와 분리되어 있습니다.
같은 날 일봉 종가는 입력에서 제외하고, 직전 시장세션이 없으면 실행을 차단합니다.

3. 토큰은 자기 터미널의 환경변수 CODABENCH_TOKEN으로 준비합니다.
키·토큰을 채팅에 보내지 마세요. TwelveData 키는 live.py 실행 때 숨김 입력합니다.
아래 경로는 실제 본인 등록 checkpoint/credentials 파일로 바꿉니다.
기존 agent 상태 파일은 덮어쓰지 않고 새 state-dir를 사용합니다.

python live.py --phase validation --checkpoint /path/to/original-client-checkpoint.json --credentials /path/to/team-credentials.json --state-dir ./run_validation --once

기본은 dry-run입니다. 서버 일정/계좌를 읽고, 입력·모델·스키마를 검사한 뒤 비중을 계산합니다.
실제 비중 전송을 켜는 옵션은 --upload입니다.
단일 실행이면 --once, 반복 실행이면 --once를 빼고 --max-wait-seconds를 지정합니다.
주최 서버 일정에 맞춰 마감6분 전부터30종목 분봉을8.5초 간격으로 조회합니다.
하루7라운드 조회210회, 일봉 갱신30회가 필요하며 재시도/실행 횟수를 더하면 요청도 추가됩니다.
현재 source-request-budget 기본값은 프로세스당240회입니다.
모델 판단은 각 라운드에1번 저장하며 HOLD면 비중 업로드가 없습니다.
준비된 TRADE는 같은 실제 보유량에서만 재사용합니다.
원래 공식 client의 불확실한 전송 복구·마감/슬롯 재검사 경로를 사용합니다.
모델과 코드가 달라지면 기존 상태로 실행을 막고 새 state-dir를 요구합니다.

4. 추론만 오프라인 확인:
python policy.py --observation /path/to/observation.json --output ./decision.json
이 명령은 새 Agent 인스턴스1개를 생성합니다. 여러 라운드 계좌를 평가할 때는
Agent를 유지하고 실제 cash/shares를 다음 observation에 전달해야 합니다.

주의:package/kit는 주최 starter-kit client를 보존한 것으로 실제 계정의
인증·일정·비어 있지 않은 체결 계좌와 연결한 운영 검증은 별도입니다.
모의대회 성과는 재사용 개발 구간 성과이며 미래 성과를 보장하지 않습니다.
'''
(A/'RUNBOOK_KO.txt').write_text(runbook);(O/'실행안내.txt').write_text(runbook)
# No stale caches or research fixture state in the distributable runner.
for p in A.rglob('__pycache__'):shutil.rmtree(p)
for p in A.rglob('*.pyc'):p.unlink()
seal={str(p.relative_to(A)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(A.rglob('*')) if p.is_file() and p.name!='SHA256.json'};(A/'SHA256.json').write_text(json.dumps(seal,ensure_ascii=False,indent=2)+'\n')
zipfile_path=O/'DeepAries_개선_agent_로컬실행.zip'
with zipfile.ZipFile(zipfile_path,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(A.rglob('*')):
  if p.is_file():z.write(p,str(Path('agent')/p.relative_to(A)))
seal={str(p.relative_to(O)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(O.rglob('*')) if p.is_file() and p.name!='ARTIFACT_SHA256.json'};(O/'ARTIFACT_SHA256.json').write_text(json.dumps(seal,ensure_ascii=False,indent=2)+'\n')
print('FINAL_BUNDLE_READY',zipfile_path,'FILES',len(seal))
print(json.dumps([dict(scenario=x['scenario'],trade_rounds=x['trade_rounds'],exposure=x['average_stock_exposure'],total_fees=x['total_fees'],trade_days=x['trade_rounds_by_day']) for x in accounts]))
