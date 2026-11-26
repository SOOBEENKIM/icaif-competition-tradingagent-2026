"""Prepare the requested public documentation without changing inference artifacts."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'runtime/agent')]
from base_optimizer import SYMBOLS
from llm_signal import PROMPT,market_facts
from live_adapter import LiveAgent

def table(headers,rows):
    def cell(x):return str(x).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
    return '<table header-row="true" fit-page-width="true">\n'+''.join('\t<tr>\n'+''.join('\t\t<td>'+cell(c)+'</td>\n' for c in row)+'\t</tr>\n' for row in [headers]+rows)+'</table>\n'
def code(text,language='plain text'):return f'```{language}\n{text}\n```\n'
def read(name):return json.loads((ROOT/name).read_text())

def main():
    status=read('FINAL_STATUS.json');verify=read('RELEASE_VERIFICATION.json')
    assert status['status']=='QUALIFIED_READY_NOT_STARTED' and verify['status']=='PASS'
    candidate=status['candidate'];agent=LiveAgent(candidate)
    assert agent.policy.artifact_identity()==status['artifact_identity']
    probe=ROOT/'runtime/private/official/dry_run/probes/final-20261011'
    trace=json.loads((probe/'rounds/official-2026-10-12-r1/trace.json').read_text());o=trace['observation'];a=trace['answer'];d=a['detail']
    comparison=read('COMPARISON.json');primary='15_sessions_one_round_cancelled'
    chosen=[r for r in comparison['comparisons'] if r['policy']==candidate]
    results=[r for r in comparison['comparisons'] if r['scenario']==primary and r['policy'] in ['runtime_baseline','runtime_reference5680','runtime_tail100_sector0',candidate]]
    training=read('PARTIAL_GRAPH_TRAINING.json')
    blocks=[]
    blocks.append('''# 설명
<callout icon="✅" color="green_bg">
	**본대회 제출에 사용할 최신 선택 버전은 `runtime_partial_add50_conviction_reserve2`입니다.** 고정된 15거래일 모의대회에서 수익률6.020040668%, 최대낙폭1.207136994%, 평균 라운드 회전율0.922088084%를 기록했습니다. 요청한 수익률5.790% 이상·최대낙폭1.304% 이하·5.680% 후보 이하 회전율 조건을 모두 통과했습니다.
	기록 시점 <mention-date start="2026-10-11"/>: **제출용 후보 확정·dry-run·자동운영 검증 완료 / 본대회 업로드0건 / 실제 production 미시작**입니다. 아래 dry-run 비중은 시험 출력이며 본대회 첫 비중을 고정한 것이 아닙니다.
</callout>
## 1. 최신 버전의 구성과 역할
DeepAries의 시계열 표현과 joint PPO 체크포인트를 기반으로, 통계 prior·LightGBM 예측·하방 분위수 위험 조정·결측 대응 Graph 보조 예측·비용을 반영한 배분 agent를 결합했습니다. LLM은 승인된 익명 숫자의 추세 분류에 연결되어 있습니다. 최종 거래 판단은 매 라운드 새 가격과 실제 계좌를 사용하는 agent가 수행합니다.
''')
    blocks.append(table(['구성','실제로 하는 일','최종 경로'],[
        ['DeepAries / HybridJoint','20거래일 시계열을128차원 표현으로 만들고1·5·20거래일 예측 및 계좌 조건부 수익률 μ를 계산','runtime/agent/model.pt, model.py, joint_model.py, hybrid_joint.py'],
        ['통계 prior 및 적응','과거 통계 평균과 추세가 일관된 종목의 최근60개20일수익률 평균을25% 혼합; 최근126일 covariance25% 혼합','runtime/agent/prior.json, policy.py'],
        ['LightGBM 예측','66개 특징,2seed; 종목간 상대1거래일 수익률을 최대5% 신뢰도 가중 결합','lightgbm_h7.joblib, ensemble_reference.py'],
        ['하방 위험 LightGBM','종목별 다음1거래일10% 분위수 예측으로 covariance의 상대 위험 크기를 조정','lightgbm_tail_h7.joblib, candidate_policy.py'],
        ['Masked Graph 보조모델','65개 특징과 섹터를 이용한 cross-asset attention; 완전한 입력을 가진 종목만 예측에 참여','partial_graph.pt, partial_graph.py, partial_source.py'],
        ['배분 agent','예측수익·위험·실제 보유량·비용·종목 상한·결측 mask·누적 거래량으로 TRADE/HOLD 선택','candidate_policy.py, masked_allocation.py, turnover_budget.py'],
        ['LLM','Camelhub Gemini2.5Flash; 하루1회 익명 숫자 추세 분류, 검증 실패하면 같은 진리표의 결정론적 경로','runtime/agent/llm_signal.py, runtime/official_runner.py'],
        ['자동운영','공식 계좌/일정 조회→수집→판단→TRADE 자동제출/HOLD→체결 영수증→상태 저장','runtime/official_runner.py, runtime/agent/live.py']]))
    blocks.append(f'최상위 선택 파일은 `{WS}/outputs/ACTIVE_CANDIDATE.json`이고, 선택된 runtime은 `{ROOT}/runtime`입니다. `model_config.json`의 `capped_strong_90_25`는 내부 기존 구성요소의 이름입니다. 전체 최신 버전의 이름은 **{candidate}**이며 새 wrapper와 보조모델을 포함합니다. 모델 identity는 `{status["artifact_identity"]}`입니다.\n')
    blocks.append('''## 2. 전체 구조와 실제 데이터 흐름
```mermaid
flowchart TD
 A["공식 API: official 계좌와105개 라운드"] --> B["제출 창·팀·종목·실제 보유량 검사"]
 C["Twelve Data: 지난 일봉 + 완료된 분봉"] --> D["수신시각·중복·결측·OHLCV·입력 마감 검사"]
 D --> E["20일 시계열 / 10개 메타 특징 / 장중6개 특징"]
 E --> F["DeepAries Encoder + HybridJoint: 기본 μ"]
 E --> G["익명 일봉 숫자: 하루1회 LLM / 동일 규칙 fallback"]
 G --> H["추세 gate에 따른 prior 적응"]
 H --> F
 E --> I["LightGBM 상대 예측: 최대5% 신뢰도 혼합"]
 D --> J["종목별 정확30분 입력 + valid mask"]
 J --> K["Masked Graph:2seed 상대1일 예측"]
 F --> L["예측 결합 + 하방 분위수 covariance 조정"]
 I --> L
 K --> L
 B --> M["비용 기반 배분 + 초기 분산 보호 + 실제 누적 회전율 예산"]
 L --> M
 M --> N{"순효용·상한·입력·예산 통과?"}
 N -->|TRADE| O["30종목 목표 비중 decision.json 자동제출"]
 N -->|HOLD| P["기존 수량 유지 / 제출 없음"]
 O --> Q["공식 SELECTED / EXECUTED 및 실제 계좌 확인"]
 Q --> R["거래대금·NAV 영수증과 정책 상태 저장"]
 R --> B
 P --> B
```
모델 가중치를 매 라운드 재학습하지 않습니다. 매 라운드 **추론·계좌 확인·목표 비중 재계산**을 수행하고, 완료된 일봉 및 상태가 갱신될 때 prior·covariance·LLM cache를 갱신합니다. 일봉 encoder 결과는 같은 입력이면 cache를 재사용하지만 장중 입력과 계좌 조건부 배분은 다시 계산합니다.
## 3. 입력 데이터와 시점 통제
''')
    blocks.append(table(['입력','차원 / 기간','정의와 용도'],[
        ['deep_X','31×20×6','30주식+현금; 이전 종가 대비O/H/L/C 변화4개,20일 대비log-volume1개,현금표시1개. 직전20완료 거래일.'],
        ['joint_metadata','30×10','5/20/60/126일log momentum4개,종목간 상대momentum4개,20일log변동성×sqrt20,60일drawdown'],
        ['hourly_intraday','31×6','현재 확인가격/전일종가 수익률,완료봉 내수익·범위·거래량 특징,봉의 나이,라운드위치. 오래된봉을 현재봉으로 표시하지 않음'],
        ['정렬된 보조 입력','31×6 +30개valid mask','체결예정−30분을 anchor로 하는 정확30분 완료창. 첫 라운드는 직전 세션15:30~16:00ET.'],
        ['최근 일봉','최소147개 완료 거래일','126일covariance와20일수익률의최근60관측 prior 계산에 필요. 75일일봉만으로는 현재입력 재현 불가'],
        ['account state','31×4','주식/현금 현재 비중,현금 비율,관측최고NAV대비낙폭,log(NAV/100만)'],
        ['실제 수량과 현금','30개 shares +cash','매 판단 직전에 공식 official 계좌에서 조회. 시험가격으로 NAV를 계산해 결정하며 실제 체결은 주최 가격 사용']]))
    blocks.append('''분봉은 정규장 `prepost=false`, USD, America/New_York 기준으로 수집합니다. 모델 입력의 봉종료와 수신시각은 판단시각 이하, 제출 마감보다 이전이어야 합니다. 당일 종가를 당일 판단에 넣지 않습니다. 동일비중·기존 후보·신규 후보의 모의계좌에는 동일한 평가 가격과0.1% 거래비용을 적용했습니다.
정확30분 창이 한 종목에서 빠져도 모든 종목의 보조모델 입력을 버리지 않습니다. 해당 종목만 mask하고, 신규·추가매수 상한을 현재 비중 이하로 제한합니다. 결측 가격을 보간하거나 다른 시각 가격으로 대체하지 않습니다. 보유한 결측 종목의 비중 축소는 허용하되, 실제 실행에 필요한 계좌·가격 검증 실패 시에는 제출하지 않습니다.
역사적 학습 자료는 제공된2021~2025 시간봉 OHLCV를 포함합니다. 역사적 학습 체결격자는 시간봉 대용값이며 실제 대회1분 체결가와 동일하지 않습니다. 2026모의대회는 별도 Twelve Data 체결시각 OPEN과 날짜 검증 일봉종가를 사용했습니다. 주최 피드 및 공식 경매 종가와의 일치는 미확인입니다.
## 4. 모델 구조와 주요 파라미터
### 4-1. DeepAries 기반 Encoder와 HybridJoint
Encoder는20시점×6입력의 iTransformer backbone(d_model64,4head,FFN128,1layer)에서 종목별128차원 표현을 얻습니다. 30종목ID embedding(128차원),10메타특징의Linear10→128/Tanh,128차원4head 종목간 attention과LayerNorm을 추가하고3개 수익률 head를 출력합니다.
계좌 조건부 입력은147모델특징(128표현+3예측+10메타+6장중)과4계좌특징을 합친151차원입니다. local151→96→64/Tanh,4개 interval의64차원 embedding,global pooling64+3→64,4개 duration logits 및value 출력이 있습니다. 1/5/20기간별 reliability와 learned offset이 조건부 μ에 반영됩니다.
보유기간 후보는1/7/35/140라운드이나 **확정 production은 `round_cost`**입니다. 가장 큰 duration을 골라 고정 보유하지 않으며,1거래일 head를 이용해 매 라운드 다시 판단합니다. 이는 시간당 수익률 예측 head라고 주장하지 않습니다. 학습된 duration head는 체크포인트에 보존되어 있습니다.
''')
    blocks.append(table(['항목','실제 값'],[
        ['신경망 파라미터','HybridJoint 전체191,746개'],['신경망 source','hybrid_20261010_risk1/epoch_224.pt; PPO학습risk1.0, production배분risk0.5'],
        ['일반 배분','budget0.949,종목상한0.30,risk0.5,residual_gain0.75,offset_gain1.0'],
        ['prior 적응','추세 gate 통과 종목 blend0.25;60개20거래일log수익률 평균'],['covariance 적응','기존covariance75% +최근126일LedoitWolf25%'],
        ['초기 불확실성 모드','원제안주식질량≥0.9이며다른보정제안≤원제안×2/3이면활성;budget0.9,종목상한0.25'],
        ['초기 불확실성의 첫 일봉창','residual_gain1.125;이후0.75,상태재시작복구'],['이번 신경망 변경','기존model.pt 가중치는 변경하지 않고 보조모델과agent를 보완']]))
    blocks.append('''### 4-2. LightGBM 예측과 하방 위험
예측 expert는66특징(장중6+메타10+시장상대/평균특징+1/5/20일요약+비율+종목ID)을 사용합니다.2seed(20261010,20261011),160trees,lr0.03,num_leaves7,reg_lambda1000,min_child_samples200이 선택되었습니다. 상대1거래일log수익률을 학습하며2024 calibration beta0.107692916을 적용합니다.2seed 불일치와2024예측크기 보정으로 종목별 가중치를 낮춥니다. **5%는 최대 결합계수이지 전체 포트폴리오를5%만 투자한다는 뜻이 아닙니다.**
하방 expert는 같은 시각의 다음1거래일 절대log수익률10% 분위수를 예측합니다.2seed,160trees,lr0.03,num_leaves7,reg_lambda1000,quantile objective0.1입니다. 예측하방크기/현재표준편차 비율을 정규화하고0.5~2범위로 제한하여covariance의 종목별 상대 위험을 조정합니다. 평균 위험 크기를 무조건 늘려 현금을 강제하지 않습니다. 별도465종목쌍 joint-downside 모델도 실험했지만 이번 확정 설정의 활성 경로는 개별 tail 조정입니다.
### 4-3. 신규 Masked Graph 모델
66특징에서 개별종목ID를 제외한65특징과6섹터×4차원embedding을 사용합니다. 입력69→32,2attention blocks,각4heads×8차원,FFN32→64→32/GELU/dropout0.1,LayerNorm,출력2개(1/5거래일)입니다. valid 종목만attention key로 쓰고, invalid 출력은0으로 제거하며 valid 평균을 빼 상대 예측으로 만듭니다. 모델별19,418파라미터×2seed입니다.
최종 사용 head는1거래일입니다. 두 seed 평균 상대예측을2024보정 후 단순수익률로 변환해 기본 μ에 additive 결합합니다. 최대계수0.5에 seed noise·2024 confidence scale의 감쇠가 적용되므로 각 종목 실제계수는0.5보다 작을 수 있습니다. 보조예측으로 전체 시장 방향 평균을 바꾸지 않도록 기존 μ 평균을 복원합니다.
''')
    blocks.append(code(json.dumps(agent.policy.settings,ensure_ascii=False,indent=2),'json'))
    blocks.append('''## 5. 학습·선택·평가의 순서
### 5-1. 보존한 DeepAries 신경망
2021~2025 학습 자료,2026 gradient label 없음. Encoder는40epochs,seed20261010,AdamWlr0.0001/wd0.001,batch48,gradclip1로1/5/20기간open log수익률÷sqrt(h)를 사전학습했습니다. SmoothL1+0.05종목간상관loss+0.001prior잔차규제를 사용했습니다.
Joint PPO는 수집 당시 **저장한 duration·수익률 샘플·old log probability**로ratio를 계산합니다. 할인0.999^기간,GAE0.95^(기간/7),ratio clip0.8~1.2,epoch당2번update,batch48,encoderlr0.00001,기타headlr0.0001,wd0.001,gradclip0.5입니다. loss는PPO+0.2value SmoothL1+0.2forecast SmoothL1−0.003duration entropy이며학습 모드에 따라duration entropy를 제외합니다. 기존 hybrid epoch224를 보존했습니다.
### 5-2. 이번 보조모델
LightGBM·tail·Graph는2021~2023 train →2024설정선택/보정→2021~2024재학습/2025회고적audit→2021~2025최종재학습 순서입니다. label 종료일 기준으로 경계를 잘라 학습/선택 label이 다음 구간으로 넘어가지 않게 했습니다.
Graph 정규화 평균·표준편차는2021~2023에서만 계산하고std하한0.0001,clip±8을 고정했습니다. AdamWlr0.0005,wd0.01,batch64,gradclip1,masked SmoothL1(beta0.5)+0.05negativePearsonIC를 사용합니다. 종목별15%독립random mask,25%batch는전체valid입니다. epoch8/16/32를2024에서 비교해16을 선택했습니다. 최종 label 종료일2025-12-31,2026 gradient label 없음입니다.
''')
    blocks.append(table(['보조모델 평가','1거래일','5거래일'],[
        ['Graph2024선택RankIC','0.023805034','0.036330076'],['Graph2025회고적RankIC','−0.015650348','−0.039108965'],['Graph2024calibration beta','0.060225569','0.076071456'],['Graph2025RMSE','0.018720171','0.042392567']]))
    blocks.append('''Graph의2025 RankIC는 음수입니다. 독립적인 미래 예측 우위가 입증됐다고 해석하지 않습니다. 전체2026모의계좌의 결측 대응·배분 결합에서 개선이 나온 것이며, 이미 본2026성과로 후보를 반복 선택했습니다. “처음 보는2026 test를 통과했다”거나 “본대회에서 반드시 더 잘된다”고 쓰지 않습니다.
이번 추가 비교는59설정(3참조+56신규)×4기간=236개 결과입니다. 최종 목표를 모두 통과한reserve0/1/2 중 reserve2가 더 높은수익·더 낮은낙폭·더 낮은회전율 및 더 큰quote여유를 보여 선택했습니다. 이전96설정 라운드 및 실패한 학습 사본은 보관했으며현재검증 결과에 섞지 않았습니다.
## 6. 전략과 agent: 무엇이 매수·매도·HOLD를 결정하는가
“NVDA가 오르면 무조건 산다”와 같은 종목별 규칙이 없습니다. 비용 후 예상 순효용과 covariance 위험을 비교해 현재 보유량보다 유리한 목표 비중을 찾습니다. 핵심 비교는 거래 후 비용 차감 NAV×(1+μ·w−0.5×risk×wᵀΣw)와 현재 비중 유지 가치입니다. 종목30%상한·주식예산·결측제약·불확실성 margin을 함께 적용합니다. gain이 충분히 양수인 제안만TRADE,그 외HOLD입니다.
HOLD는 기존 **수량**을 유지하는 것이며 비중은 가격 변동으로 달라질 수 있습니다. 하루1번판단이나작은거래일괄HOLD 규칙은 없습니다. 매 라운드 다시 계산하되수수료 때문에순효용이음수이면거래하지 않습니다.
초기 분산 보호는 첫현금계좌에서 약한 보조모델이 baseline의양수분산종목을삭제하기만하고 새종목으로대체하지 않을 때 baseline초기배분을유지합니다. 이때baseline주식질량이실제종목상한의2배를넘으면portfolio별신뢰보호를지속합니다. 기존startup불확실성도 유지합니다. 이 상태는 checkpoint에저장됩니다. 날짜나NVDA·LLY이름을트리거로쓰지 않습니다.
누적 회전율은 실제 완료된체결영수증의 traded_notional/nav_before 합입니다. 고정예산0.9598166688860863은105공식기간×5.680%후보평균회전율×0.99에서 정의했고미래누락라운드수를사용하지않습니다. 제안거래는남은예산과2%quote reserve 안에서 조절하고비용후효용을재검사합니다. 이는예측가와실제체결가차이가남는제약이며미래MDD1.304%를수학적으로보장하지않습니다.
## 7. LLM: 실제 연결, 프롬프트, 입력·출력과 영향
**제공자Camelhub / API `https://api.camel-hub.com/v1/chat/completions` / model `gemini-2.5-flash` / temperature0 / max_tokens3500 / timeout30초 / strict JSON schema**입니다. 코드기본인자의OpenAI 모델명으로 production을실행하지않으며runner가승인된Camelhub설정만허용합니다.
이최신본은매라운드뉴스LLM후보가아닙니다. 하루1회 익명30종목의완료된일봉숫자(m5,m20,m60,vol20,drawdown60,sign_pattern)를보내고결과를그날cache합니다. 계좌·수량·팀정보·날짜·종목명·미래가격·뉴스는보내지않습니다. 첫호출기회에서마감90초이상남아야하고최대15거래일호출이며실패한불명확호출은재시도하지않습니다.
응답은asset_id별regime,confidence,evidence_ids입니다. 30ID정확성·근거ID·진리표·입력hash·prompt hash·시점검사를통과해야사용합니다. PPP/NNN은stable_trend/high, NPP/PNN은reversal/high, 그외혼합은unclear/medium, Z포함은unclear/low입니다. NNN도음의추세일뿐매수지시가아닙니다.
production에서stable_trend/high는최근prior25%혼합gate를켭니다. 다른분류는gate를끄며LLM이종목비중을직접고르지않습니다. 결정론적fallback도같은진리표이고다른판단은거부하므로LLM독립수익증거는없습니다. 이번6.020%평가와3회dry-run은fallback조건,새LLM호출0회였습니다. 기존연결을유지했다고해서LLM이6.020%를만들었다고해석하지않습니다.
<details>
<summary>실제 사용 프롬프트 전문</summary>
''')
    blocks.append('\n'.join('\t'+line for line in code(PROMPT).splitlines())+'\n</details>\n')
    facts=market_facts(o);sample=facts[1];pattern=sample['facts']['a1_sign_pattern'];regime={'PPP':'stable_trend','NNN':'stable_trend','NPP':'reversal','PNN':'reversal'}.get(pattern,'unclear');confidence='low' if 'Z' in pattern else 'high' if regime!='unclear' else 'medium'
    blocks.append('次는이번dry-run일봉에서생성한익명입력예시와동일진리표기대출력입니다. **LLM실제응답을기록한것이아닙니다.**\n'.replace('次는','다음은'))
    blocks.append(code(json.dumps(dict(input_example=sample,expected_rule_output=dict(asset_id=1,regime=regime,confidence=confidence,evidence_ids=['a1_sign_pattern','a1_m5','a1_m20','a1_m60'])),indent=2),'json'))
    blocks.append('''## 8. 최신본 실제 dry-run: 단계별 출력
아래는3번째실제read-only시험 `final-20261011`에서기록한출력입니다. 서버의공식계좌·일정을조회하고실제가격GET을수행했지만,결정POST와LLM호출은하지않았습니다. 휴장일시험이므로직전10/9완료입력으로10/12-r1을시험했습니다. 본대회시작시점에는새로수집·재판단합니다.
''')
    blocks.append(table(['단계','확인된 출력'],[
        ['대상','official-2026-10-12-r1; phase official; 마감2026-10-12 22:10KST'],
        ['계좌','cash1,000,000USD,보유종목0,NAV1,000,000;추론전/후계좌검사'],
        ['수집/시점',f'as_of {o["as_of"]};직전완료일봉2026-10-09;30종목수신시각≤판단시각'],
        ['입력출력','deep_X31×20×6,joint_metadata30×10,hourly_intraday31×6,recent_daily_returns126×30'],
        ['partial입력','valid30/30;결측사유없음;가격대체0'],
        ['LLM','deterministic_fallback / read_only_LLM_request_disabled / 호출0'],
        ['startup상태','uncertain=false;baseline주식제안0.9,consensus0.933232640452'],
        ['신경망 reliability',d['neural_residual_strength']],['LightGBM状态','ensemble_alpha0.05,robust_rejected=false'],
        ['Graph','risk_graph_label_sessions1;상대head0,종목ID없음,2025-12-31까지학습'],
        ['회전율예산',f"already_executed0,allowed{d['risk_turnover_budget_detail']['allowed']:.12f},estimated_gross{d['risk_turnover_budget_detail']['estimated_gross']:.12f}"],
        ['비용과순효용',f"estimated_fee_fraction{d['estimated_fee_fraction']:.12f};net_utility_gain{d['net_utility_gain']:.12f};종목상한0.3,주식상한0.949"],
        ['최종판단','TRADE;MSFT30%,NVDA30%,XOM30%,현금10%'],
        ['로컬검증','DRY_RUN_TARGET_VALIDATED;공식kit비중형식검증통과;업로드0'],
        ['실제체결','아직없음;이출력은선택/체결영수증이아님']]))
    blocks.append('### 8-1. 30종목의 입력가격·예측단계·목표비중\n가격은시험당시known가격이며주최체결가가아닙니다. base μ는LightGBM결합전,tree는보정된상대단순수익예측,Graph는상대log예측,final μ는최종배분위험판단의수익률입니다. μ는보장된실현수익이아닙니다.\n')
    rows=[]
    for i,s in enumerate(SYMBOLS):rows.append([s,f"{o['known_prices'][i]:.5f}",f"{d['ensemble_baseline_predictions'][i]*100:.6f}",f"{d['ensemble_tree_predictions'][i]*100:.6f}",f"{d['risk_graph_relative_daily_log_prediction'][i]*100:.6f}",f"{d['risk_graph_blend'][i]:.6f}",f"{d['risk_prediction'][i]*100:.6f}",f"{a['weights'][s]*100:.4f}%"])
    blocks.append(table(['종목','known가격 USD','base μ %','tree상대 %','Graph상대log %','Graph계수','final μ %','목표비중'],rows))
    blocks.append('### 8-2. 제출 형식과 실제 주수의 차이\n실제decision.json은submission_type,team_id,team_token,phase,round_id,30종목weights를포함합니다. 현금은1−주식비중합이며cash_weight는agent/trace출력입니다. 아래보안필드는값을가렸고실제로업로드한파일이아닙니다. 목표비중을제출하면주최측이체결가와수수료로실제주수를계산하므로dry-run에서확정주수를말하지않습니다.\n')
    blocks.append(code(json.dumps(dict(submission_type='decision',team_id='[로컬 인증값 비공개]',team_token='[로컬 인증값 비공개]',phase='official',round_id='official-2026-10-12-r1',weights=a['weights']),ensure_ascii=False,indent=2),'json'))
    blocks.append('## 9. 동일 조건 모의대회 결과와 기존 후보 비교\n### 9-1. 주 비교:2026-09-17~10-07,15거래일\n초기현금100만USD·주식30종목·현금·매수와매도거래대금0.1%비용·동일가격·일정입니다. GS09/22 13:30ET의정확체결가1개가없어그라운드는모든후보에서공통취소했습니다. **104공통기간의부분확보연구이며무결측105라운드공식재현은아닙니다.**\n')
    labels={'runtime_baseline':'기존생산기준4.996%','runtime_reference5680':'보존5.680%','runtime_tail100_sector0':'보존5.790%',candidate:'최신확정6.020%'}
    blocks.append(table(['후보','수익률','최대낙폭','평균기간회전율','Sharpe','평균주식노출','거래라운드'],[[labels[r['policy']],f"{r['cumulative_return']*100:.9f}%",f"{r['maximum_drawdown']*100:.9f}%",f"{r['turnover']*100:.12f}%",f"{r['sharpe_ratio']:.6f}",f"{r['average_stock_exposure']*100:.6f}%",r['trade_rounds']] for r in results]))
    blocks.append('회전율은각기간의traded_notional/nav_before의평균입니다. 누적거래비율과혼동하지않습니다. 확정본비용965.518620USD. 평균주식노출은5.790후보80.299032%에서85.538940%로늘었으므로일괄현금증대로낙폭을낮춘결과는아닙니다.\n### 9-2. 부분기간과validation replay\n')
    blocks.append(table(['기간','수익률','최대낙폭','평균기간회전율','Sharpe','기존생산기준4지표조건'],[[r['scenario'],f"{r['cumulative_return']*100:.9f}%",f"{r['maximum_drawdown']*100:.9f}%",f"{r['turnover']*100:.9f}%",f"{r['sharpe_ratio']:.6f}",'통과'] for r in chosen if r['scenario']!=primary]))
    blocks.append('''cold11(9/23시작현금계좌)은기존생산버전과같은3.551136%이며5.790/5.680후보의cold11수익률3.7324%보다는낮습니다. 따라서모든후보의모든기간에서우월하다고표시하지않습니다. carried11은9/17부터운영한계좌를9/23부터계속보유한부분구간입니다. validation14(10/8~9)는새후보를같은날가격에서돌린반사실적replay이며당시공식제출계좌의실제수익률이아닙니다.
### 9-3. 낙폭의 거래별 원인
기존5.790후보의최대낙폭은9/22 15:30UTC→9/24 13:30UTC에서1.577395%였습니다. 총손실16,133.73USD 중NVDA−9,047.75,LLY−5,973.77,MSFT−803.39,수수료308.82입니다. NVDA·LLY동반하락기여가가장컸습니다.
새후보는같은창하락이0.877926%로줄었고,실제최대낙폭창은9/30 15:30UTC→20:00UTC로바뀌어1.207137%였습니다. 이창손실12,597.75USD 중LLY−5,689.16,MSFT−3,486.63,NVDA−2,691.06,XOM−730.90,수수료0입니다. 위험을없앴다는뜻은아니며고정평가에서손실집중도가줄었습니다.
''')
    ledger=read(f'experiments/{primary}/{candidate}/ledger.json')
    blocks.append(table(['모의거래라운드','목표주식비중','현금','비용USD'],[[x['round_id'],', '.join(f'{s} {w*100:.4f}%' for s,w in x['weights'].items() if w>1e-9),f"{(1-sum(x['weights'].values()))*100:.4f}%",f"{x['fee']:.6f}"] for x in ledger if x['action']=='TRADE']))
    blocks.append('以上모의거래は実제본대회주문ではありません.\n'.replace('以上모의거래は実제본대회주문ではありません.','위 표의 모의거래는 실제 본대회 주문이 아닙니다.'))
    blocks.append('''## 10. 검증 완료 범위와 현재 운영 상태
''')
    blocks.append(table(['검증','확인결과'],[
        ['독립계좌검산','236metrics,177ledgers,16,048기간;공식kit와독립numpy의return/MDD/TO/SR오차1e−9미만'],
        ['가격/비용/상한','모든후보동일일정·평가가격·0.001매수매도거래비용,비음수현금/수량,목표종목30%상한'],
        ['보존','생산57개,5.680참조440개,5.790동결72개,이전라운드1,994개파일해시일치'],
        ['live경로일치','181saved decisions,최대weight차0;live생성자는replay평가archive를읽지않음'],
        ['복구','8checkpoint restores,11충돌영수증거부,중복영수증idempotent'],
        ['운영offline','17tests통과;105공식창·마감배타성·phase격리·동일원본재개·계좌·최종체결/CLOSE확인'],
        ['입력검증','5tests통과;중복/결측/잘못된OHLCV거부,mask로예측제어'],
        ['실서버read-only','3dry-runs,실제분봉GET총90,실제계좌/일정검사,각30정확입력창,제출0/LLM0'],
        ['최종release','71inference파일·6검증자료해시일치,자격없는후보업로드gate거부,선택pointer반영'],
        ['현재production','NOT_STARTED,본대회업로드0,새LLM호출0;미래실제체결검증은아직없음']]))
    blocks.append('''## 11. 본대회 자동운영과10/12 실행 순서
자동운영은`official`계좌·일정만사용하고validation기록과분리합니다. 첫수집은마감30분전,나머지는15분전에시작합니다. 계좌를추론전/후확인하고이전라운드체결이아직미확정이면새라운드결정을기다립니다. 실제수신이불명확한POST는새결정을중복제출하지않고원본client checkpoint를보존합니다.
TRADE는runner가자동제출하므로매라운드decision.json을수동업로드할필요없습니다. HOLD는수량유지,POST없음입니다. 이전validation파일을삭제해본대회비중을선택하는구조가아니라phase+round_id별로처리합니다.
''')
    py='/Users/soobeenkim/Projects/ICAIF2026/.venv-generative-v4/bin/python';runner=f'{ROOT}/runtime/official_runner.py'
    for title,args in [('한국시간10/12 20:30 — 서버·일정·계좌 검사','--check-only --no-llm-request'),('21:00 — 당일 새 입력 dry-run,제출/LLM호출 없음','--once --prepare-now --no-llm-request --probe-id prelaunch-20261012 --remaining-credits 600'),('21:15 — 실제 자동운영 시작','--upload --remaining-credits 600')]:
        blocks.append(f'### {title}\n'+code(('/usr/bin/caffeinate -i ' if args.startswith('--upload') else '')+f"{py} '{runner}' {args}",'bash'))
    blocks.append('''첫수집21:40KST,첫마감22:10이전,첫체결예정22:30입니다. 첫부터105라운드를대상으로운영하고마지막체결영수증과공식마지막CLOSE평가까지확인한뒤`OFFICIAL_FINISHED_EXECUTIONS_AND_CLOSE_CONFIRMED`로종료합니다. 지금은미시작입니다.
로컬Mac실행이므로터미널종료/Ctrl+C/컴퓨터잠자기·종료/인터넷단절은운영에영향을줍니다. 창최소화가능,충전·인터넷·덮개열림유지. `caffeinate -i`는유휴잠자기방지이며명시적잠자기나덮개닫기를막는보장은없습니다. 낮에꺼도프로세스가자동재시작되는것은아니므로저녁첫수집전에같은명령으로재시작해야합니다.
Twelve Data 로컬제한600/UTC일,요청간격8.5초입니다. 무료일일800/분당8quota와다른프로그램사용량을함께고려합니다. remaining-credits600은계정잔여크레딧을조회한값이아니라로컬상한입니다. LLM최대15거래일하루1회는승인범위를지킵니다.
상태조회는별도터미널에서아래명령으로가능하며업로드하지않습니다.
''')
    blocks.append(code(f"{py} '{runner}' --status --upload",'bash'))
    blocks.append('## 12. 파일 저장 위치와 재현 근거\n모든경로는Mac로컬경로입니다. 노션에모델바이너리나비공개token을업로드한것은아니며,파일은아래경로에보존되어있습니다.\n')
    paths=[('전체확정폴더',str(ROOT)),('실행runner',runner),('최신신경망및설정',f'{ROOT}/runtime/agent/model.pt / model_config.json'),('신경망source',str(WS/'work/deeparies_joint_v2/fits/hybrid_20261010_risk1/epoch_224.pt')),('신규maskedGraph',f'{ROOT}/partial_graph.pt'),('기존LightGBM /tail',f'{ROOT}/lightgbm_h7.joblib / lightgbm_tail_h7.joblib'),('입력/배분agent',f'{ROOT}/partial_source.py / live_adapter.py / candidate_policy.py'),('LLM코드',f'{ROOT}/runtime/agent/llm_signal.py'),('Graph학습사양',f'{ROOT}/PARTIAL_GRAPH_TRAINING.json'),('입력context',f'{ROOT}/runtime/agent/context'),('이번dry-runtrace',str(probe/'rounds/official-2026-10-12-r1/trace.json')),('本대회운영상태',f'{ROOT}/runtime/private/official/production'),('比較표',f'{ROOT}/COMPARISON.csv / COMPARISON.json'),('모의각라운드trace와ledger',f'{ROOT}/experiments/15_sessions_one_round_cancelled/{candidate}'),('낙폭거래분해',f'{ROOT}/DRAWDOWN_ATTRIBUTION.json / TRADE_ATTRIBUTION.csv'),('전체검증',f'{ROOT}/EXPERIMENT_VERIFICATION.json / LIVE_ADAPTER_VERIFICATION.json / SERVER_DRY_RUN_VERIFICATION.json / RELEASE_VERIFICATION.json'),('배치인증과파일목록',f'{ROOT}/DEPLOYMENT_CERTIFICATE.json / RELEASE_MANIFEST.json'),('최종상태/선택',f'{ROOT}/FINAL_STATUS.json / {WS}/outputs/ACTIVE_CANDIDATE.json'),('실행안내/보고서',f'{ROOT}/RUNBOOK_KO.txt / IMPROVEMENT_REPORT_KO.txt'),('5.790원본',read('PRESERVATION_5790.json')['original_path']),('5.790동결사본',read('PRESERVATION_5790.json')['frozen_path']),('5.680원본',read('PRESERVATION_5680.json')['path']),('이전선택pointer',f'{ROOT}/PREVIOUS_ACTIVE_CANDIDATE.json')]
    blocks.append(table(['자료','절대경로'],paths))
    blocks.append(f'''### 동일성 및 해석 범위
inference파일71개를묶은SHA-256 identity:
{code(status['artifact_identity'])}
인증은파일해시와로컬검증완료기록이며주최측제출승인서가아닙니다. 코드/모델이달라지면upload gate가막습니다. 추론파일을바꾸지않고설명문서만작성했습니다.
이미본2026구간을반복선택했으므로체리피킹·선택과적합가능성은남습니다. 미래평가가격을agent입력이나gradient학습에넣지않은것과,검증구간재사용으로선택한것을구분합니다. 과거입력의실제당시배포시각,주최가격피드일치,공식경매종가일치는미확인입니다. Basic미국가격feed는전체시장거래량의일부이므로공식feed와입력거래량차이가남습니다.
이페이지는최신**제출예정본**의확정사양입니다. 10/12자동운영을실행한뒤접수·선택·체결영수증과공식계좌결과를별도로기록해야합니다.
참고: [대회공식홈페이지](https://hackathon2.deepintomlf.ai/competitions/99/) · [공식규칙](https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/rules.md) · [DeepAries논문](https://arxiv.org/abs/2510.14985) · [TwelveData가격feed](https://support.twelvedata.com/en/articles/9935903-us-equities-market-data).
과거기록: <mention-page url="https://app.notion.com/p/3f373946edee80bf8e73e7102ef44d9f"/> · <mention-page url="https://app.notion.com/p/3f573946edee800785b7ffb10c1f30e4"/>.
''')
    text='\n'.join(blocks).replace('LightGBM状态','LightGBM 상태').replace('本대회','본대회').replace('比較표','비교표')
    assert agent.policy.artifact_identity()==status['artifact_identity']
    (ROOT/'NOTION_LATEST_RELEASE_CONTENT.txt').write_text(text)
    print(json.dumps(dict(status='DOCUMENT_PREPARED',characters=len(text),tables=text.count('<table '),model_identity_unchanged=True,no_credentials_in_document=True,official_uploads=0)))

if __name__=='__main__':main()
