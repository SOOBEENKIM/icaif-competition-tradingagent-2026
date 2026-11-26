"""Improve prose readability in the prepared documentation only."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
REPLACEMENTS={
'계좌 조건부 입력은':'계좌 조건부 입력은 147개 모델 특징(128차원 표현+3개 예측+10개 메타 특징+6개 장중 특징)과 4개 계좌 특징을 합친 151차원입니다. local network는 151→96→64/Tanh, interval embedding은 4개×64차원, global pooling은 64+3→64입니다. 4개의 duration logits와 value를 출력하고, 기간별 reliability와 학습된 offset을 조건부 수익률 μ에 반영합니다.',
'보유기간 후보는':'보유기간 후보는 1·7·35·140라운드이지만 확정 production 모드는 **`round_cost`**입니다. duration argmax를 골라 그 기간 동안 고정 보유하지 않고, 1거래일 head로 매 라운드 다시 판단합니다. 시간당 수익률을 직접 예측하는 head라고 주장하지 않습니다. 학습된 duration head는 체크포인트에 보존되어 있습니다.',
'예측 expert는':'예측 expert는 66개 특징을 사용합니다. 장중·메타·시장 상대/평균 특징, 1·5·20일 일봉 요약, 비율 및 종목 ID를 포함합니다. 두 seed(20261010, 20261011), 160개 trees, learning rate 0.03, num_leaves 7, reg_lambda 1000, min_child_samples 200이 선택되었습니다. 종목 간 상대 1거래일 log 수익률을 학습하고, 2024 calibration beta 0.107692916을 적용합니다. 두 seed의 불일치와 2024 예측 크기로 종목별 가중치를 감쇠합니다. **5%는 최대 예측 결합계수이며, 주식에 5%만 투자한다는 뜻이 아닙니다.**',
'하방 expert는':'하방 expert는 같은 시각의 다음 1거래일 절대 log 수익률의 10% 분위수를 예측합니다. 두 seed, 160개 trees, learning rate 0.03, num_leaves 7, reg_lambda 1000, quantile objective 0.1을 사용합니다. 예측 하방 크기와 현재 표준편차의 비율을 정규화하고 0.5~2 범위로 제한해 covariance의 종목별 상대 위험을 조정합니다. 평균 위험 크기를 무조건 늘려 현금을 강제하지 않습니다. 465개 종목쌍의 joint-downside 모델도 실험했지만 이번 확정 설정의 활성 경로는 개별 tail 조정입니다.',
'66특징에서':'66개 특징에서 개별 종목 ID를 제외한 65개 특징과 6섹터×4차원 embedding을 사용합니다. 입력 69→32, attention block 2개, 각 4heads×8차원, FFN 32→64→32/GELU/dropout 0.1, LayerNorm, 출력 2개(1·5거래일)입니다. valid 종목만 attention key로 사용하고, invalid 출력은 0으로 제거합니다. valid 종목의 평균을 빼 상대 예측을 만듭니다. 파라미터는 모델별 19,418개이며 두 seed를 사용합니다.',
'최종 사용 head는':'최종 사용 head는 1거래일입니다. 두 seed의 평균 상대 예측을 2024 보정 후 단순 수익률로 변환해 기본 μ에 additive 결합합니다. 최대계수 0.5에 seed noise와 2024 confidence scale을 이용한 감쇠를 적용하므로 종목별 실제계수는 더 작을 수 있습니다. 보조 예측이 시장 전체의 방향 평균을 바꾸지 않도록 기존 μ 평균을 복원합니다.',
'2021~2025 학습 자료,':'기존 신경망은 2021~2025 자료를 사용했으며 2026 gradient label은 없습니다. Encoder는 40 epochs, seed 20261010, AdamW learning rate 0.0001, weight decay 0.001, batch 48, gradient clip 1로 학습했습니다. label은 1·5·20기간 open log 수익률÷sqrt(h)입니다. SmoothL1, 0.05 종목 간 상관 loss, 0.001 prior 잔차 규제를 사용했습니다.',
'Joint PPO는 수집 당시':'Joint PPO는 수집 당시에 **저장한 duration·수익률 샘플·old log probability**로 확률비를 계산합니다. 할인계수는 0.999^기간, GAE는 0.95^(기간/7), ratio clip은 0.8~1.2입니다. epoch당 두 번 update하며 batch 48, encoder learning rate 0.00001, 기타 head learning rate 0.0001, weight decay 0.001, gradient clip 0.5입니다. loss는 PPO+0.2 value SmoothL1+0.2 forecast SmoothL1−0.003 duration entropy이며 학습 모드에 따라 duration entropy를 제외합니다. 현재 사용 가중치는 기존 hybrid epoch 224입니다.',
'LightGBM·tail·Graph는':'LightGBM·tail·Graph는 2021~2023 학습 → 2024 설정 선택/보정 → 2021~2024 재학습 후 2025 회고적 audit → 2021~2025 최종 재학습 순서입니다. label 종료일 기준으로 경계를 잘라 학습·선택 label이 다음 구간으로 넘어가지 않게 했습니다.',
'Graph 정규화 평균':'Graph의 정규화 평균·표준편차는 2021~2023에서만 계산합니다. 표준편차 하한 0.0001, clip ±8을 고정했습니다. AdamW learning rate 0.0005, weight decay 0.01, batch 64, gradient clip 1, masked SmoothL1(beta 0.5)+0.05 negative Pearson IC를 사용합니다. 종목별 15%의 독립적인 random mask를 적용하며, 25%의 batch는 전체 종목을 valid로 유지합니다. epoch 8·16·32를 2024에서 비교해 16을 선택했습니다. 최종 label 종료일은 2025-12-31이며 2026 gradient label은 없습니다.',
'Graph의2025 RankIC는':'Graph의 2025 RankIC는 음수입니다. 독립적인 미래 예측 우위가 입증됐다고 해석하지 않습니다. 2026 모의계좌에서 결측 대응과 배분 결합으로 개선이 나왔으며, 이미 본 2026 성과로 후보를 반복 선택했습니다. 새로운 미관측 test를 통과했다거나 본대회에서 반드시 더 잘된다고 표현하지 않습니다.',
'이번 추가 비교는':'이번 추가 비교는 59개 설정(참조 3개+신규 56개)×4기간으로 총 236개 결과입니다. 목표를 통과한 reserve 0·1·2 중 reserve 2가 더 높은 수익률, 더 낮은 낙폭·회전율, 더 큰 quote 여유를 보여 선택했습니다. 이전 96개 설정의 실험과 폐기한 학습 사본도 보관했지만 현재 유효 비교 결과에 섞지 않았습니다.',
'“NVDA가 오르면':'“NVDA가 오르면 무조건 산다”와 같은 종목별 규칙은 없습니다. 비용 후 예상 순효용과 covariance 위험을 비교해 현재 보유량보다 유리한 목표 비중을 찾습니다. 핵심 비교는 거래 후 비용을 차감한 NAV×(1+μ·w−0.5×risk×wᵀΣw)와 현재 비중을 유지하는 가치입니다. 종목별 상한·주식 예산·결측 제약·불확실성 margin을 함께 적용합니다. 순효용 증가가 양수인 제안만 TRADE, 그 외에는 HOLD입니다.',
'HOLD는 기존':'HOLD는 기존 **수량**을 유지합니다. 가격이 변하면 비중은 달라질 수 있습니다. 하루 한 번만 판단하거나 작은 거래를 일괄 HOLD하는 규칙은 없습니다. 매 라운드 다시 계산하지만 수수료를 반영한 예상 순효용이 음수이면 거래하지 않습니다.',
'초기 분산 보호는':'초기 분산 보호는 첫 현금 계좌에서 약한 보조모델이 baseline의 분산 종목을 삭제하기만 하고 새 종목으로 대체하지 않을 때 baseline 초기 배분을 유지하는 규칙입니다. 이때 baseline 주식 비중 합이 실제 종목 상한의 2배를 넘으면 해당 계좌의 신뢰 보호를 지속합니다. 기존 startup 불확실성 보호도 유지합니다. 상태는 checkpoint에 저장하며, 특정 날짜나 NVDA·LLY 이름으로 발동하지 않습니다.',
'누적 회전율은':'누적 회전율은 실제 완료된 체결 영수증의 traded_notional/nav_before 합입니다. 고정 예산 0.9598166688860863은 105개 공식 기간×5.680% 후보의 평균 회전율×0.99로 정의했습니다. 미래 결측 라운드 수를 사용하지 않습니다. 제안 거래는 남은 예산과 2% quote reserve 안에서 조절하고 비용 후 효용을 다시 검사합니다. 예측가격과 실제 체결가격의 차이는 남으며, 이 제약이 미래 최대낙폭 1.304%를 수학적으로 보장하지는 않습니다.',
'**제공자Camelhub':'**제공자 Camelhub / API `https://api.camel-hub.com/v1/chat/completions` / model `gemini-2.5-flash` / temperature 0 / max_tokens 3500 / timeout 30초 / strict JSON schema**입니다. 함수 기본 인자의 OpenAI 모델명으로 production을 실행하지 않으며, runner는 승인된 Camelhub 설정만 허용합니다.',
'이최신본은':'이 최신본은 매 라운드 뉴스 LLM 후보가 아닙니다. 하루 한 번 익명 30종목의 완료된 일봉 숫자(m5, m20, m60, vol20, drawdown60, sign_pattern)를 보내고 그날의 결과를 cache합니다. 계좌·수량·팀정보·날짜·종목명·미래가격·뉴스는 전송하지 않습니다. 마감까지 90초 이상 남은 첫 호출 기회에 실행하며, 최대 15거래일 호출 범위를 지킵니다. 불명확하거나 실패한 호출은 재시도하지 않습니다.',
'응답은asset_id별':'응답은 asset_id별 regime, confidence, evidence_ids입니다. 30개 ID의 정확성·근거 ID·진리표·입력 hash·prompt hash·시점 검사를 통과해야 사용합니다. PPP/NNN은 stable_trend/high, NPP/PNN은 reversal/high, 나머지 혼합은 unclear/medium, Z 포함은 unclear/low입니다. NNN은 음의 추세이며 매수 지시가 아닙니다.',
'production에서stable_trend':'production에서 stable_trend/high는 최근 prior의 25% 혼합 gate를 켭니다. 나머지 분류는 gate를 끕니다. LLM은 종목 비중을 직접 고르지 않습니다. 결정론적 fallback도 같은 진리표를 사용하며 이와 다른 분류는 거부하므로 LLM의 독립적인 수익 증거는 없습니다. 이번 6.020% 평가와 세 번의 dry-run은 fallback 조건이고, 새 LLM 호출은 0회입니다. 연결을 유지했다는 이유로 LLM이 6.020% 성과를 만들었다고 해석하지 않습니다.',
'다음은이번dry-run':'다음은 이번 dry-run 일봉에서 만든 익명 입력 예시와 동일 진리표의 기대 출력입니다. **실제 LLM 응답을 기록한 것이 아닙니다.**',
'아래는3번째실제read-only시험':'아래는 세 번째 실제 read-only 시험 `final-20261011`의 기록입니다. 공식 계좌·일정을 조회하고 실제 가격 GET을 수행했지만 결정 POST와 LLM 호출은 하지 않았습니다. 휴장일 시험이므로 10/9 완료 입력으로 10/12-r1을 시험했습니다. 본대회 시작 시점에는 새로 수집하고 다시 판단합니다.',
'가격은시험당시known가격':'가격은 시험 당시 known 가격이며 주최측 체결가가 아닙니다. base μ는 LightGBM 결합 전, tree는 보정된 상대 단순 수익률 예측, Graph는 상대 log 예측, final μ는 최종 배분에 사용한 수익률 예측입니다. μ는 보장된 실현수익이 아닙니다.',
'실제decision.json은':'실제 decision.json은 submission_type, team_id, team_token, phase, round_id, 30종목 weights를 포함합니다. 현금은 1−주식 비중 합이며 cash_weight는 agent/trace 출력입니다. 아래의 보안 필드는 가렸고 실제 업로드한 파일이 아닙니다. 목표 비중을 제출하면 주최측이 체결가격·수수료로 주수를 계산하므로 dry-run에서 실제 주수를 확정하지 않습니다.',
'초기현금100만USD':'초기 현금 100만 USD, 주식 30종목과 현금, 매수·매도 거래대금의 0.1% 비용을 적용한 동일 가격·일정 비교입니다. GS의 09/22 13:30ET 정확한 체결가격 1개가 없어 그 라운드는 모든 후보에서 공통 취소했습니다. **104개 공통 기간의 부분 확보 연구이며, 결측 없는 105라운드의 공식 대회 재현은 아닙니다.**',
'회전율은각기간의':'회전율은 기간별 traded_notional/nav_before의 평균입니다. 누적 거래 비율과 구분해야 합니다. 확정본 비용은 965.518620 USD입니다. 평균 주식 노출은 5.790% 후보의 80.299032%에서 85.538940%로 늘었으므로 일괄적인 현금 증가로 낙폭을 낮춘 결과는 아닙니다.',
'cold11(9/23시작':'cold11(9/23 현금 계좌 시작)은 기존 생산 버전과 같은 3.551136%이며 5.790%·5.680% 후보의 cold11 수익률 3.7324%보다 낮습니다. 모든 후보의 모든 기간에서 우월하다고 표시하지 않습니다. carried11은 9/17부터 운영한 계좌를 9/23부터 이어서 평가한 부분구간입니다. validation14(10/8~9)는 새 후보를 같은 날 가격에서 돌린 반사실적 replay이며 당시 공식 제출 계좌의 실제 수익률이 아닙니다.',
'기존5.790후보의최대낙폭':'기존 5.790% 후보의 최대낙폭은 9/22 15:30UTC→9/24 13:30UTC에서 1.577395%였습니다. 총 손실 16,133.73 USD 중 NVDA −9,047.75, LLY −5,973.77, MSFT −803.39, 수수료 308.82입니다. NVDA·LLY 동반 하락의 기여가 가장 컸습니다.',
'새후보는같은창하락':'새 후보의 같은 창 하락은 0.877926%로 줄었고, 실제 최대낙폭 창은 9/30 15:30UTC→20:00UTC로 바뀌어 1.207137%였습니다. 이 창의 손실 12,597.75 USD 중 LLY −5,689.16, MSFT −3,486.63, NVDA −2,691.06, XOM −730.90, 수수료 0입니다. 위험이 없어진다는 뜻이 아니라 고정 평가에서 손실 집중도가 줄었다는 뜻입니다.',
'자동운영은`official`':'자동운영은 `official` 계좌·일정만 사용하고 validation 기록과 분리합니다. 첫 수집은 마감 30분 전, 나머지는 15분 전에 시작합니다. 계좌를 추론 전후에 확인하고, 이전 라운드 체결이 아직 미확정이면 새 라운드 결정을 기다립니다. 실제 수신이 불명확한 POST는 새 결정을 중복 제출하지 않고 원본 client checkpoint를 보존합니다.',
'TRADE는runner가':'TRADE는 runner가 자동 제출하므로 매 라운드 decision.json을 수동 업로드할 필요가 없습니다. HOLD는 기존 수량 유지이며 POST하지 않습니다. 이전 validation 파일을 삭제해 본대회 비중을 선택하는 방식이 아니라 phase와 round_id별로 처리합니다.',
'첫수집21:40KST':'첫 수집은 21:40KST, 첫 마감은 22:10 이전, 첫 체결 예정은 22:30입니다. 첫 라운드부터 105개 라운드를 대상으로 운영하고, 마지막 체결 영수증과 공식 마지막 CLOSE 평가까지 확인한 뒤 `OFFICIAL_FINISHED_EXECUTIONS_AND_CLOSE_CONFIRMED`로 종료합니다. 지금은 미시작입니다.',
'로컬Mac실행이므로':'로컬 Mac에서 실행하므로 터미널 종료·Ctrl+C·잠자기·컴퓨터 종료·인터넷 단절은 운영에 영향을 줍니다. 창 최소화는 가능하며 충전·인터넷·덮개 열림을 유지해야 합니다. `caffeinate -i`는 유휴 잠자기를 막지만 명시적 잠자기나 덮개 닫기를 막는 보장은 없습니다. 낮에 컴퓨터를 꺼도 프로세스가 자동 재시작되는 것은 아니므로 저녁 첫 수집 전에 같은 명령으로 다시 시작해야 합니다.',
'Twelve Data 로컬제한':'Twelve Data 로컬 제한은 UTC 하루 600이며 요청 간격은 8.5초입니다. 무료 일일 800·분당 8 quota와 다른 프로그램의 사용량을 함께 고려합니다. remaining-credits 600은 계정의 실제 잔여량을 조회한 값이 아니라 로컬 상한입니다. LLM은 최대 15거래일 동안 하루 한 번으로 승인 범위를 지킵니다.',
'상태조회는별도터미널':'상태 조회는 별도 터미널에서 아래 명령으로 가능하며 실제 업로드하지 않습니다.',
'모든경로는Mac로컬':'모든 경로는 Mac 로컬 경로입니다. 모델 바이너리나 비공개 token을 노션에 업로드한 것은 아니며, 파일은 아래 경로에 보존되어 있습니다.',
'인증은파일해시와':'인증은 파일 해시와 로컬 검증 완료 기록이며 주최측 제출 승인서가 아닙니다. 코드·모델이 달라지면 upload gate가 막습니다. 이번에는 추론 파일을 바꾸지 않고 설명 문서만 작성했습니다.',
'이미본2026구간을':'이미 본 2026 구간에서 반복 선택했으므로 선택 과적합 가능성은 남습니다. 미래 평가가격을 agent 입력이나 gradient 학습에 넣지 않은 것과 검증구간을 재사용해 선택한 것을 구분해야 합니다. 과거 입력의 당시 실제 배포시각, 주최 가격 피드 일치, 공식 경매 종가 일치는 미확인입니다. Basic 미국 가격 feed는 전체 시장 거래량의 일부이므로 공식 feed와 입력 거래량의 차이가 남습니다.',
'이페이지는최신':'이 페이지는 최신 **제출예정본**의 확정 사양입니다. 10/12 자동운영 실행 후 접수·선택·체결 영수증과 공식 계좌 결과를 별도로 기록해야 합니다.',
}
path=ROOT/'NOTION_LATEST_RELEASE_CONTENT.txt';lines=path.read_text().splitlines();changed=[]
for prefix,new in REPLACEMENTS.items():
    ids=[i for i,l in enumerate(lines) if l.startswith(prefix)]
    assert len(ids)==1,(prefix,ids)
    lines[ids[0]]=new;changed.append(prefix)
path.write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(status='DOCUMENT_PROSE_REVIEWED',paragraphs=len(changed),characters=path.stat().st_size)))
