"""Write the completed research report from verified saved evidence."""
from pathlib import Path
import json
import pandas as pd
from common import H,R,read,write,sha

def main():
    v=read('verification.json');a=read('analysis.json');d=read('diagnosis.json');reg=read('preregistration.json')
    assert v['passed'] and a['passed'] and d['passed']
    annual=pd.read_csv(H/'annual_aggregate.csv');frame=pd.read_csv(H/'comparison.csv',dtype={'window':str})
    ranks=pd.read_csv(H/'short_rank_aggregate.csv');effects=pd.read_csv(H/'effect_decomposition.csv')
    seeds=pd.read_csv(H/'seed_stability.csv');diag=pd.read_csv(H/'policy_diagnostics.csv')
    names={'B0':'현금','B1':'동일비중 매수·보유','B2':'일별 동일비중 재균형','DIV':'보존한 Diffolio v6 DIV',
           'EW_SLOW':'동일한 위험·25% 정책 + 동일비중 목표','BASE_H60':'기존 AttentionLSTM 60일 + SLOW',
           'H15_ORIGINAL':'15일 목표만 변경','H60_CVAR':'60일 유지 + 위험 손실 수정','H15_CVAR':'15일 목표 + 위험 손실 수정'}
    out=R/'docs/ICAIF2026_AttentionLSTM_learning_diagnosis_20261006.md'
    text=['# AttentionLSTM 학습 목표·위험 손실·seed 차이 진단 및 실제 비교','',
          '2026-10-06 KST. 실제 신규 학습 6회, 신규 가상계좌 96개를 완료했다. v6 DIV와 이전 AttentionLSTM 및 원본 데이터는 그대로 보존했다. 실제 대회 제출이나 운영 배포는 하지 않았다.','',
          '## 결과와 판단','',
          '60일 정답 기간을 15일로 줄이는 것만으로는 성과가 일관되게 좋아지지 않았다. 위험 손실을 고친 60일 모델(H60_CVAR)은 기존 AttentionLSTM보다 두 연도의 단기 평균순위, MDD, 수익률의 seed 차이를 개선했다. 그러나 2024년 연간 수익률·Sharpe를 희생했고 동일 위험 정책의 동일비중보다 수익률이 낮았다. 따라서 부분 개선의 증거는 있지만 기존 모델 전체를 대체하는 채택 기준은 통과하지 못했다.','',
          '15일+위험 손실 수정(H15_CVAR)은 2025년 평균 Sharpe 1.935, MDD 4.931%를 냈지만 2024년 수익률은 3.883%, Sharpe 0.466에 그쳤다. 이미 본 2025년의 좋은 결과만 골라 성공 모델로 선택하지 않았다.','',
          '원인도 더 좁혔다. 기존 손실 함수는 원 논문 코드대로였지만 현재 자료·평가 목적에 맞지 않는 위험 벌점 동작이 확인됐다. 이를 수정하면 방어와 수익률의 seed 안정성은 개선됐으나, 매일 새로운 입력에서 배분을 바꾸는 기능은 처음 배분을 유지한 대조군보다 추가 수익을 거의 만들지 못했다. 모든 문제를 60일 정답 기간이나 seed 자체의 탓으로 돌릴 근거는 없다.','',
          '## 먼저 확인한 문제','',
          '### 원본 위험 손실의 목적 적합성','',
          '저자 함수는 평활화한 CVaR 근사값을 각 포트폴리오의 변동성으로 나누는 Tail Ratio다. 이것이 곧 원 단위의 하방 손실이나 MDD를 직접 줄이는 목적과 같지는 않다. 검증 자료에서 평균 수익률을 고정하고 변동성만 조절했다.','',
          '| 변동성 배율 | 원본 정규화 CVaR 벌점 | 실제 최악 5% 일별 손실 평균 |','|---:|---:|---:|']
    for x in d['volatility_scaling_same_mean']:
        text.append(f"| {x['volatility_scale_same_mean']:.1f}배 | {x['original_normalized_soft_cvar']:.6f} | {x['empirical_worst_5pct_loss_raw']*100:.4f}% |")
    text += ['','평균은 고정돼 있는데 실제 꼬리 손실이 커질 때 원본 벌점은 작아졌다. 이것은 관측한 자료와 조건에서의 유인 문제다. 논문 전체가 틀렸다는 판단이나 원본 이식 오류의 확정, seed 차이 전체의 원인 확정은 아니다. 원본 함수 본문은 보존했고 별도 변형의 CVaR 항만 교체했다.','',
             '수정 항은 최악 ceil(0.05×H)개 일별 손실 평균을 학습 자료의 동일비중 포트폴리오 일별 표준편차 0.014218973으로 나눈다. 이 분모는 validation/test를 보지 않고 한 번 고정했다. Omega 항, risk-parity 항, 계수(각 0.01/0.1)는 그대로다. 60일이면 최악3일, 15일이면 최악1일이다. 15일의 1개 표본은 실제 표본 비율 6.67%라 5% CVaR의 이산 근사이고 불안정할 수 있다.','',
             '수정은 포트폴리오마다 움직이는 분모와 평활 꼬리 근사를 함께 교체한 CVaR 항 단위 비교다. 유효 벌점 크기도 달라지므로 개선을 “분모만 고친 효과”로 분리해 주장하지 않는다. 고정 평균·변동성 검사에서 수정 벌점은 변동성에 따라 증가했고, NumPy 꼬리 계산 및 유한차분 기울기 검사와 일치했다.','',
             '### 검증 정보의 중복과 seed 차이','',
             '학습 origin은 271개, validation origin은66개다. 그러나 60일 정답 창이 매일 겹치므로 validation66개를66개의 독립 표본이라고 볼 수 없다. 서로 겹치지 않게 선택하면60일 창은2개,15일 창은5개뿐이다. 이것은 비중복 창 수이며 독립·동일분포 유효 표본 크기를 계산한 것은 아니다.','',
             '원본 두 seed의 validation 목표 비중 L1 차이는 평균0.879였다. 2024년 seed04는 산업·에너지 비중 약31%, seed05는 기술 약34%·통신/유틸리티 약27%였다. 서로 다른 종목 선호로 수렴한 결과가 확인됐다. 초기 가중치·dropout·배치 순서가 함께 다른 두 seed만으로 각각의 영향이나 모든 시장에서의 안정성을 추정할 수는 없다.','',
             '## 순서와 실험 통제','',
             '1. 기존 checkpoint·학습 코드·목표·손실과 저장 비중을 진단했다. 이 단계는 fit0, 계좌0이며 진단 forward938개다.','2. 위험 손실 변경의 수치·기울기를 먼저 검증했다.','3. 세 변형을 사전 등록하고 seed20261004·20261005를 각각 학습했다. 새로운 데이터·seed·문턱 탐색을 추가하지 않았다.','4. 각 모델은 pre-2024 validation 손실로 checkpoint를 고정하고2024/2025에 적용했다.','5. 같은 SLOW 정책의 본 비교60계좌와 원인 분리36계좌를 실행했다.','6. 저장 거래·목표·NAV와 네 지표를 별도 계산식으로 검산하고 결과를 분석했다.','',
             '| 구성 | 정답 창 | 손실 | 신규 fit |','|---|---:|---|---:|',
             '| BASE_H60 |60거래일|원본|0; 기존 재사용|',
             '| H15_ORIGINAL |15거래일|원본|2|',
             '| H60_CVAR |60거래일|CVaR 항 교체|2|',
             '| H15_CVAR |15거래일|CVaR 항 교체|2|','',
             '271개 학습/66개 validation의 정확히 같은 origin·180일 입력·기존 scaler를 사용했다.15일 실험은 기존60일 정답의 첫15일만 사용했고 표본을 추가하지 않았다.60일 학습 최종 정답은2023-06-30, validation 최종 정답은2023-12-29다.15일은 각각2023-04-26·2023-10-25다. 네트워크에2024/2025 정답으로 학습하지 않았고2024 후 재학습도 하지 않았다. 이미 본 두 평가 연도는 개발 비교이므로 새로운 독립 holdout으로 부르지 않는다.','',
             '## 데이터부터 가상매매까지','',
             '대회 hourly OHLCV → 완료된 일별 자료 → 종목별5특성×30 + 시장 수익률1 + 결측표시30 =181특성 → TRAIN 기준 결측 처리·scaler → 직전180일 입력 [batch,180,181] → 4층 LSTM(hidden16) → 2-head temporal attention → 시간 평균 pooling →30개 logits →softmax →30% 개별 종목 상한 재배분 →30종목 목표 비중 [batch,30]. 가격/OHLCV 자체를 출력하는 모델이 아니다.','',
             '학습에서는 이 목표 비중과 미래15/60개의 R1-open-to-next-R1-open 일별 수익률 [batch,H,30]로 Omega·CVaR·risk-parity 손실을 계산한다. “앞으로60일 뒤 가격 한 점을 예측”하는 구조가 아니다.','',
             '운영 경로는 전일까지 완성된 입력·시장 신호 → 고정 모델 비중 → 위험이면 주식0%·현금100%; 위험이 아니면 기존 실제 비중75% + 새 모델 비중25% → 규정 검사/12자리 비중 JSON → 기존 가상계좌 엔진에서 매수·매도 수수료 적용 → 주식수·현금·NAV 갱신이다. 현금은1−최종 주식 비중 합계이며 신경망의31번째 출력은 아니다.','',
             '위험 규칙은 직전60일 낙폭≥10%, 또는20일 추세≤0이며20일 연율변동성>10%일 때 cash 상태로 전환한다. 회복 조건은20일 추세>0·낙폭<5%다. 이 문턱을 이번에 바꾸지 않았다. R1에 결정하고R2~R7은 주식수를 유지한다. 장중 HOLD는 실험 정책이며 대회 강제 규칙이 아니다.','',
             '## 연간 비용 후 결과: 두 seed 평균','',
             '| 연도 | 구성 | 수익률 | Sharpe | MDD | 라운드 평균 turnover | 연간 수수료 USD |','|---|---|---:|---:|---:|---:|---:|']
    ordering=['B0','B1','B2','DIV','EW_SLOW','BASE_H60','H15_ORIGINAL','H60_CVAR','H15_CVAR']
    for year in [2024,2025]:
        for name in ordering:
            x=annual[(annual.year==year)&(annual.candidate==name)].iloc[0]
            text.append(f'|{year}|{names[name]}|{x.CR*100:.3f}%|{x.Sharpe:.3f}|{x.MDD*100:.3f}%|{x.turnover*100:.4f}%|{x.fees:,.2f}|')
    text += ['','두 독립 계좌의 지표 평균이다. 좋은 seed만 선택한 수치나 실제 앙상블 계좌가 아니다. turnover는 매수+매도 명목금액/해당 라운드 거래 전NAV의 전체 라운드 평균이며 “매일 종목 교체율”과 다르다. 수수료는 초기100만달러 기준, 매수·매도 명목금액 각각0.1%다.','',
             '동일 SLOW 정책의 동일비중 목표와 비교하면 H60_CVAR의 수익 차이는2024 −1.985%p,2025 +0.637%p다. H15_CVAR는 각각−4.268%p,+2.946%p다. 규칙은 같지만 서로 다른 종목의 가격 드리프트 때문에 매 시점 주식 노출까지 정확히 같은 대조군은 아니다.','',
             '## seed 성과와 배분 안정성','',
             '| 연도 | 구성 | seed04 수익률 | seed05 수익률 | 차이 |','|---|---|---:|---:|---:|']
    for year in [2024,2025]:
        for name in ordering[5:]:
            x=frame[(frame.year==year)&(frame.window=='annual')&(frame.candidate==name)].set_index('seed')
            gap=seeds[(seeds.year==year)&(seeds.candidate==name)].iloc[0].CR_seed_range_pp
            text.append(f'|{year}|{name}|{x.loc[20261004,"CR"]*100:.3f}%|{x.loc[20261005,"CR"]*100:.3f}%|{gap:.3f}%p|')
    text += ['','60일 위험 손실 수정은 수익률의 seed 차이를 줄였지만 Sharpe/MDD까지 모든 차이를 줄인 것은 아니다.2025 Sharpe 차이는 원본0.190에서 수정0.249로, MDD 차이는0.770%p에서0.920%p로 커졌다. “seed 문제 완전 해결”로 보고하지 않는다.','',
             '목표 비중 자체의 seed 간 평균 L1 차이는2024 1.036→0.510,2025 0.591→0.532다. 수정 모델의 하루 간 목표 비중 L1 변화는 seed04/05가2024 약0.00112/0.00319,2025 0.00132/0.00317로 작다. HHI도 저장했으므로 seed 차이가 줄었다는 이유만으로 동일비중에 붕괴했다고 주장하지 않는다.','',
             '## 매일 새 배분의 추가 가치와 수수료 효과','',
             'STATIC는 각 연도의 첫 알려진 모델 비중을 새 목표로 계속 사용하되 같은 위험 상태와25% 정책을 적용한 대조군이다. 실제 주식수가 영구 고정되거나 위험 매매가 없는 계좌가 아니다. DAILY는 같은 모델을 주식100%·일별로 적용한 대조군이다. FEE0는 SLOW의 저장 목표 경로를 재생하면서 수수료만0으로 둔 대조군이다.','',
             '| 구성 | 연도 | 매일 새 목표 SLOW | 첫 목표 유지 STATIC | 차이 | 수수료0 SLOW | 비용에 따른 수익 차이 |','|---|---:|---:|---:|---:|---:|---:|']
    for (name,year),p in effects.groupby(['candidate','year']):
        x=p.mean(numeric_only=True)
        text.append(f'|{name}|{year}|{x.SLOW_CR*100:.3f}%|{x.STATIC_SLOW_CR*100:.3f}%|{x.dynamic_minus_static_CR_pp:+.3f}%p|{x.FEE0_SLOW_CR*100:.3f}%|{x.same_target_path_fee_drag_CR_pp:.3f}%p|')
    text += ['','수정60일 모델에서 매일 새 목표를 쓰는 추가 수익은 두 seed 평균2024 약0.070%p,2025 약0.149%p다.15일+수정 모델도2025 약0.411%p이며2024 −0.113%p였다. 이번 수정에서 좋은2025 성과의 대부분을 “새 상황을 잘 예측해 매일 종목을 바꾼 성과”로 설명할 수 없다. 초기 종목 배분과 외부 위험 제어의 효과가 크다. 두 seed·두 연도만으로 모델 계열의 본질적 한계를 확정하지 않는다.','',
             'FEE0 재생 과정의 validate와JSON 생성이 각기12자리 내림을 실행해18개 일별 목표에서 최대2×10^-12 비중 차이가 확인됐다. 같은 정책을 다시 최적화하지 않았으며 차이는 정확히 두 차례의 직렬화 변환으로 재구성했다. 따라서 수수료 대조는 이 정밀도까지 같은 경로이고 부동소수점 목표의 완전 동일이라고 표현하지 않는다.','',
             '## 단기 네 지표 평균순위','',
             '같은9개 구성 안에서 수익률·Sharpe 높은 순, MDD·turnover 낮은 순으로 각 창/seed의 동률 평균순위를 계산하고 네 지표·네 창·두 seed를 평균했다. 이는 실제 대회 예상 등수나 다른 참가자와의 순위가 아니다. 이전7/8/10개 비교군의 평균순위 숫자와 직접 비교하지 않았다.','',
             '| 구성 |2024 네 창|2025 네 창|두 연도 평균|','|---|---:|---:|---:|']
    for name in ordering:
        p=ranks[ranks.candidate==name].set_index('year')
        text.append(f'|{names[name]}|{p.loc[2024,"mean_rank"]:.4f}|{p.loc[2025,"mean_rank"]:.4f}|{p.mean_rank.mean():.4f}|')
    text += ['','H60_CVAR는 기존Attention보다2024 5.7188→5.0938,2025 4.6563→4.2813으로 개선했다. 다만 두 연도 평균은 보존v6 DIV 4.3281, 수정60일4.6875이며 현금4.0469가 앞선다.2025 한 해만 보면 수정60일이 v6보다 앞서지만 종합 우위를 확정하지 않는다.','',
             '각 창은15거래일이다.1월·4월·10월은105라운드,7월은조기폐장 포함102라운드다. 공식2026년10월의 표준105라운드와 완전히 같은 시간표라고 주장하지 않는다. 마지막창까지 따로 초기100만달러에서 시작했다.','',
             '## 이번 결정과 다음 수정의 조건','',
             '사전에 등록한 조건은 두 연도 단기 평균순위가 나빠지지 않고 한 해 이상 개선, 연간 평균Sharpe가 두 해 모두 나빠지지 않음, 평균MDD 악화≤1%p였다. H60_CVAR는 단기순위·MDD 조건은 통과했지만2024 Sharpe 때문에 전체 조건은 실패했다. 나머지 두 변형도 전체 조건을 통과하지 못했다. 단기 성과 개선까지 없었다는 뜻은 아니다.','',
             'v6 DIV를1안으로 보존한다. 기존Attention와 신규 세 변형도 각각 결과를 보존했으며 자동 교체·앙상블·좋은 seed 선택을 하지 않았다. 이번 범위의 학습 비교와 검산은 완료됐고 이번 비교의 학습·계좌·검산 실행 세션은 모두 종료됐다. 다른 앱/연구의 전체 프로세스 목록은 sandbox에서 조회할 수 없어 단정하지 않는다.','',
             '다음 신경망 개발의 우선 과제는 또 다른 위험 문턱이나 seed 탐색이 아니다. (1) 겹치는 단일validation66개 대신 여러 시간순 검증 블록에서 배분의 가치를 확인하고, (2) 학습의 고정비중·무비용 미래 수익률 목적과 실제25% 반영·수수료 계좌 경로의 차이를 줄이는 것이다. 매일 새 입력이 첫 배분 대비 추가 가치를 못 만드는 문제를 겨냥해야 한다. 추가 학습이나 후속 전략을 이번 결과를 본 뒤 몰래 실행하지 않았다.','',
             '## 실행·검증·보존','',
             f"신규 fit6/6, 계좌96/96, 평가 추론원점3,012/3,012, 미래 주가 변조 검사 forward12/12. 성공fit6, 학습 실패0. 학습 내부 forward는 {sum(c['training_forward_windows'] for c in v['fit_checks']):,}, validation forward는 {sum(c['validation_forward_windows'] for c in v['fit_checks']):,}개로 평가 추론과 따로 기록했다. 앞선 진단 forward938개도 따로 기록했다.",
             '',f"새 계좌96개·{v['rounds']:,}라운드의 현금·주식수·거래금액·수수료·NAV·네 지표를 별도 계산식으로 검산했다. 최대 회계 오차 {v['max_arithmetic_error']:.12g}달러, 최종정책 재구성 오차 {v['max_policy_reconstruction_error']:.12g}, 순위 재구성 오차0이다. 보호 파일{v['protected_files_unchanged']:,}개 해시가 일치했다.",
             '', '원본 계좌 엔진과 네트워크 본문은 그대로다. 신호를 원본 종가에서 재계산해 저장 신호와 일치함을 확인했고 현재/미래 자료를 바꿔도 등록한 시점의 모델 입력·출력이 같았다. 전체 모든 날짜를 변조 검사한 것은 아니다. 최종 목표JSON은30종목·개별30%·합계≤100%·유효 숫자·공식 스키마를 검사했다.','',
             '검산 도중 세 번의 검사 실패가 있었다. 첫 두 번은 수수료0 재생 목표를 완전 동일/한 차례 내림으로 가정한 검산기의 오해, 세 번째는CSV 창 이름01이숫자1로 읽히는 검산기 문제였다. 실제 경로의 두 차례 직렬화를 대조하고 창 이름을문자열로 고정한 후 최종검산을 통과했다. 실패 로그를 남겼고 학습/계좌를 재실행하거나 과학 코드·기준을 바꾸지 않았다.','',
             '외부 데이터 수집·LLM·Ruflo/Codex worker·실제 제출은0이다. 독립 연구원 검수라고 주장하지 않으며 별도 계산식과 저장결과 재구성 검증이다. 시간봉 open을 공식 체결시각 가격 대신 쓰는 대용 가정, 원본 bar 시각·가격 조정 한계는 남아 있다. 원 논문의50종목자료·bid/ask정보·분기 재학습 전체를 재현한 결과도 아니다.','',
             '## 저장 자료와 재검산','',
             f'- 실제 코드·계약·로그·checkpoint: `{H}`',
             '- 연간/seed/단기: `annual_aggregate.csv`, `annual_by_seed.csv`, `short_window_ranks.csv`, `short_rank_aggregate.csv`',
             '- 원인 분리: `effect_decomposition.csv`, `seed_stability.csv`, `allocation_stability.csv`, `model_sector_allocation.csv`',
             '- 전체30종목 모델 비중: `forecasts/<변형>_<seed>/all_weights.csv`',
             '- 일별 최종 비중과 현금: `accounts/<계좌>/target_path.json`, `rounds.json`',
             '- 검증: `preflight.json`, `diagnosis.json`, `verification.json`, `analysis.json`',
             '- NAV 그래프: `nav_2024.png`, `nav_2025.png`','',
             '프로젝트폴더에서 재검산만 하는 명령(새학습·추론·계좌0):','',
             '```bash','PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 .venv-model-comparison/bin/python experiments/attention_lstm_learning_v4_20261006/verify_learning.py','```','',
             '저자 방법과 원본코드: [Financially Guided Deep Portfolio Optimization](https://arxiv.org/abs/2605.28853v2), [저자 저장소](https://github.com/rahulkfernandes/Financially-Guided-Deep-Portfolio-Optimization). 이번 수정은 저자 모델의 별도 ICAIF용 변형이며 원 논문 결과를 그대로 재현했다고 표시하지 않는다.']
    out.write_text('\n'.join(text)+'\n')
    write('research_decision.json',{'comparison_completed':True,'verification_passed':True,'candidate_checks':a['decisions'],
                                  'keep_diffolio_v6_option1':True,'automatically_replaced':False,
                                  'retain_H60_CVAR_as_defensive_research_candidate':True,
                                  'no_new_experiment_after_results':True,'new_llm_workers_external_submission':0})
    write('artifact_manifest.json',{'report':str(out),'report_hash':sha(out),'verification_script_hash':sha(H/'verify_learning.py'),
          'artifact_hashes':{str(p.relative_to(H)):sha(p) for p in sorted(H.rglob('*')) if p.is_file() and not p.is_symlink() and p.name!='artifact_manifest.json'}})
    print(str(out))

if __name__=='__main__':main()
