"""Summarize saved results only; no training, forecasts or additional accounts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import H,R,read,write,sha

def main():
    verification=read('verification.json');assert verification['passed']
    a=pd.read_csv(H/'annual_aggregate.csv');rank=pd.read_csv(H/'short_rank_aggregate.csv')
    f=pd.read_csv(H/'comparison.csv');fits=[read('fits/'+str(s)+'/completed.json') for s in read('config.json')['seeds']]
    diagnostics=[]
    for seed in read('config.json')['seeds']:
        z=np.load(H/'forecasts'/str(seed)/'weights.npz');w=z['weights'];syms=np.load(H/'data.npz')['symbols']
        for year in [2024,2025]:
            ww=w[np.array([d.startswith(str(year)) for d in z['days']])]
            diagnostics.append({'seed':seed,'year':year,'mean_day_to_day_weight_L1':float(np.abs(np.diff(ww,axis=0)).sum(-1).mean()),
                                'mean_L1_from_year_first_weight':float(np.abs(ww-ww[0]).sum(-1).mean()),
                                'mean_L1_to_uniform':float(np.abs(ww-1/30).sum(-1).mean()),
                                'maximum_asset_weight':float(ww.max()),
                                'mean_maximum_asset_weight':float(ww.max(-1).mean())})
    pd.DataFrame(diagnostics).to_csv(H/'weight_diagnostics.csv',index=False)
    for year in [2024,2025]:
        fig,ax=plt.subplots(figsize=(11,5));names=['B1','B2','EW_QUARTERLY','DIV','ALSTM_QUARTERLY','ALSTM_DAILY']
        colors=dict(zip(names,['#777777','#bb8c22','#22a088','#663399','#176ac5','#d94e35']))
        for name in names:
            part=f[(f.candidate==name)&(f.year==year)&(f.window=='annual')]
            curves=[]
            for row in part.itertuples():
                marks=json.loads((Path(row.source_dir)/'marks.json').read_text());p={m['time']:m['nav'] for m in marks}
                curves.append(pd.Series(p,dtype=float).sort_index())
            if not curves:continue
            mean=pd.concat(curves,axis=1).mean(axis=1);times=pd.to_datetime(mean.index)
            ax.plot(times,mean/1e6,label=name,color=colors[name],lw=1.4)
            if len(curves)>1:
                c=pd.concat(curves,axis=1);ax.fill_between(times,c.min(axis=1)/1e6,c.max(axis=1)/1e6,color=colors[name],alpha=.1)
        ax.axhline(1,color='black',lw=.5);ax.set(title=f'{year}: net NAV (model lines: seed mean, shading: seed range)',ylabel='NAV / initial capital')
        ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8);fig.autofmt_xdate();fig.tight_layout();fig.savefig(H/f'nav_{year}.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for fit,ax in zip(fits,axes):
        log=pd.read_csv(H/'fits'/str(fit['seed'])/'training_log.csv')
        ax.plot(log.epoch,log.train_loss,label='train');ax.plot(log.epoch,log.val_loss,label='validation')
        ax.axvline(fit['best_epoch'],color='gray',ls='--',label='chosen epoch')
        ax.set(title=str(fit['seed']),xlabel='epoch',ylabel='author CustomLossB');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(H/'training_curves.png',dpi=150);plt.close(fig)
    selected=[]
    for seed in read('config.json')['seeds']:
        folder=H/'accounts'/f'ALSTM_QUARTERLY_{seed}_2025_annual'
        rounds=json.loads((folder/'rounds.json').read_text());r=rounds[0]
        for i,symbol in enumerate(syms):
            selected.append({'seed':seed,'decision_date':r['time'],'symbol':symbol,
                             'target_weight':r['target_weights'][i],'execution_price_proxy':r['prices_raw'][i],
                             'shares_after':r['shares'][i]})
    pd.DataFrame(selected).to_csv(H/'first_trade_all_30_stocks.csv',index=False)
    static=pd.read_csv(H/'static_weight_diagnostic.csv');fee0=pd.read_csv(H/'fee0_diagnostic.csv')
    text=['# AttentionLSTM 1차 실제 학습·가상매매 결과','',
          '작성일: 2026-10-06 KST. 두 seed 학습, 2024·2025 가상매매, 별도 공식의 계좌 검산을 완료했다. 기존 v6 DIV는 변경하지 않았다. 실제 대회 제출은 하지 않았다.','',
          '## 판단','',
          '실제 학습과 유효한 목표 비중 생성은 성공했다. 2024년 두 seed 평균 수익률은 분기별 AttentionLSTM +32.99%, 일별 +32.30%로 동일비중 보유 +24.77%보다 높았다. 다만 분기별 seed별 수익률은 +22.57%와 +43.41%로 차이가 크다. 평균만으로 안정적 우위를 확정할 수 없다.','',
          '2025년에는 분기별 +16.72%로 동일비중 보유 +19.01%에 못 미쳤다. 일별 +21.12%는 일별 동일비중 +20.25%보다 0.86%p 높지만 MDD는 21.85%로 더 컸다. 같은 7개 구성의 네 단기 창 평균순위에서는 v6 DIV가 두 AttentionLSTM 정책보다 앞섰다. 따라서 v6를 새 모델로 교체하지 않았다.','',
          '이번 AttentionLSTM은 주식 노출을 100% 유지한다. 2025년 하락 구간에서 현금으로 피하는 기능이 없으며, v6의 현금 전환·위험 축소 효과를 대체하지 못했다. 비용 제거로 바뀌는 수익률 차이는 2025 일별 약 0.65%p라 이번 약점 전체를 거래비용 탓으로 설명할 수 없다. 분기별 새 비중과 첫날 비중 유지의 대조에서는 변화에 따른 이익이 안정적으로 확인되지 않았다. 시장 대응 학습의 추가 가치는 더 입증해야 한다.','',
          '원인 검토 없이 seed를 골라 교체하거나 2025 결과에 맞춰 비중/문턱을 변경하지 않았다. 앙상블·현금 위험 규칙·재학습은 이번 결과에 포함하지 않았다.','',
          '## 무엇을 실행했는가','',
          '[Financially Guided Deep Portfolio Optimization](https://arxiv.org/abs/2605.28853v2)의 AttentionLSTM 및 저자 CustomLossB(`custom_loss_11`)를 차용했다. [저자 코드](https://github.com/rahulkfernandes/Financially-Guided-Deep-Portfolio-Optimization)의 고정 commit은 `856ed99386d15fcf5d8a37aab3be4145dfcec3cb`이다. 저자 모델 본문과 손실 함수 본문은 변경하지 않았고 MIT 라이선스를 보존했다. 분모 안정화·CVaR의 실제 구현까지 코드대로 사용했다.','',
          '원 논문의 50개 CRSP 주식·251개 특성·분기별 재학습을 완전히 재현한 실험은 아니다. 여기서는 대회 30주식 OHLCV로 전이했다. bid-ask spread와 발행주식 대비 turnover는 원 자료에 없어 일중 가격 범위·과거 거래량 대비 비율로 대체했다. 거래량의 상대 비율을 실제 거래 turnover로 부르지 않는다.','',
          '## 데이터와 구조','',
          '대회 제공 2021~2025 시간봉 캐시만 사용했다. 하루 OHLCV를 집계하고 종목당 5개 특성, 시장 평균 수익률, 30개 결측 표시를 만든다. 결정일 직전까지 완료된 180거래일의 `[180,181]` 배열이 입력된다. 각 항목은 종목별 수익률·로그 거래량 변화·가격 범위 비율·20일 거래량 대비 비율·Amihud 유동성 대용치다. 누락 값은 학습 입력만으로 구한 중앙값으로 채우고 결측 표시를 함께 넣는다.','',
          '`180일×181특성 → LSTM 4층(각16) → LayerNorm/ReLU/dropout → 2헤드 시간 attention + residual → 시간 평균 → linear → softmax 30비중 → 30% 상한 검사/재배분 → 로컬 에이전트 JSON 검사 → 기존 계좌 엔진`','',
          '학습은 미래 60거래일의 종목별 수익률을 정답으로 사용한다. 미래 수익률은 손실 함수에만 들어가며 모델 입력에는 들어가지 않는다. 저자 손실은 Omega + CVaR + risk-parity이며 비중을 직접 학습한다. 손실에는 거래 수수료와 실제 보유 수량의 드리프트가 없다. 평가에서는 실제 보유 수량과 매수·매도 총거래액의 0.1% 비용을 정확히 적용했다.','',
          '## 시간순 분리와 실제 학습','',
          '입력 자료는 2021년부터 시작하지만 180일 입력·60일 목표·결측 정답 제외 때문에 실제 학습 예제 원점은 2021-10-26~2023-04-04(271개)다. 학습 정답의 마지막 날은 2023-06-30. 검증 원점은 2023-07-03~2023-10-04(66개), 마지막 검증 정답은 2023-12-29다. 학습 정답이 검증 시작일과 겹치지 않도록 60일 구간을 제거했다. 정규화는 학습 입력 행에서만 구했다.','',
          '2024·2025에는 checkpoint를 재학습하거나 결과를 보고 선택하지 않았다. 두 해를 같은 2023년까지의 동결 모델로 평가한 첫 시험이다. 이미 여러 이전 실험에서 확인한 연도이므로 완전히 새로운 독립 holdout이라고 주장하지 않는다.','',
          '| seed | 완료 epoch | 선택 epoch | 초기 검증 손실 | 선택 검증 손실 | 동일비중 검증 손실 |',
          '|---|---:|---:|---:|---:|---:|']
    for p in fits:text.append(f"| {p['seed']} | {p['epochs_completed']} | {p['best_epoch']} | {p['initial_val_loss']:.6f} | {p['best_val_loss']:.6f} | {p['uniform_val_loss']:.6f} |")
    text+=['','검증 손실 감소가 대회 네 지표의 개선을 보장하지 않는다. 모델 파라미터는 실제로 업데이트됐고 유한 gradient를 확인했다. CPU 2스레드를 사용했다.','',
           '## 거래 정책','',
           '- QUARTERLY: 평가 구간 첫 거래일과 새로운 달력 분기 첫 거래일 R1에 새 비중을 실행한다. 그 사이에는 보유 수량을 유지한다. 60일 학습 기간과 분기 보유 기간을 가깝게 맞춘 구성이다.','- DAILY: 같은 checkpoint가 매일 R1에 만든 새 비중을 실행한다. 모델의 주기를 변경하지 않고 실제 거래 주기의 영향만 따로 본다.','- 두 구성 모두 R2~R7에는 수량을 유지한다. 대회가 장중 HOLD를 강제하기 때문이 아니다.','- 현금 비중을 예측하는 출력은 없으며 30종목에 주식 비중 100%를 배분한다. 반올림 잔액 외에는 위험 시 현금 전환을 넣지 않았다. v6와 위험 노출이 다르므로 동일비중·같은 거래 주기 대조군을 함께 봐야 한다.','',
          '## 연간 결과: 두 seed 평균, 비용 후','',
          '모델 지표는 두 별도 계좌 지표의 평균이다. NAV 그림도 두 seed 평균과 범위이며, 실제 50:50 앙상블 계좌를 실행했다는 뜻이 아니다.','',
           '| 연도 | 전략 | 수익률 | Sharpe | MDD | 라운드 평균 turnover | 누적 비용 USD |','|---|---|---:|---:|---:|---:|---:|']
    for r in a.itertuples():text.append(f'| {r.year} | {r.candidate} | {100*r.CR:.3f}% | {r.Sharpe:.3f} | {100*r.MDD:.3f}% | {100*r.turnover:.4f}% | {r.fees:,.2f} |')
    text+=['','## 15거래일 네 구간의 평균순위','',
           '매년 1월·4월·7월·10월의 15거래일 창을 각각 별도 초기자금으로 실행했다. 각 seed별 같은 7개 구성에서 누적수익률·Sharpe는 높은 순, MDD·turnover는 낮은 순으로 동률 평균순위를 계산한 뒤 네 지표와 네 창·두 seed를 평균했다. 낮을수록 좋다. 후보 수가 다른 과거 순위 숫자와 직접 비교하면 안 된다. 공식 대회 리더보드나 승률 추정이 아니다.','',
           '| 연도 | 전략 | 평균순위 |','|---|---|---:|']
    for r in rank.itertuples():text.append(f'| {r.year} | {r.candidate} | {r.mean_rank:.4f} |')
    text+=['','## 비용과 입력 반응을 분리한 진단','',
           '| 연도 | 전략 | 비용 제거 수익률 | 실제 비용 후 수익률 |','|---|---|---:|---:|']
    for (name,year),g in fee0.groupby(['candidate','year']):
        real=a[(a.candidate==name)&(a.year==year)].iloc[0]
        text.append(f'| {year} | {name} | {100*g.CR.mean():.3f}% | {100*real.CR:.3f}% |')
    text+=['','비용 제거는 동일 목표 비중 경로의 회계 민감도 검사다. 수수료 때문에 다시 다른 종목을 선택하는 전략은 아니다.','',
           '| 연도 | 분기마다 새 모델 비중 | 첫날 모델 비중을 계속 재사용 |','|---|---:|---:|']
    for year,g in static.groupby('year'):
        cr=a[(a.candidate=='ALSTM_QUARTERLY')&(a.year==year)].CR.iloc[0]
        text.append(f'| {year} | {100*cr:.3f}% | {100*g.CR.mean():.3f}% |')
    text+=['','이 대조군도 매 분기 첫날 거래한다. 첫날 비중은 첫날 이전 정보만으로 계산했으며 미래 성과가 좋은 종목을 골라 고정한 대조군이 아니다.','',
           '전체 30종목 첫 거래 예시는 `first_trade_all_30_stocks.csv`, 매일 모델 목표 비중은 `forecasts/<seed>/all_weights.csv`, 실제 주식 수량과 비용은 `accounts/<tag>/rounds.json`에 있다. AAPL만 출력한 예시가 아니다.','',
           '## 검증과 한계','',
           f"새 학습 {verification['actual']['fits']}회, 가상계좌 {verification['actual']['accounts']}개, 추론 원점 {verification['actual']['inference_origins']}개. 기존 현금·동일비중 30계좌와 DIV 20계좌는 봉인 해시를 확인하고 재사용했다. 새로운 {verification['account_count']}계좌, {verification['rounds']:,}라운드를 별도 공식으로 검산했고 최대 회계 오차는 {verification['max_arithmetic_error']:.12g}달러다. 보호 파일 {verification['protected_files_unchanged']:,}개는 무변경. 새 worker·금융 LLM·실제 제출 0회.",
           '', '미래 날짜 이후 OHLCV를 변조해도 과거 입력과 해당 출력이 같았다. 학습/검증 정답 경계, 정규화 원본, checkpoint, 목표 비중, 계좌 cash·주식·수수료·NAV·네 지표를 확인했다. 수치 검산을 모델의 예측력이 입증됐다는 뜻으로 해석하지 않는다. 별도 에이전트 리뷰를 실행한 것으로도 표시하지 않는다.','',
           '시간봉 open을 공식 분봉 체결 가격의 대용으로 사용하는 가정과 가격 조정·시각 의미의 한계는 유지한다. 원 논문의 전체 재현, 실제 대회 운영 검증, LLM 연결 완료를 주장하지 않는다.','',
           '## 저장 결과 검산','',
           '프로젝트 폴더에서 다음 명령은 새 학습이나 계좌 실행 없이 저장 결과를 검산한다.','',
           '```bash','PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/attention_lstm_v1_20261006/verify_experiment.py','```','',
           '전체 실행 코드는 `research.py all`이다. 완료된 fit·forecast·봉인 계좌는 해시를 확인해 재사용하며 다시 학습하지 않는다.']
    # Decision here follows observed outcomes; it never changes training/policy.
    summary=[]
    for year in [2024,2025]:
        for name in ['ALSTM_QUARTERLY','ALSTM_DAILY']:
            s=a[(a.year==year)&(a.candidate==name)].iloc[0];ew=a[(a.year==year)&(a.candidate=='EW_QUARTERLY')].iloc[0]
            b1=a[(a.year==year)&(a.candidate=='B1')].iloc[0]
            summary.append({'year':year,'candidate':name,'CR_minus_EW_quarterly':s.CR-ew.CR,
                            'Sharpe_minus_B1':s.Sharpe-b1.Sharpe,'CR_minus_B1':s.CR-b1.CR,
                            'short_mean_rank':float(rank[(rank.year==year)&(rank.candidate==name)].mean_rank.iloc[0])})
    write('decision_evidence.json',{'comparisons':summary,'adopted_over_v6':False,'next_action':'Discuss results; no unregistered model changes or 2025-based retuning executed'})
    out=R/'docs/ICAIF2026_AttentionLSTM_first_result_20261006.md';out.write_text('\n'.join(text)+'\n')
    write('artifact_manifest.json',{'report':str(out),'report_sha256':sha(out),'artifacts':{str(p.relative_to(H)):sha(p) for p in H.rglob('*') if p.is_file() and p.suffix in ['.csv','.png']}})
    print(str(out))

if __name__=='__main__':main()
