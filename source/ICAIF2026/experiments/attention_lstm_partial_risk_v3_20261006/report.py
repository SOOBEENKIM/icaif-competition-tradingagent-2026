"""Summarize existing policy-only trials. No neural inference or accounts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import H,R,read,write,sha

def main():
    v2=R/'experiments/attention_lstm_risk_v2_20261006';base=R/'experiments/attention_lstm_v1_20261006'
    v=read('verification.json');old=json.loads((v2/'verification.json').read_text());assert v['passed'] and old['passed']
    annual=pd.read_csv(H/'annual_aggregate.csv');frame=pd.read_csv(H/'comparison.csv');ranks=pd.read_csv(H/'short_rank_aggregate.csv')
    targets=['B1','B2','DIV','ALSTM_DAILY','ALSTM_RISK','ALSTM_SLOW','EW_SLOW']
    for year in [2024,2025]:
        fig,ax=plt.subplots(figsize=(11,5));color=dict(zip(targets,['#777777','#9f8120','#693a9f','#b73928','#2493a5','#1266ce','#43a574']))
        for candidate in targets:
            curves=[]
            for row in frame[(frame.candidate==candidate)&(frame.year==year)&(frame.window=='annual')].itertuples():
                m=json.loads((Path(row.source_dir)/'marks.json').read_text());p={x['time']:x['nav'] for x in m};curves.append(pd.Series(p).sort_index())
            c=pd.concat(curves,axis=1);t=pd.to_datetime(c.index);ax.plot(t,c.mean(axis=1)/1e6,label=candidate,color=color[candidate],lw=1.3)
            if len(curves)>1:ax.fill_between(t,c.min(axis=1)/1e6,c.max(axis=1)/1e6,color=color[candidate],alpha=.07)
        ax.axhline(1,color='black',lw=.5);ax.set(title=f'{year}: fee-inclusive NAV (model lines: seed mean, shading: seed range)',ylabel='NAV / initial capital')
        ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2);fig.autofmt_xdate();fig.tight_layout();fig.savefig(H/f'nav_{year}.png',dpi=150);plt.close(fig)
    seedrows=frame[(frame.window=='annual') & frame.candidate.str.startswith('ALSTM_')]
    seedrows.to_csv(H/'annual_by_seed.csv',index=False)
    signal=read('signals.json');signal_stats=[]
    for year in [2024,2025]:
        ds=[d for d in signal if d.startswith(str(year))];caps=np.array([signal[d]['binary_cap'] for d in ds])
        signal_stats.append({'year':year,'risk_off_days':int((caps==0).sum()),'state_switches':int((caps[1:]!=caps[:-1]).sum())})
    write('signal_diagnostics.json',signal_stats)
    examples=[]
    syms=np.load(H/'quotes.npz')['symbols']
    for seed in [20261004,20261005]:
        f=H/'accounts'/f'ALSTM_SLOW_{seed}_2025_annual'
        rows=json.loads((f/'rounds.json').read_text());daily=[r for r in rows if r['round_id'].endswith('-r1')]
        chosen=[(daily[0],'FIRST_ALLOCATION')]
        off=next(i for i,r in enumerate(daily) if sum(r['target_weights'])==0)
        reenter=next(i for i in range(off+1,len(daily)) if sum(daily[i]['target_weights'])>0)
        chosen += [(daily[off],'RISK_EXIT'),(daily[reenter],'REENTRY_25_PERCENT')]
        for row,event in chosen:
            for j,symbol in enumerate(syms):
                examples.append({'seed':seed,'event':event,'time':row['time'],'symbol':symbol,'target_weight':row['target_weights'][j],
                                 'stock_total_target':sum(row['target_weights']),'cash_target':1-sum(row['target_weights']),
                                 'risk_signal_end':row['optimizer']['signal']['signal_end'],
                                 'shares_after':row['shares'][j],'traded_shares':row['delta'][j]})
    pd.DataFrame(examples).to_csv(H/'all_30_stock_risk_examples.csv',index=False)
    text=['# AttentionLSTM 위험·저회전 정책 개발 결과','',
          '2026-10-06 KST. v6 Diffolio DIV를 1안으로 그대로 보존하고 AttentionLSTM을 독립적인 2안으로 개발했다. 실제 제출·LLM 호출·새 데이터 수집은 하지 않았다.','',
          '## 결론','',
          '첫 개발은 신경망 수정이 아닌 투자 정책 수정이다. 기존 AttentionLSTM 두 checkpoint와 종목별 목표 비중을 그대로 재사용했다. 2025년 일별 원본의 MDD 21.85%가 위험 규칙 적용 후 6.11%, 25% 목표 반영 적용 후 5.49%로 줄었다. Sharpe는 1.082 → 1.510 → 1.536이다. 반면 연간 수익률은 21.12% → 14.42% → 13.22%로 낮아져 수익과 방어의 교환이 생겼다.','',
          '전량 재진입 대비 25% 반영은 2025년 turnover를 0.897%에서 0.649%로 줄였고 연간 수수료를 16,895달러에서 12,166달러로 약 28.0% 줄였다. 2024년 수익률도 전량 전환 16.41%에서 19.50%로 회복했지만 원본 32.30%와 동일비중 보유 24.77%에 미달한다. 따라서 방어 정책을 붙이면 무조건 모든 기간에서 더 좋아진다고 말할 수 없다.','',
          '동일한 10개 구성에서 계산한 2025년 네 단기 창 평균순위는 저회전 AttentionLSTM 4.8438, v6 DIV 5.2813이었다. 그러나 2024년에는 5.4063 대 3.5313으로 v6가 우세했다. 두 연도를 종합하면 v6 4.4063, 저회전 AttentionLSTM 5.1250으로 v6가 앞선다. 기존 7개·8개 비교군의 순위 숫자와 직접 비교하지 않았다.','',
          'v6를 대체하지 않았다. AttentionLSTM이 diffusion보다 본질적으로 우수하다는 결론도 아니다. 계산이 단순하고 원본에서 확인된 위험 노출 문제를 분리해 개발할 수 있어 2안으로 보존한다. 이번 규칙은 모델이 하락을 예측해 학습한 것이 아니라 과거 주가에 따른 외부 위험 제어다.','',
          '## 순서대로 분리한 변경','',
          '1. 원본: 180일×181특성 입력 → AttentionLSTM → 30종목 softmax 비중. 주식 100%, 매일 R1 갱신.','2. RISK: 예측기와 비중은 그대로 두고 v6에서 쓰던 시장 위험 규칙만 추가. 위험 시 주식 0%·현금 100%, 회복 시 전체 목표 비중으로 재진입.','3. SLOW: 같은 신호·같은 checkpoint. 위험 시에는 즉시 전량 현금. 위험이 없을 때는 최종 목표 = 기존 비중×75% + 모델 비중×25%. 현금에서 첫 재진입은 주식 약25%·현금 약75%이며 이후에는 실제 가격 변화와 수수료가 반영된 기존 비중을 사용한다.','4. EQUAL controls: 같은 위험 규칙·같은 25% 반영을 동일비중 목표에도 적용. 위험 정책의 성과를 모델의 종목 선택 효과와 분리한다.','',
          '25%는 사전에 정한 기존 정책의 비율을 사용했고 2025 결과를 보고 여러 비율을 탐색하지 않았다. 전체 주식 비중과 종목 배분이 모두 부분 반영되므로 “재진입 때만 변경했다”고 표현하지 않는다.','',
          '## 위험 신호와 계좌 구현','',
          '결정일 전까지 끝난 시장 동일비중 수익률로 직전20일 추세·연율변동성, 직전60일 고점 대비 낙폭을 계산한다. 60일 낙폭≥10%, 또는 20일 추세≤0이며 연율변동성>10%이면 위험 상태를 유지한다. 회복은 20일 추세>0이며 낙폭<5%일 때다. 2024·2025 각각 13번의 상태 전환이 있었다. 현재/미래 체결가격으로 위험 신호를 만들지 않았다.','',
          'R1에 결정하며 R2~R7에는 수량을 유지한다. 이는 실험 정책이며 대회 강제 규칙이 아니다. 30% 개별 종목 상한은 학습 때와 같은 조건으로 검사하며 가격 드리프트로 초과한 목표만 최소한의 동일비중 혼합으로 조정한다.','',
          '현금 목표는 별도 신경망 출력이 아니라 1−최종30종목 목표 합계다. 최종 JSON을 규정 스키마로 검사하고 기존 fee-aware 주식 수량 계좌 엔진으로 가상매매했다.','',
          '## 연간 결과: 비용 후, 두 seed 평균','',
          '| 연도 | 구성 | 수익률 | Sharpe | MDD | 라운드 평균 turnover | 수수료 USD | 평균 주식 비중 |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in annual[annual.candidate.isin(targets)].sort_values(['year','candidate']).itertuples():
        text.append(f'| {r.year} | {r.candidate} | {r.CR*100:.3f}% | {r.Sharpe:.3f} | {r.MDD*100:.3f}% | {r.turnover*100:.4f}% | {r.fees:,.2f} | {r.exposure*100:.2f}% |')
    text+=['','표는 두 독립 계좌의 지표 평균이며 실제 50:50 앙상블 계좌가 아니다. NAV 그림도 평균과 seed 범위를 표시한다. 위험 정책 대조군은 동일 규칙을 쓰며 SLOW의 매 시점 실제 주식 노출이 정확히 같은 대조군은 아니다. 가격 움직임에 따라 기존 비중이 달라진다.','',
           '## 종목 배분 추가 가치와 seed 안정성','',
           'SLOW의 동일 규칙·동일비중 목표 대조군은 2024 +8.15%, 2025 +11.39%다. AttentionLSTM SLOW는 각각 +19.50%, +13.22%로 평균 종목 배분에 추가 가치가 있다. 다만 2024 seed04는 +6.86%, seed05는 +32.14%라 동일비중에 대한 우위가 두 seed에서 일관되지 않았다. 2025 SLOW는 +11.43%와 +15.01%다. 좋은 seed만 선택해 성공으로 보고하지 않았다.','',
           '현재까지는 위험 제어의 MDD 개선과 거래 완화의 비용 감소를 확인했다. 여러 시기에 종목 배분이 안정적으로 통하는지는 아직 미입증이다. 다음 신경망 변경의 근거는 이 seed·시기 불안정과 원본 60일 학습 목표/단기 대회 기간의 차이를 진단하는 데서 찾아야 한다. 위험 문턱을 계속 바꾸거나 새 diffusion/앙상블을 먼저 붙이지 않는다.','',
           '## 같은 10개 구성의 단기 평균순위','',
           '1월·4월·7월·10월 각15거래일의 별도 초기자금 계좌. 수익률·Sharpe 높은 순, MDD·turnover 낮은 순으로 동률 평균순위를 낸 뒤 네 지표·네 창·두 seed를 평균했다. 공식 대회 예상 등수가 아니다.','',
           '| 연도 | 구성 | 평균순위 |','|---|---|---:|']
    for r in ranks.sort_values(['year','candidate']).itertuples():text.append(f'| {r.year} | {r.candidate} | {r.mean_rank:.4f} |')
    text+=['','## 실행과 검증','',
           f"이번 두 단계에서 새 fit·신경망 추론·LLM·worker는 모두0. 새 계좌는34+34=68개, 총{old['rounds']+v['rounds']:,}라운드다. 원본 모델의 봉인된 예측과 기존 계좌를 재사용했다. 최대 회계 오차는 {max(old['max_arithmetic_error'],v['max_arithmetic_error']):.12g}달러. 최종 25% 정책 재구성 오차는 {v['max_policy_reconstruction_error']:.12g}. 이전 정책을 포함한 보호 파일 {v['protected_files_unchanged']:,}개의 해시가 일치했다.",
           '', '계좌 엔진 본문은 v6와 byte-identical이다. 정책 adapter만 별도 파일에 구현했다. 원본 입력·checkpoint·기존 계좌를 변경하지 않았다. 세 날짜에서 해당 날짜 이후 주가를 변조해도 그때까지의 위험 상태가 같았다. 현금·주식수·매수/매도 수수료·NAV·네 지표를 별도 계산식으로 검산했고 최종 정책도 현재 계좌와 과거 종가에서 다시 구성해 맞췄다. 별도 연구원/worker가 검수했다고 주장하지 않는다.','',
           '시간봉 체결가격의 대용 가정과 이전에 확인한 가격 조정·시각 한계는 유지한다. 이미 본 2024·2025 결과에 따른 개발 비교이며 신규 독립 holdout이 아니다. 원 논문의 완전 재현·실전 운영 완료로 보고하지 않는다.','',
           '전체 30종목의 첫 배분·위험 매도·25% 재진입 예시는 `all_30_stock_risk_examples.csv`에 있다. 기존 신경망의 전체 목표 비중은 원본 실험 `forecasts/<seed>/all_weights.csv`에 보존했다.','',
           '## 재검산 명령','',
           '```bash','PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/attention_lstm_risk_v2_20261006/verify.py',
           'PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/attention_lstm_partial_risk_v3_20261006/verify.py','```','',
           '재검산은 학습·신경망 추론·새 계좌 실행을 하지 않는다.']
    out=R/'docs/ICAIF2026_AttentionLSTM_policy_development_20261006.md';out.write_text('\n'.join(text)+'\n')
    write('decision.json',{'retain_v6_as_option1':True,'attention_lstm_preserved_as_option2':True,'automatically_adopted_over_v6':False,
                         'network_changes_in_this_task':0,'policy_variants_tested':2,'overall_short_rank_DIV':4.40625,'overall_short_rank_ALSTM_SLOW':5.125,
                         'future_no_threshold_sweep_or_seed_selection':True})
    write('artifact_manifest.json',{'report':str(out),'report_sha256':sha(out),'artifacts':{str(p.relative_to(H)):sha(p) for p in H.rglob('*') if p.is_file() and p.suffix in ['.csv','.png']}})
    print(str(out))

if __name__=='__main__':main()
