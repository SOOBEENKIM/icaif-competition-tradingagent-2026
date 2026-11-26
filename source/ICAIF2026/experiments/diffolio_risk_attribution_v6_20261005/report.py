import os,json
from pathlib import Path
import numpy as np,pandas as pd
from common import H,R,V5,read,write,sha,now
os.environ['MPLCONFIGDIR']=str(H/'.mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def rank_score(df,candidate):
    comparators=['B0','B1','STOCK_ONLY','EW31_DAILY','TREND1','CURRENT','SCALED'];result=[]
    for year in [2024,2025]:
        for win in ['01','04','07','10']:
            for seed in [20261004,20261005]:
                z=df[(df.year==year)&(df.window==win)&((df.seed==seed)|(df.seed==0))&df.candidate.isin(comparators+[candidate])].copy();assert len(z)==8
                for k,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:z['rank_'+k]=z[k].rank(method='average',ascending=asc)
                z['mean_rank']=z[['rank_'+k for k in ['CR','Sharpe','MDD','turnover']]].mean(axis=1)
                r=z[z.candidate==candidate].iloc[0];cash=z[z.candidate=='B0'].iloc[0]
                result.append({'year':year,'window':win,'seed':seed,'candidate':candidate,'score':r.mean_rank,'cash_score':cash.mean_rank})
    return result

def main():
    assert read('verification.json')['passed'];df=pd.read_csv(H/'comparison.csv',dtype={'window':str})
    annual=df[df.window=='annual'];cols=['CR','Sharpe','MDD','turnover','fees','exposure'];means=annual.groupby(['year','candidate'])[cols].mean().reset_index()
    annual.to_csv(H/'annual_each_seed.csv',index=False);means.to_csv(H/'annual_means.csv',index=False)
    rs=pd.DataFrame(rank_score(df,'BINARY')+rank_score(df,'DIV'));rs.to_csv(H/'same8_short_ranks_each.csv',index=False)
    scores=rs.groupby(['year','candidate'])[['score','cash_score']].mean().reset_index();scores.to_csv(H/'same8_short_rank_means.csv',index=False)
    rs.groupby(['year','window','candidate'])[['score','cash_score']].mean().to_csv(H/'same8_short_rank_windows.csv')
    pairs=[];fee=[]
    for year in [2024,2025]:
        for win in ['annual','01','04','07','10']:
            for seed in [20261004,20261005]:
                sub=df[(df.year==year)&(df.window==win)&(df.seed==seed)].set_index('candidate');a,b=sub.loc['DIV'],sub.loc['BINARY']
                pairs.append({'year':year,'window':win,'seed':seed,**{k+'_delta':float(a[k]-b[k]) for k in cols},'four_metric_dominance':bool(a.CR>=b.CR and a.Sharpe>=b.Sharpe and a.MDD<=b.MDD and a.turnover<=b.turnover)})
                for c in ['BINARY','DIV']:
                    original,nofee=sub.loc[c],sub.loc[c+'_FEE0'];fee.append({'year':year,'window':win,'seed':seed,'candidate':c,'actual_return':original.CR,'fixed_path_fee0_return':nofee.CR,'compounded_fee_drag_pp':(nofee.CR-original.CR)*100,'fee_dollars':original.fees})
    pd.DataFrame(pairs).to_csv(H/'paired_effects.csv',index=False);pd.DataFrame(fee).to_csv(H/'fixed_path_fee_effects.csv',index=False)
    # Plot the actual annual NAV, not an ex-post optimal switching curve.
    for year in [2024,2025]:
        fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True)
        for candidate,color in [('B1','#777777'),('BINARY','#2980b9'),('DIV','#d35400')]:
            group=annual[(annual.year==year)&(annual.candidate==candidate)];paths=[];top=[]
            for _,row in group.iterrows():
                records=json.loads((Path(row.source_dir)/'marks.json').read_text());paths.append(pd.Series({r['time']:r['nav'] for r in records}))
                rows=json.loads((Path(row.source_dir)/'rounds.json').read_text());t={}
                for r in rows:
                    if not r['round_id'].endswith('-r1'):continue
                    values=np.array(r['shares'])*np.array(r['prices_used']);s=values.sum();t[r['time'][:10]]=np.sort(values)[-3:].sum()/s if s>1e-8 else np.nan
                top.append(pd.Series(t))
            curve=pd.concat(paths,axis=1).mean(axis=1).sort_index();axes[0].plot(pd.to_datetime(curve.index),curve,color=color,label=candidate)
            c=pd.concat(top,axis=1).mean(axis=1).sort_index();axes[1].plot(pd.to_datetime(c.index),c*100,color=color,label=candidate)
        axes[0].set_title(f'{year}: costs included, two-seed NAV mean (not an ensemble)');axes[0].set_ylabel('USD');axes[0].legend();axes[0].grid(alpha=.2)
        axes[1].set_ylabel('Top 3 / invested stocks (%)');axes[1].axhline(50,color='black',ls='--',lw=.8);axes[1].set_ylim(0,105);axes[1].grid(alpha=.2);axes[1].set_xlabel('Research ET dates; cash periods omitted');fig.tight_layout();fig.savefig(H/f'nav_concentration_{year}.png',dpi=150);plt.close(fig)
    diag=pd.read_csv(H/'attribution_totals.csv',dtype={'window':str});oct=diag[(diag.year==2025)&(diag.window=='10')]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,seed in zip(axes,[20261004,20261005]):
        r=oct[(oct.candidate=='BINARY')&(oct.seed==seed)].iloc[0]
        values=[r.full_market_dollars,r.cash_loss_avoided_dollars,-r.cash_upside_missed_dollars,r.stock_selection_dollars,-r.fees_dollars,r.net_pnl_dollars]
        ax.bar(['Market base','Loss avoided','Upside missed','Selection','Fees','Net P&L'],np.array(values)/1000,color=['#777','#2a9d8f','#e9c46a','#e76f51','#a33','#264653']);ax.axhline(0,color='black',lw=.8);ax.tick_params(axis='x',labelrotation=35);ax.set_title(f'2025 Oct 15 days: seed {str(seed)[-2:]}');ax.set_ylabel('USD thousands, exact daily identity')
    fig.tight_layout();fig.savefig(H/'october_attribution.png',dpi=150);plt.close(fig)
    lines=['Diffolio 전량현금 구성 원인분리 및 집중도 수정 v6','',
      '실행 범위: 원인분석·단일 배분 수정·2024비교·동결한2025후속평가·검산. 원 모델/예측/seed/위험탈출·회복·매수이익 문턱은 유지했습니다. 새 학습·예측·LLM·뉴스·앙상블·제출은 없습니다.',
      '원인:2025년10월 15거래일 구간의 위험 허용은 두seed 모두1이었습니다. 전량현금 위험 조건이 회복 진입을 막은 구간이 아닙니다. seed04는 평균 주식투자액84.73%가 상위3종목에 집중했고, seed05는 모델이 매수기준을 넘지 못해 현금이었습니다.',
      '수정: DIV는 주식 투자액 중 상위3종목 합계를50% 이하로 만드는 최소 동일비중 혼합을 적용합니다. 종목수익 예측에 양수를 더하거나 거래문턱을 낮추거나 현금에서 강제매수하지 않습니다. 각 결정의 총주식비중/현금비중은 혼합 전후 같지만, 이후 계좌/optimizer 피드백 때문에 미래 비중 경로가 달라질 수 있습니다.50%는 단일 사전등록 연구 선택이며 최적값이 아닙니다.',
      '', '연간 결과: 수익률 / Sharpe / MDD / 라운드평균turnover / 연간비용. 두seed 산술평균; 단순전략은 동일한 계좌의 중복 평균.']
    for year in [2024,2025]:
        lines+=['',str(year)]
        for c in ['B1','BINARY','BINARY_MATCHED','DIV','DIV_MATCHED']:
            r=means[(means.year==year)&(means.candidate==c)].iloc[0];lines.append(f'{c}: {r.CR*100:+.3f}% / {r.Sharpe:.3f} / {r.MDD*100:.3f}% / {r.turnover*100:.4f}% / ${r.fees:,.2f}')
    lines+=['','2025년10월15거래일 정확한 손익 항등식(달러). 전액 동일비중 기준항+현금으로 피한 하락-현금으로 놓친 상승+종목선택 차이-거래비용=실제손익. 기준항은 각일 실제 계좌의 자기 NAV를 사용한 수학적 비교항으로, 별도 투자 가능한 기준계좌 수익률이 아닙니다. 피한하락/놓친상승은 모든 현금성 노출을 뜻하며 위험규칙 현금과 모델현금은phase_attribution.csv에서 구분합니다.']
    for r in oct.itertuples():lines.append(f'{r.candidate} seed{r.seed}: {r.full_market_dollars:,.2f} + {r.cash_loss_avoided_dollars:,.2f} - {r.cash_upside_missed_dollars:,.2f} + {r.stock_selection_dollars:,.2f} - {r.fees_dollars:,.2f} = {r.net_pnl_dollars:,.2f}; risk_cash_days{r.risk_cash_days}, model_cash_days{r.model_cash_days}')
    lines+=['','위험 전환 기간은 exit_shadow_events.csv에 실제 청산 직전 보유수량을 그대로 유지했을 경우의 가상손익을 기록했습니다. 현금으로 시작해서 보유수량이 없었던 구간은 별도 표시했습니다. 미래 반등 시점을 알고 매매할 수 있었다는 주장/다음 규칙의 입력이 아닙니다.',
      '거래비용은 기존 목표비중 경로를 그대로 고정한 fee0 재생으로 비교했습니다. 매매비용 자체와 복리효과를 확인하며, 비용이 달라질 때 정책이 다시 최적화되는 효과는 포함하지 않습니다.']
    for r in pd.DataFrame(fee).query("year==2025 and window=='annual'").itertuples():lines.append(f'{r.candidate} seed{r.seed}: 실제{r.actual_return*100:+.3f}%, 동일목표 fee0{r.fixed_path_fee0_return*100:+.3f}%, 비용복리차{r.compounded_fee_drag_pp:.3f}%p')
    lines+=['','같은8비교군 단기 평균순위. BINARY와DIV를 각각 같은7대조군에 넣고 비교; 낮을수록 좋음. 공식순위 아님.']
    for r in scores.itertuples():lines.append(f'{r.year} {r.candidate}: {r.score:.5f}, 해당동일비교군 현금{r.cash_score:.5f}')
    lines+=['','seed별 모든 결과annual_each_seed.csv, 단기구간별same8_short_rank_windows.csv, 목표노출 동일비중 비교BINARY_MATCHED/DIV_MATCHED, 종목별stock_contributions.csv, 단계별cashphasephase_attribution.csv.',
      '이번 수정의 성패는 paired_effects.csv와 네 지표/seed 차이를 함께 봅니다. 단일2025구간 개선만으로 최종채택을 선언하지 않습니다. seed05의10월 모델현금 문제는 집중도수정으로 해결되지 않으며 강제매수로 감추지 않았습니다.',
      '2024/2025는 이미 본 기간이며 원인분석에서2025년10월을 확인한 뒤 세운 가설입니다. 새 독립 holdout이 아니고 원논문 재현/미래 대회 예측력 증명도 아닙니다. 가격/시간/배당/거시자료 당시공개본 미확인은 기존한계입니다. 현재 R1만 수정하며 장중긴급대응은 없습니다.',
      '회복조건 변경/뉴스는 이번실험의 원인과 개선효과를 확인한 다음 별도 가설로 판단해야 합니다. 종목집중 제한이 예측력이 약한 것을 근본적으로 해결하지는 않습니다.',
      '', '검산',json.dumps({k:read('verification.json')[k] for k in ['passed','accounts','rounds','actual','max_NAV_cash_error','attribution_identity_error','max_exposure_preservation_error','protected_files']},ensure_ascii=False,indent=2),
      '동일작성자 별도계산 검산이며 Dot/Ruflo/외부worker는0입니다.',
      '재검산(새fit/예측/계좌 없음):',f'PYTHONDONTWRITEBYTECODE=1 {R}/.venv-model-comparison/bin/python {H}/verify.py']
    text='\n'.join(lines)+'\n';(H/'report.txt').write_text(text);(R/'docs/ICAIF2026_Diffolio_risk_attribution_v6_20261005.txt').write_text(text)
    write('completion.json',{'state':'ATTRIBUTION_AND_ONE_CHANGE_COMPARED_VERIFIED','new_fits':0,'new_origins':0,'original_replaced':False,'live_ready':False})
    reg=read('preregistration.json');elapsed=(now()-__import__('datetime').datetime.fromisoformat(reg['started_utc'])).total_seconds();assert elapsed<3600
    write('runtime.json',{'seconds':elapsed,'actual':read('execution_ledger.json')['actual'],'LLM_calls':0,'workers':0})
    write('artifact_manifest.json',{'files':{str(p.relative_to(H)):sha(p) for p in H.rglob('*') if p.is_file() and p.name!='artifact_manifest.json' and '.mpl_cache' not in p.parts}})
    print(means[means.candidate.isin(['BINARY','DIV','B1'])].to_string(index=False),flush=True);print(scores.to_string(index=False),flush=True)
if __name__=='__main__':main()
