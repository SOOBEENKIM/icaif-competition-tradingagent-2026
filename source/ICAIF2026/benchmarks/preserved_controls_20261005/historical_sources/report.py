import os,json
from pathlib import Path
import numpy as np,pandas as pd
from common import H,R,read,write,sha
os.environ['MPLCONFIGDIR']=str(H/'.mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS={'B0':'현금만 보유','B1':'주식 동일비중 보유','B2':'주식 동일비중 일별 재균형','EW31_HOLD':'현금+30종목 각1/31 보유','EW31_DAILY':'현금+30종목 각1/31 일별 재균형','TREND1':'전날 상승→매수, 하락→현금','STOCK_ONLY':'Diffolio 주식100% 제약','BASE':'이전 v3 Diffolio','CURRENT':'현재 v4 Diffolio','BINARY':'Diffolio 전량 현금 위험 규칙','SCALED':'Diffolio 단계적 위험 상한','MATCHED':'단계적 위험 상한 목표노출 동일비중 대조군'}

def main():
    assert read('verification.json')['passed']
    df=pd.read_csv(H/'comparison.csv',dtype={'window':str});reg=read('preregistration.json')
    # Legacy deterministic accounts appear in both seed rows; average equals one account.
    annual=df[df.window=='annual'].copy();metrics=['CR','Sharpe','MDD','turnover','fees','exposure']
    annual.to_csv(H/'annual_each_seed.csv',index=False)
    mean=annual.groupby(['year','candidate'],sort=False)[metrics].mean().reset_index();mean.to_csv(H/'annual_means.csv',index=False)
    allranks=[];short=df[df.window!='annual']
    for year in [2024,2025]:
        for win in ['01','04','07','10']:
            for seed in reg['seeds']:
                sub=short[(short.year==year)&(short.window==win)&((short.seed==seed)|(short.seed==0))].copy()
                assert len(sub)==len(reg['cohort']) and sub.candidate.nunique()==len(reg['cohort']),(year,win,seed,len(sub))
                for metric,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:sub['rank_'+metric]=sub[metric].rank(method='average',ascending=asc)
                sub['mean_rank']=sub[['rank_'+k for k in ['CR','Sharpe','MDD','turnover']]].mean(axis=1);sub['rank_seed']=seed;allranks.append(sub)
    ranks=pd.concat(allranks);ranks.to_csv(H/'short_ranks_each.csv',index=False);rankmean=ranks.groupby(['year','candidate']).mean_rank.mean().reset_index();rankmean.to_csv(H/'short_rank_means.csv',index=False)
    pairs=[]
    for year in [2024,2025]:
        for seed in reg['seeds']:
            ss=annual[(annual.year==year)&((annual.seed==seed)|(annual.seed==0))].set_index('candidate')
            for variant in ['BINARY','SCALED']:
                for baseline in ['CURRENT','B1','B2','MATCHED']:
                    v,b=ss.loc[variant],ss.loc[baseline];pairs.append({'year':year,'seed':seed,'candidate':variant,'reference':baseline,**{k+'_delta':float(v[k]-b[k]) for k in metrics}})
    pd.DataFrame(pairs).to_csv(H/'paired_effects.csv',index=False)
    riskrows=[];observed=[];decs=[]
    for _,a in annual.iterrows():
        if a.candidate in ['B0','B1','B2'] and a.seed==reg['seeds'][1]:continue
        rows=json.loads((Path(a.source_dir)/'rounds.json').read_text())
        first=[r for r in rows if r['round_id'].endswith('-r1')]
        for r in first:
            riskrows.append({'candidate':a.candidate,'seed':int(a.seed),'year':int(a.year),'date':r['time'][:10],'pre_nav':r['pre_nav'],'stock_exposure':r['exposure'],'cash':r['cash'],'fee':r['fee'],'status':r['status'],'target_stock':sum(r['target_weights']) if r['target_weights'] is not None else np.nan})
        if a.year==2025 and a.candidate in ['CURRENT','BINARY','SCALED','MATCHED','B1','TREND1']:
            rp=[r for r in first if '2025-04-01'<=r['time'][:10]<='2025-04-10']
            observed.append({'candidate':a.candidate,'seed':int(a.seed),'first_nav':rp[0]['pre_nav'],'last_nav':rp[-1]['pre_nav'],'R1_stock_exposure_mean':float(np.mean([r['exposure'] for r in rp])),'R1_cash_days':int(sum(r['exposure']<1e-8 for r in rp))})
        if a.year==2025 and a.candidate=='SCALED':
            for r in first:
                if r['time'][:10] in ['2025-04-01','2025-04-07','2025-04-10']:
                    p=np.array(r['prices_used']);shares=np.array(r['shares']);values=shares*p;nav=float(values.sum()+r['cash']);symbols=json.loads((R/'vendor/starter-kit/schedule.json').read_text())['symbols']
                    for symbol,w,v,q in zip(symbols,values/nav,values,shares):decs.append({'seed':int(a.seed),'date':r['time'][:10],'symbol':symbol,'actual_weight':w,'value_usd':v,'shares':q})
                    decs.append({'seed':int(a.seed),'date':r['time'][:10],'symbol':'CASH','actual_weight':r['cash']/nav,'value_usd':r['cash'],'shares':np.nan})
    pd.DataFrame(riskrows).to_csv(H/'daily_exposure.csv',index=False);pd.DataFrame(observed).to_csv(H/'april2025_diagnostics.csv',index=False);pd.DataFrame(decs).to_csv(H/'all30_cash_april2025.csv',index=False)
    # Means of NAV/exposure paths are illustrations, not investable seed ensembles.
    for year in [2024,2025]:
        fig,axes=plt.subplots(2,1,figsize=(13,8),sharex=True)
        colors={'B1':'#777777','CURRENT':'#d57515','BINARY':'#3c77bc','SCALED':'#1b9e77','MATCHED':'#9b59b6'}
        for c,col in colors.items():
            group=annual[(annual.year==year)&(annual.candidate==c)];paths=[];exp=[]
            for _,row in group.iterrows():
                marks=json.loads((Path(row.source_dir)/'marks.json').read_text());s=pd.Series({x['time']:x['nav'] for x in marks});s.index=pd.to_datetime(s.index);paths.append(s)
                ep=pd.DataFrame(riskrows);ep=ep[(ep.year==year)&(ep.candidate==c)&(ep.seed==row.seed)]
                if len(ep):exp.append(pd.Series(ep.stock_exposure.to_numpy(),index=pd.to_datetime(ep.date)))
            series=pd.concat(paths,axis=1).mean(axis=1).sort_index();axes[0].plot(series.index,series,label=c,color=col)
            if exp:
                e=pd.concat(exp,axis=1).mean(axis=1).sort_index();axes[1].plot(e.index,e*100,label=c,color=col)
        axes[0].set_title(f'{year}: post-cost hourly proxy NAV; mean across seeds (not an ensemble)');axes[0].set_ylabel('USD');axes[0].legend(ncol=5);axes[0].grid(alpha=.2)
        axes[1].set_ylabel('R1 stock exposure (%)');axes[1].set_ylim(-2,102);axes[1].grid(alpha=.2);axes[1].set_xlabel('Research ET dates');fig.tight_layout();fig.savefig(H/f'nav_exposure_{year}.png',dpi=150);plt.close(fig)
    lines=['Diffolio 위험 축소 및 고정 비교군 실험 v5','', '비교는 실제 가상계좌 계산을 완료했습니다. 새 모델 학습/예측/LLM/앙상블은 없습니다. 저장된 SHRINK[100,30] 예측을 두 seed 그대로 재사용했습니다.',
      '사용자의 비교군 정의: [1]B0 현금 [2]STOCK_ONLY 주식100% 모델 [3]EW31_DAILY 현금+30종목 각1/31 [4]TREND1 전날 완료된 시장바구니 가격 상승/하락 [5]CURRENT, BINARY, SCALED Diffolio. B1/B2 및 EW31_HOLD와 MATCHED를 추가 진단 대조군으로 제시합니다.',
      'EW31은 현금50%·주식50%가 아니라 현금3.2258%·주식96.7742%입니다. 보유와 일별 재균형을 구분합니다.',
      '', '규칙: 당일R1 전까지 완료된 전날 시장바구니 수익만 사용. 최근20일 변동성/추세, 최근60일 peak 대비 하락. 연율변동성10%·낙폭10%는 사전 고정한 연구 선택이고 검증된 최적값/공식 규정/논문 원값이 아닙니다.',
      'BINARY: 60일 낙폭>=10% 또는 (20일 수익<=0이고 변동성>10%)이면 현금100%. 20일 수익>0과 낙폭<5%가 모두 회복될 때 현금 제한 해제. 재진입은 원래25% 부분 반영 정책.',
      'SCALED: 주식 상한=min(1,10%/연율변동성,1-현재낙폭/10%,추세음수일때50%상한). 상한 상승은 하루최대25%p, 하락은 즉시 반영. 현재 보유/새 목표가 상한 초과하면 위험 축소가 이익 문턱보다 우선. 상승장 주식 비중을 강제로 최대화하지 않음.',
      '수정 위치: 모델 내부/정답/seed는 그대로. 투자 배분기에 위험 제약과 기존 HOLD를 우선하는 축소 경로 추가. R1일별 거래, R2~R7 수량 유지. 거래비용0.1%, 종목상한30%, 초기100만달러 동일.',
      'MATCHED는 SCALED 목표 총주식비중을 동일비중으로 재배분. HOLD날은 원모델의 전날 종가 평가 비중을 사용. 일중 실제 노출은 종목수익률 차이로 달라지고 재균형 비용도 다름. 종목 선택/교체가 노출조절에 더해 가치를 갖는지 진단.', '', '연간 결과: 수익률 / Sharpe / MDD / 라운드 평균turnover / 연간수수료. 모델은 두 seed 산술평균이며 평균 NAV를 실제 앙상블 성과로 부르지 않습니다.']
    for year in [2024,2025]:
        lines+=['',str(year)]
        for c in reg['cohort']:
            row=mean[(mean.year==year)&(mean.candidate==c)].iloc[0]
            lines.append(f"{c} {LABELS[c]}: {row.CR*100:+.3f}% / {row.Sharpe:.3f} / {row.MDD*100:.3f}% / {row.turnover*100:.4f}% / ${row.fees:,.2f}")
    lines+=['','seed별 모든 결과는annual_each_seed.csv, 변경 효과는paired_effects.csv, 실제 위험구간 비중은april2025_diagnostics.csv/daily_exposure.csv에 있습니다.','', '고정12비교군 단기 네 지표 평균순위(낮을수록 좋음, 공식순위 아님; 기존 다른 비교군 순위와 직접 비교 금지)']
    for year in [2024,2025]:lines.append(str(year)+': '+', '.join(f'{r.candidate} {r.mean_rank:.3f}' for r in rankmean[rankmean.year==year].sort_values('mean_rank').itertuples()))
    lines+=['','2025년4월1~10일 R1 평균 주식노출']
    for row in observed:lines.append(f"{row['candidate']} seed{row['seed']}: {row['R1_stock_exposure_mean']*100:.2f}%, 현금일 {row['R1_cash_days']}")
    lines+=['','해석 및 채택 판단']
    for c in ['BINARY','SCALED']:
        for year in [2024,2025]:
            v=mean[(mean.year==year)&(mean.candidate==c)].iloc[0];b=mean[(mean.year==year)&(mean.candidate=='CURRENT')].iloc[0];ew=mean[(mean.year==year)&(mean.candidate=='B1')].iloc[0]
            lines.append(f'{c} {year} 현재 대비: 수익률{(v.CR-b.CR)*100:+.3f}%p, Sharpe{v.Sharpe-b.Sharpe:+.3f}, MDD{(v.MDD-b.MDD)*100:+.3f}%p, turnover{(v.turnover-b.turnover)*100:+.4f}%p. 동일비중 대비 수익률{(v.CR-ew.CR)*100:+.3f}%p.')
    lines+=['위험 축소가 실제 작동하는 것, 투자 성과가 좋아지는 것, 종목 예측이 좋은 것은 별개입니다. 모든 지표의 우위가 아니면 자동 채택/실전준비완료로 보고하지 않습니다.',
      '2024/2025는 앞선 연구에서 이미 확인한 기간이며 새 holdout이 아닙니다. 규칙은 결과 확인 전 고정했지만 이전 실패를 보고 세운 가설입니다. 이번 결과로 반복튜닝하면 과적합 위험이 커집니다.',
      '시간봉 체결·종가·가격조정/배당·거시정보당시공개본은 기존 연구 가정. 장중 긴급매도/실전 서버/새 데이터 수집은 미검증. 이 규칙은 미래 하락을 정확히 예측한 것이 아니라 완료된 가격에 반응하는 지연된 위험관리입니다.',
      '변동성에 따라 위험 규모를 줄이는 선행 개념: Moreira/Muir Volatility Managed Portfolios https://www.nber.org/papers/w22208 . 이번 계수·낙폭규칙·일별주식시장 구현의 성과를 그 논문이 보장하지 않습니다.',
      '', '검산',json.dumps({k:read('verification.json')[k] for k in ['passed','accounts','rounds','max_NAV_cash_error','protected_files','actual']},ensure_ascii=False,indent=2),
      '동일 작성자의 별도 수식 검산입니다. Dot/Ruflo/외부worker를 실행하지 않았습니다.',
      '저장 결과 재검산(새 계좌/fit/예측 없음):',f'PYTHONDONTWRITEBYTECODE=1 {R}/.venv-model-comparison/bin/python {H}/verify.py']
    text='\n'.join(lines)+'\n';(H/'report.txt').write_text(text);(R/'docs/ICAIF2026_Diffolio_risk_v5_20261005.txt').write_text(text)
    write('completion.json',{'state':'RISK_POLICY_IMPLEMENTED_COMPARED_VERIFIED','risk_rules_frozen':True,'old_model_replaced':False,'new_fits':0,'new_model_origins':0,'new_LLM_calls':0,'new_ensemble':False,'live_ready':False})
    files={str(p.relative_to(H)):sha(p) for p in H.rglob('*') if p.is_file() and p.name!='artifact_manifest.json' and '.mpl_cache' not in p.parts}
    write('artifact_manifest.json',{'files':files,'note':'new experiment artifact hashes; protected originals in preregistration'});print(mean.to_string(index=False),flush=True)
if __name__=='__main__':main()
