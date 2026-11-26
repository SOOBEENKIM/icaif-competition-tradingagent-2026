"""Read saved results and create an auditable report; no new financial execution."""
import json,os
import numpy as np,pandas as pd
from common import H,R,PARENT,ADAPT,read,write,sha,now
os.environ['MPLCONFIGDIR']=str(H/'.mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist

LABEL={'B0':'현금','B1':'동일비중 보유','B2':'일별 동일비중 재균형',
       'BASE':'수정 전 v3 적응형','HEAD':'조건부 평균 출력층만 추가','PRIOR':'학습 평균만 사용한 대조군',
       'SHRINK':'검증 자료로 축소 보정한 수정안'}
METRICS=['CR','Sharpe','MDD','turnover']
COHORT=['B0','B1','B2','BASE','PRIOR','HEAD','SHRINK']
def main():
    v=read('verification.json');assert v['passed']
    df=pd.read_csv(H/'comparison.csv',dtype={'window':str});assert not df.duplicated(['candidate','seed','year','window']).any()
    for p in set(df.source_dir):
        folder=__import__('pathlib').Path(p);seal=json.loads((folder/'sealed.json').read_text());assert all(sha(folder/n)==h for n,h in seal['artifact_hashes'].items())
    annual=df[df.window=='annual'];annual.to_csv(H/'annual_each_seed.csv',index=False);means=annual.groupby(['year','candidate'],as_index=False)[METRICS+['fees','exposure']].mean();means.to_csv(H/'annual_two_seed_means.csv',index=False)
    predictive=pd.concat([pd.read_csv(H/f'predictive_{y}.csv') for y in [2024,2025]]+[pd.read_csv(H/f'predictive_shrink_{y}.csv') for y in [2024,2025]],ignore_index=True)
    pm=predictive.groupby(['year','seed','variant'],as_index=False).mean(numeric_only=True);pm.to_csv(H/'predictive_means.csv',index=False);pm.groupby(['year','variant'],as_index=False).mean(numeric_only=True).to_csv(H/'predictive_two_seed_means.csv',index=False)
    # Correct experience-distribution energy score includes the diagonal pairs;
    # retain the old descriptive ES columns instead of overwriting them.
    z=np.load(H/'features_factor_asof.npz');days=z['days'];end=np.concatenate([days[1:],['9999-12-31']]);y=np.load(H/'labels.npz')['target1'];scores=[]
    for year in [2024,2025]:
        stage='development' if year==2024 else 'final'
        for seed in [20261004,20261005]:
            for name in ['BASE','PRIOR','HEAD','SHRINK']:
                folder=PARENT/'forecasts'/f'{stage}_{seed}_{year}' if name=='BASE' else H/'forecasts'/f'{name}_{seed}_{year}'
                for j,d in enumerate(days):
                    if not str(d).startswith(str(year)) or not np.isfinite(y[j]).all() or end[j]>str(year)+'-12-31':continue
                    s=np.load(folder/(str(d)+'.npz'))['samples'];pair=pdist(s).mean();emp=float(np.linalg.norm(s-y[j],axis=1).mean()-.5*pair*(len(s)-1)/len(s));scores.append({'year':year,'seed':seed,'variant':name,'date':str(d),'ES_empirical_distribution':emp})
    pd.DataFrame(scores).groupby(['year','seed','variant'],as_index=False).mean(numeric_only=True).to_csv(H/'distribution_scores.csv',index=False)
    rankings=[]
    for year in [2024,2025]:
        for seed in [20261004,20261005]:
            for window in ['01','04','07','10']:
                sub=df[(df.year==year)&(df.seed.isin([0,seed]))&(df.window==window)&df.candidate.isin(COHORT)].copy();assert len(sub)==len(COHORT)
                for m in METRICS:sub[m+'_rank']=sub[m].rank(method='average',ascending=m in ['MDD','turnover'])
                sub['mean_rank']=sub[[m+'_rank' for m in METRICS]].mean(axis=1);sub['comparison_seed']=seed;rankings.extend(sub.to_dict('records'))
    rr=pd.DataFrame(rankings);rr.to_csv(H/'short_ranks_each.csv',index=False);rm=rr.groupby(['year','candidate'],as_index=False).mean_rank.mean();rm.to_csv(H/'short_rank_means.csv',index=False)
    sensitivity=rr.copy();negligible=[]
    for i,r in sensitivity.iterrows():
        rounds=json.loads((__import__('pathlib').Path(r.source_dir)/'rounds.json').read_text())
        amount=max(float(np.asarray(x['shares'])@np.asarray(x['prices_used'])) for x in rounds)
        if amount<1.:
            sensitivity.loc[i,METRICS]=0.
            negligible.append({'year':int(r.year),'seed':int(r.comparison_seed),'window':r.window,'candidate':r.candidate,'max_stock_dollars':amount})
    for _,sub in sensitivity.groupby(['year','comparison_seed','window']):
        for m in METRICS:sensitivity.loc[sub.index,m+'_rank']=sub[m].rank(method='average',ascending=m in ['MDD','turnover'])
    sensitivity['mean_rank']=sensitivity[[m+'_rank' for m in METRICS]].mean(axis=1)
    sm=sensitivity.groupby(['year','candidate'],as_index=False).mean_rank.mean();sm.to_csv(H/'short_rank_cashlike_sensitivity.csv',index=False)
    pd.DataFrame(negligible).to_csv(H/'negligible_short_windows.csv',index=False)
    exposure=[];concentration=[]
    for _,r in annual[annual.candidate.isin(['BASE','PRIOR','HEAD','SHRINK'])].iterrows():
        rows=json.loads((__import__('pathlib').Path(r.source_dir)/'rounds.json').read_text());daily=[x for x in rows if x['round_id'].endswith('-r1')];wlist=[];hh=[];maximum=0.
        for x in daily:
            q=np.asarray(x['shares']);p=np.asarray(x['prices_used']);values=q*p;total=values.sum();maximum=max(maximum,float(total))
            if total>1:
                w=values/total;wlist.append(float(w.max()));hh.append(float(w@w))
        concentration.append({'year':int(r.year),'seed':int(r.seed),'candidate':r.candidate,'mean_max_within_stock_weight':float(np.mean(wlist)) if wlist else 0.,'mean_HHI_within_stocks':float(np.mean(hh)) if hh else 0.,'max_stock_dollars':maximum})
        exposure.append({'year':int(r.year),'seed':int(r.seed),'candidate':r.candidate,'mean_stock_fraction':r.exposure,'trading_days':sum(x['gross']>1 for x in daily),'cash_like_days':sum(float(np.asarray(x['shares'])@np.asarray(x['prices_used']))<1 for x in daily)})
    pd.DataFrame(concentration).to_csv(H/'concentration_diagnostics.csv',index=False);pd.DataFrame(exposure).to_csv(H/'exposure_diagnostics.csv',index=False)
    for year in [2024,2025]:
        fig,axs=plt.subplots(1,2,figsize=(15,5),sharey=True)
        for ax,seed in zip(axs,[20261004,20261005]):
            for name in ['B1','BASE','PRIOR','HEAD','SHRINK']:
                r=annual[(annual.year==year)&(annual.candidate==name)&(annual.seed==(0 if name=='B1' else seed))].iloc[0];marks=json.loads((__import__('pathlib').Path(r.source_dir)/'marks.json').read_text());ax.plot(pd.to_datetime([x['time'] for x in marks]),np.array([x['nav'] for x in marks])/1e6,label=name,lw=2 if name=='SHRINK' else 1.1)
            ax.grid(alpha=.2);ax.legend(fontsize=8);ax.set_title(f'{year} | seed {seed%100:02d}');ax.set_xlabel('Historical research clock')
        axs[0].set_ylabel('NAV / initial capital, fees included');fig.suptitle('Mean correction; same allocation policy and diffusion residuals');fig.autofmt_xdate();fig.tight_layout();fig.savefig(H/f'nav_bias_{year}.png',dpi=150);plt.close(fig)
    symbols=z['symbols'].tolist()
    for seed in [20261004,20261005]:
        r=next(x for x in json.loads((H/'accounts'/f'SHRINK_{seed}_2025_annual'/'rounds.json').read_text()) if x['target_weights'] is not None)
        records=[{'date':r['time'],'asset':s,'target_weight':r['target_weights'][i],'proxy_execution_price':r['prices_used'][i],'shares_after':r['shares'][i]} for i,s in enumerate(symbols)]+[{'date':r['time'],'asset':'CASH','target_weight':r['cash_target'],'proxy_execution_price':1.,'shares_after':r['cash']}];pd.DataFrame(records).to_csv(H/f'all30_plus_cash_actual_{seed}.csv',index=False)
    text=['ICAIF2026 Diffolio v4: 음의 예측 편향 수정 및 검증',f'작성: {now().isoformat()}',
          '', '실제 실행 범위',
          '기존 v2 seed05 및 v3 모델·결과는 보존했습니다. 기존 Diffolio는 재학습하지 않았습니다. 동결된 Diffolio의 특성에 평균 출력층을 학습하고, 검증 자료에서 축소 비율을 정했습니다. 원본/기존 결과를 보호하고 새 폴더에서 60개 가상계좌를 실행했습니다. Dot·Ruflo·LLM·외부 API·대회 제출은 0입니다.',
          '', '검사 결과와 수정 근거',
          '정답은 다음 R1 시가 / 현재 R1 시가 − 1입니다. 원래 시가와의 비교 최대 오차 0. 정답의 log1p → 학습 평균/표준편차 정규화 → 역변환 → expm1 과정, velocity 역변환 공식을 검사했습니다. 부호 반전·스케일 혼용 오류는 발견되지 않았습니다.',
          '2023 학습/검증 문맥에서 같은 모델과 같은 초기 잡음을 사용해 DDIM50 vs200을 비교했습니다. 검증 평균 예측 차이는 seed별 약0.0033%p·0.0074%p에 불과했습니다. 단계 수 부족만으로 편향을 설명하기 어렵습니다. 정답을 넣은 teacher 검사에서 낮은 잡음의 복원은 정상이고 큰 잡음에서는 평균 신호가 약했습니다. teacher 결과는 실제 예측 성과로 사용하지 않았습니다.',
          '조건부 평균 출력층(HEAD)은 Diffolio의 x=0,t=0 숨은 특성128개를 받아 다음 R1 로그수익률 평균을 직접 학습합니다. 종목 공통129개 Ridge 계수, 고정 L2 lambda1입니다. 출력층·스케일은 각 단계의 학습 자료만으로 학습합니다. 생성 표본은 기존 공동 로그 잔차 + 이 평균으로 구성합니다. 기존 로그 잔차 분포·상관 구조는 보존됩니다.',
          'HEAD만 사용하면 평균 편향은 줄어도 2023 검증 MSE가 오히려 늘고 2024에도 음의 편향이 남았습니다. 조건부 신호가 새 기간에 충분히 일반화되지 않는 관찰입니다. 특정 경제 변수 하나가 원인이라고 확정하지 않았습니다.',
          '후속 SHRINK: 학습 평균 + beta × (조건부 평균 − 학습 평균). beta는 2023년10~11월의 로그평균 예측 오차를 최소화하는[0,1] 계수 하나입니다. 임의의 양수 덧셈·예측 양수 강제·거래 문턱 변경은 없습니다. seed04 beta0.15636, seed05 beta0.27320입니다. 개발 beta를 최종 모델에도 고정해 사용했습니다.',
          'PRIOR는 beta0, 즉 종목별 학습 평균만 사용하는 진단 대조군입니다. Diffolio의 공동 잔차 표본은 여전히 사용하지만, 조건부 평균의 우위를 검증한 구성은 아닙니다. beta1 HEAD 및 기존 BASE와 함께 평균 학습/보정 효과를 구분합니다.',
          '', '데이터·검증 분리',
          '개발 출력층은2021~2023-09-29, 최종 출력층은2021~2024-12-31까지의 완료된 정답만 사용했습니다. 다음 R1이 경계를 넘는 행은 제외했습니다. 최종 train days1001, 개발686입니다. beta는2023-10~11월만 학습했고 December는 진단용입니다. 원 Diffolio checkpoint가2023Q4로 선택됐으므로 이 검증을 완전히 새로운 holdout으로 부르지 않습니다.',
          'HEAD 원안은 처음부터 고정했고, 2024 HEAD 진단에서 실패를 확인한 뒤 축소 보정을 추가 등록했습니다. beta는2024·2025 결과로 정하지 않았습니다. 2025는 앞선 작업에서 이미 본 동결 후속 평가이며 새 독립 시험이 아닙니다.',
          '투자 정책은 이전의 daily_partial25_adaptive_div 그대로 유지했습니다. GOP→목표25% 반영→기대 순이득 절반을 남기는 범위에서 분산→R1 거래. R2~R7은 수량 유지. 비용0.1%, 종목별30% 상한, 현금 허용, 동일 계좌 계산을 사용했습니다.',
          '', '평균 예측 결과(두 seed 평균; 종목·날짜 평균)']
    pmean=pm.groupby(['year','variant'],as_index=False).mean(numeric_only=True)
    for year in [2024,2025]:
        text.append(str(year))
        for variant in ['BASE','HEAD','SHRINK','PRIOR']:
            r=pmean[(pmean.year==year)&(pmean.variant==variant)].iloc[0];text.append(f'{variant}: 예측평균 {r.mean_prediction*100:+.4f}%, 실제평균 {r.mean_realized*100:+.4f}%, 편향 {r.bias*100:+.4f}%p, MSE {r.MSE:.8f}, 종목rankIC {r.rank_IC:.4f}, 90%구간포함률 {r.coverage90*100:.2f}%')
    text += ['', '가상매매 연간 결과: 두 seed 산술 평균. 단순 전략은 단일 계좌. 수익률 / Sharpe / MDD / 라운드 평균 turnover / 연간 수수료달러']
    for year in [2024,2025]:
        text.append(str(year))
        for c in COHORT:
            r=means[(means.year==year)&(means.candidate==c)].iloc[0];text.append(f'{LABEL[c]}: {r.CR*100:+.3f}% / {r.Sharpe:.3f} / {r.MDD*100:.3f}% / {r.turnover*100:.4f}% / ${r.fees:,.2f}')
    text+=['', 'SHRINK seed별 결과']
    for _,r in annual[annual.candidate=='SHRINK'].sort_values(['year','seed']).iterrows():text.append(f'{r.year} seed{r.seed%100:02d}: {r.CR*100:+.3f}% / {r.Sharpe:.3f} / {r.MDD*100:.3f}% / {r.turnover*100:.4f}%')
    text+=['', '고정7비교군 네 지표의 단기 평균순위(낮을수록 좋음)']
    for year in [2024,2025]:text.append(str(year)+': '+', '.join(f'{r.candidate} {r.mean_rank:.3f}' for _,r in rm[rm.year==year].sort_values('mean_rank').iterrows()))
    text+=['각15거래일×두seed마다 수익률·Sharpe는 내림차순, MDD·turnover는 오름차순 동률 평균순위입니다. 공식 순위가 아니고 앞선 비교군 개수가 다른 연구의 순위와 직접 비교하지 않습니다. 원 수식의 현금/미미한 노출 Sharpe를 그대로 보존했습니다.',
           '최대 주식 평가액1달러 미만인 구간을 현금으로 간주한 별도 민감도 순위는 short_rank_cashlike_sensitivity.csv에 저장했습니다. 원래 지표를 고치거나 이를 공식 규칙으로 표시하지 않았습니다.',
           '', '해석',
           'SHRINK는2025 평균 예측을 음수에서 양수로 바꾸고 편향·MSE·종목rankIC를 개선했습니다. 그래도 예측 평균은 실제보다 낮았고, 2024에서는 평균 예측이 여전히 음수였습니다. 편향이 완전히 해결됐다고 보고하지 않습니다.',
           '2025 SHRINK 평균 수익률은23.76%로 수정 전23.78%와 거의 같습니다. 평균 거래비용은9293.66→2035.91달러로 줄었지만 MDD는15.13→25.33%로 악화됐습니다. 같은 투자 규칙에서도 평균 예측이 덜 비관적이면 주식 노출이57.01→87.60%로 커집니다. 예측 수정과 노출 변화의 금융 효과는 함께 생기므로 동일 노출의 성과 우위를 이번에 입증한 것은 아닙니다.',
           '학습 평균 PRIOR가2025 수익률29.24%·Sharpe1.155·MDD24.98%·turnover0.0685%로 조건부 평균을 쓰는 두 구성보다 좋았습니다. 이것은 조건부 예측의 가치가 약하다는 근거입니다. 복잡한 모델의 예측 우위를 입증한 결과로 바꾸어 설명하지 않습니다.',
           'SHRINK의2025 두seed 수익률27.23%·20.30%로 seed 차이는 줄었습니다. 그러나 동일비중보다 MDD가 크고 Sharpe도 평균 기준 낮습니다. 네 지표 모두 우위, 최종 채택, 실전 준비 완료로 보고하지 않습니다.',
           '다음 우선순위는 총 주식 노출과 위험 예산을 통제하면서 동일 노출 대조군으로 비교하는 것입니다. 예측 분포의90%구간 실제 포함률도 약85%로 명목90%보다 낮습니다. 위험 추정·노출 규칙의 보완이 필요하며 평균을 더 양수로 만드는 것이 해법은 아닙니다. 이 후속 위험 실험은 아직 시작하지 않았습니다.',
           '', '구현과 검산',
           'predictor.py의 CorrectedDiffolio는 raw[1,63,30,11] 및 거시[1,63,8]만 입력받고 [100,30] 수익률 표본을 출력합니다. 정답을 인수로 받지 않습니다. 실제 MPS 호출6개가 저장된 SHRINK 예측과 일치했습니다. 에이전트의 규정 검사와 주식30+현금 출력은60개 실제 가상계좌에서 사용했습니다.',
           json.dumps({k:v[k] for k in ['passed','account_count','rounds','max_NAV_cash_error','log_residual_distribution_unchanged_max_error','generated_log_mean_max_error','protected_files','protected_changes','actual','limits','scope']},ensure_ascii=False,indent=2),
           'fit6회는 작은 평균 출력층4회 및 축소계수2회입니다. 새 diffusion 학습0회입니다. 추론 원점에는 문맥 특성 추출·진단·평균 보정 변환·직접 호출을 모두 포함했습니다. 실제 기준 계좌는 보존 재사용했으며 새 실행에 중복 합산하지 않았습니다.',
           '초기 진단 코드의 NumPy 날짜 연결 오류로 프로세스2개가 금융 실행 전에 종료됐고 수정 기록을 남겼습니다. 수정 당시 fit·계좌·원점은 모두0이었습니다. 금융 결과를 수정하거나 실패를 숨기지 않았습니다.',
           '', '한계와 파일',
           '시간봉 open/close는 공식1분봉 체결의 대용입니다. 시각·가격 조정·배당·거시자료 당시 공개본은 미확인입니다. 최신2026 입력 경로·공식 서버 HOLD·제출 수신은 검증하지 않았습니다. 같은 작성자의 별도 수식 검산이고 외부 리뷰어 검수는 아닙니다.',
           'annual_each_seed.csv, annual_two_seed_means.csv, predictive_means.csv, short_rank_means.csv, distribution_scores.csv, exposure_diagnostics.csv, nav_bias_2024.png, nav_bias_2025.png, all30_plus_cash_actual_20261005.csv, definition_audit.json, verification.json, predictor_smoke.json',
           '', '저장 결과만 재검산하는 명령',
           f'PYTHONDONTWRITEBYTECODE=1 {R}/.venv-model-comparison/bin/python {H}/verify.py',
           '새 학습·추론·가상계좌 실행은 하지 않습니다.']
    (H/'report.txt').write_text('\n'.join(text)+'\n');(R/'docs/ICAIF2026_Diffolio_bias_v4_20261005.txt').write_text((H/'report.txt').read_text())
    write('completion.json',{'status':'BIAS_CORRECTION_IMPLEMENTED_EVALUATED_VERIFIED','utc':now().isoformat(),'actual':v['actual'],'live_ready':False,'bias_eliminated_all_years':False,'four_metric_dominance':False,'candidate_auto_replaced_baseline':False,'risk_control_followup_unexecuted':True})
    print('REPORT_DONE',v['actual'],flush=True);print(means.to_string(index=False));print(rm.to_string(index=False))
if __name__=='__main__':main()
