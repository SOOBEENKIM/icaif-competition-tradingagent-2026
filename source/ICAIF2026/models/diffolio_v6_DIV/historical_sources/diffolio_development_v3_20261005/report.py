"""Summarize completed fixed comparisons; no training or account execution."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import H,OLD,BASELINES,read,write,now

LABELS={'B0':'현금','B1':'동일비중 보유','B2':'일별 동일비중 재균형','F0P0':'기존 입력·기존 배분','F0P1':'기존 입력·분산 배분','F1P0':'수정 입력·기존 배분','F1P1':'수정 입력·분산 배분','F1MIXP0':'수정 입력·50:50 분포 보정','F1MIXP1':'수정 입력·분산 배분·50:50 분포 보정','F1GATEP1':'수정 입력·분산 배분·참 비용 기대효용 확인'}

def account_dir(row):
    if row['source']=='preserved_baseline':return BASELINES/'accounts'/row['account']
    if row['source']=='preserved_v2':return OLD/'accounts'/row['account']
    return H/'accounts'/row['account']

def ranks_followup(df,policy):
    cohort=['B0','B1','B2','F0P0','F1'+policy];rows=[]
    for seed in [20261004,20261005]:
        for win in ['01','04','07','10']:
            g=df[(df.year==2025)&(df.window==win)&df.seed.isin([0,seed])&df.candidate.isin(cohort)].copy()
            assert set(g.candidate)==set(cohort)
            for m,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:g[m+'_rank']=g[m].rank(ascending=asc,method='average')
            g['average_rank']=g[[m+'_rank' for m in ['CR','Sharpe','MDD','turnover']]].mean(axis=1);g['rank_seed']=seed;rows+=g.to_dict('records')
    rd=pd.DataFrame(rows);rd.to_csv(H/'followup_ranks_fixed5.csv',index=False)
    rd.groupby('candidate').average_rank.mean().reset_index().to_csv(H/'followup_rank_means_fixed5.csv',index=False)

def main():
    v=read('verification.json');assert v['passed'];df=pd.read_csv(H/'comparison.csv',dtype={'window':str});freeze=read('freeze.json');policy=freeze['policy']
    metrics=['CR','Sharpe','MDD','turnover','fees','exposure']
    annual=df[(df.window=='annual')&df.candidate.isin(['B0','B1','B2','F0P0','F0P1','F1P0','F1P1','F1GATEP1'])]
    means=annual.groupby(['year','candidate'])[metrics].mean().reset_index();means.to_csv(H/'annual_two_seed_means.csv',index=False)
    annual.to_csv(H/'annual_each_seed.csv',index=False);ranks_followup(df,policy)
    for year in [2024,2025]:
        fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True)
        for ax,seed in zip(axes,[20261004,20261005]):
            for candidate in ['B1','F0P0','F0P1','F1P0','F1P1','F1GATEP1']:
                g=annual[(annual.year==year)&(annual.candidate==candidate)&annual.seed.isin([0,seed])]
                if g.empty:continue
                row=g.iloc[0];rr=json.loads((account_dir(row)/'rounds.json').read_text())
                times=pd.to_datetime([rr[0]['time']]+[r['endpoint_time'] for r in rr]);nav=[1e6]+[r['end_nav'] for r in rr]
                ax.plot(times,np.asarray(nav)/1e6,label=candidate,linewidth=1.3)
            ax.axhline(1,color='#aaa',linewidth=.7);ax.set_title(f'{year} | seed {seed} | 0.1% traded-notional cost');ax.set_ylabel('NAV / initial NAV');ax.grid(alpha=.18);ax.legend(ncol=5,fontsize=9)
        fig.autofmt_xdate();fig.tight_layout();fig.savefig(H/f'nav_factorial_{year}.png',dpi=170);plt.close(fig)
    out=[]
    out.append('ICAIF2026 Diffolio v3: 입력 수정과 배분 효과 분리\n작성 시각: '+now().isoformat())
    out.append('기존 v2 seed05·데이터·결과는 보존했습니다. 새 수정은 별도 v3 폴더에서 실행했습니다. 실제 공식 제출·LLM·Dot·Ruflo·외부 다운로드는 0회입니다.')
    out.append('변경 1(F1): 45일+월말 지연된 가격 특성 7개를 직전 완료 일봉까지의 가격만으로 계산합니다. RF 초과수익률 정의를 가격 수익률로 바꾸는 것도 포함하므로 순수 지연 효과로 해석하지 않습니다. 기존 R1 수익률 채널·요인 특성 3개·거시 특성 8개는 유지했습니다.')
    out.append('변경 2(P1): GOP가 정한 비중의 25%를 반영한 기존 목표를, 그 목표와 동일한 총 주식 비중의 동일비중 포트폴리오와 50:50으로 섞습니다. 매 결정의 목표 총 주식 비중은 보존되지만 이후 계좌 상태가 달라져 전체 노출 경로는 달라질 수 있습니다. 별도 EQ 대조군은 P0와 P1 각자의 총 주식 목표 경로를 정확하게 맞췄습니다. 2025에는 P1 경로의 EQ를 두 seed 모두 실행했습니다.')
    out.append('구조: [63 거래일 × 30 종목 × 11 특성], 거시 [63 × 8] → 기존 계층 attention diffusion(velocity·로그수익률) → 다음 R1까지 수익률 공동 표본 [100 × 30] → 비용 포함 로그효용 GOP → 부분 반영/분산 배분 → 주식30+현금31비중 → 가상계좌. 장중 R2~R7은 수량 유지입니다.')
    out.append('훈련: 2021~2023-09-29 endpoint purge, 2023Q4 체크포인트 선택. 2024 네 15일 구간×두 고정 seed로 배분 정책을 선택했습니다. 최종 모델은 2021~2024로 재학습하고 설정을 고정해 2025를 평가했습니다. 2025는 이미 여러 번 본 자료이므로 새 독립 시험으로 부르지 않습니다.')
    out.append('2024 동결 배분 정책: '+policy+'\n'+json.dumps(freeze['2024_ranks'],ensure_ascii=False,indent=2))
    for year in [2024,2025]:
        out.append(f'{year} 연간: 아래는 두 seed 평균이며 단순 전략은 하나의 동일 계좌입니다. 순서: 수익률 / Sharpe / MDD / 라운드 평균 turnover / 수수료달러')
        for _,r in means[means.year==year].iterrows():out.append(f"{LABELS.get(r.candidate,r.candidate)}: {100*r.CR:+.3f}% / {r.Sharpe:.3f} / {100*r.MDD:.3f}% / {100*r.turnover:.4f}% / {r.fees:,.2f}")
        out.append('Seed별 결과는 annual_each_seed.csv 참조. 평균만으로 seed 안정성이 검증되지는 않습니다.')
    out.append('효과 분리: factorial_effects.csv에는 입력 효과(F1P0−F0P0), 배분 효과(F0P1−F0P0), 결합 효과 및 상호작용을 모든 완성된 연도·seed·구간·지표별로 저장했습니다.')
    out.append('순위: 2024 fixed7, 2025 fixed5(B0·B1·B2·F0P0·F1P1)는 비교군이 다릅니다. 기존 F0P1의 2025 단기 반복 비교 대신 F0P0의 저장 계좌를 재사용하고 비용 확인 진단에 예산을 썼습니다. 연간 네 조합은 모두 완성했습니다. 서로 다른 비교군의 순위 숫자를 직접 비교할 수 없습니다. 모든 순위는 로컬 비교군 순위이며 공식 대회 순위가 아닙니다.')
    if (H/'extension_decision.json').exists():out.append('후속 분포 보정: '+json.dumps(read('extension_decision.json'),ensure_ascii=False,indent=2))
    out.append('후속 비용 확인: 분산 배분 이후 절댓값 기준 예상 거래비용을 적용한 한 기간 기대 로그효용이 보유 유지보다 낮으면 수량을 유지합니다. 거래 문턱을 낮추지 않았습니다. 이 예상 비용은 결정 시점에 알려진 직전 종가로 평가한 보유 비중을 사용하므로 당일 시가 체결의 실제 수수료와 정확히 같다는 뜻은 아닙니다. 2024 단기 순위 승격 기준은 통과하지 못했으므로 2025 비교도 진단용이며 자동 채택하지 않습니다. 이 안의 HOLD는 예측과 하루 비용의 불일치가 얼마나 큰지 확인하는 목적입니다.')
    controls=df[(df.window=='annual')&df.candidate.isin(['F1P1','F1EQP1'])].groupby(['year','candidate'])[metrics].mean().reset_index();controls.to_csv(H/'exposure_matched_comparison.csv',index=False);out.append('동일 총 주식 목표 경로 대조군(두 seed 평균):\n'+controls.to_string(index=False))
    if (H/'predictive_comparison.csv').exists():out.append('분포·예측 진단: '+pd.read_csv(H/'predictive_comparison.csv').to_string(index=False))
    if (H/'learning_diagnostics_summary.csv').exists():out.append('별도 2023Q4 잡음 제거 진단: '+pd.read_csv(H/'learning_diagnostics_summary.csv').to_string(index=False))
    if (H/'distribution_score_audit_means.csv').exists():out.append('분포 점수 보완: 기존 ES는 대각선을 제외한 표본쌍 계산입니다. antithetic 표본은 독립이 아니므로 실제 경험적 분포에 대한 대각선 포함 ES도 따로 계산했습니다. 체크포인트·승격 규칙·금융 결과를 소급 변경하지 않았습니다.\n'+pd.read_csv(H/'distribution_score_audit_means.csv').to_string(index=False))
    if (H/'negligible_exposure_diagnostics.csv').exists():
        tiny=pd.read_csv(H/'negligible_exposure_diagnostics.csv');out.append('미미한 투자금 진단: 최대 주식 평가액 1달러 미만인 구간도 수식상 Sharpe가 0이 아닐 수 있습니다. 공식 정의 그대로의 원래 네 지표는 보존하되 이런 구간을 실질적인 투자 성과로 해석하지 않습니다. 후속 비교에는 별도의 현금 유사 민감도 순위를 병기했습니다.\n'+tiny[tiny.economically_negligible_exposure].to_string(index=False))
    out.append('검산 보완: 미미한 보유금에서는 NAV 합산 순서의 약2e-16 수익률 오차가 Sharpe 오차1e-7 이상으로 증폭됐습니다. NAV·현금·수수료 오차 기준은 유지하고, Sharpe에만 실제 측정한 수익률 오차를 평균/표준편차 공식으로 전파한 허용 범위를 기록했습니다. 일괄 오차 기준 완화나 원래 지표 변경은 하지 않았습니다.')
    out.append('검증: '+json.dumps({k:v[k] for k in ['passed','account_count','rounds','max_error','protected_file_count','actual','limits']},ensure_ascii=False,indent=2))
    out.append('로컬 에이전트: 미래 입력 거절, R1 JSON 규정검사, R2~R7 HOLD 수량 정책, 재시작·중복 방지·원자적 저장을 시험했습니다. 기존 실제 목표값+가상 검증 날짜의 기능검사이며 실시간 데이터 수신·공식 서버 HOLD·제출 수신 확인은 시험하지 않았습니다.')
    out.append('한계: 시간봉 open/close를 공식 1분 체결의 대용으로 사용합니다. 봉 시작/완료 시각·가격 조정·배당·거시자료 당시 공개본이 공식 확인되지 않았습니다. 같은 작성자의 별도 회계 계산 검산이며 외부 독립 검수로 부르지 않습니다. 논문 전체 재현/실전 준비 완료/2026 성과 보장은 아닙니다.')
    out.append('저장 결과 검산 명령:\nPYTHONDONTWRITEBYTECODE=1 /Users/soobeenkim/Projects/ICAIF2026/.venv-model-comparison/bin/python '+str(H/'verify_results.py')+'\n위 명령은 새 fit·추론·계좌를 실행하지 않습니다.')
    text='\n\n'.join(out)+'\n';(H/'report.txt').write_text(text)
    (H.parents[1]/'docs/ICAIF2026_Diffolio_v3_20261005.txt').write_text(text)
    write('completion.json',{'status':'BOUNDED_V3_STUDY_EXECUTED_VERIFIED','utc':now().isoformat(),'metrics_files':['annual_each_seed.csv','annual_two_seed_means.csv','factorial_effects.csv'],'source_preserved':True,'research_goal_not_automatically_achieved':True,'live_ready':False})
    print('REPORT_DONE',flush=True)

if __name__=='__main__':main()
