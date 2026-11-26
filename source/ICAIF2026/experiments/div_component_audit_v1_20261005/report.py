from pathlib import Path
import json,os
import numpy as np,pandas as pd
from common import H,R,V6,sha,now,write
FIX=R/'experiments/div_feasible_gate_v1_20261005'
def table(df,cols):
    labels={'candidate':'구성','year':'연도','CR':'수익률','Sharpe':'Sharpe','MDD':'MDD','turnover':'평균 turnover','fees':'수수료($)','exposure':'평균 주식 노출','mean_rank':'단기 평균순위'}
    out=['| '+' | '.join(labels.get(c,c) for c in cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for _,r in df.iterrows():
        vals=[]
        for c in cols:
            v=r[c]
            if c in ['CR','MDD','turnover','exposure']:v=f'{v*100:.3f}%'
            elif c in ['Sharpe','mean_rank']:v=f'{v:.3f}'
            elif c=='fees':v=f'{v:,.2f}'
            vals.append(str(v))
        out.append('| '+' | '.join(vals)+' |')
    return '\n'.join(out)
def plot():
    os.environ['MPLCONFIGDIR']=str(H/'.mpl_cache')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for year in [2024,2025]:
        fig,ax=plt.subplots(figsize=(11,4.5))
        paths={'Frozen DIV':[V6/'accounts'/f'DIV_{s}_{year}_annual' for s in [20261004,20261005]],
          'Final feasible gate':[FIX/'accounts'/f'D_GATE_{s}_{year}_annual' for s in [20261004,20261005]],
          'Historical distribution':[H/'accounts'/f'HIST_0_{year}_annual']}
        for label,folders in paths.items():
            arrays=[]
            for folder in folders:
                rows=json.loads((folder/'rounds.json').read_text());arrays.append([1e6]+[r['end_nav'] for r in rows])
            ax.plot(np.mean(arrays,axis=0),label=label)
        ax.axhline(1e6,color='grey',lw=.6);ax.legend();ax.set_ylabel('NAV (USD)');ax.set_xlabel('Scheduled research round')
        ax.set_title(f'{year}: net of fees; seed mean is a visualization, not an ensemble account');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(H/f'policy_effect_{year}.png',dpi=160);plt.close(fig)
def main():
    annual=pd.read_csv(H/'annual_means.csv');fixed=pd.read_csv(FIX/'annual_means.csv');short=pd.read_csv(FIX/'short_means.csv')
    audit=pd.read_csv(H/'projection_feasibility.csv');neg=audit.query("category=='CONCENTRATION_CORRECTION' and negative_final_gain")
    n=int(neg.hold_feasible.sum());assert n==164
    edge=pd.read_csv(H/'cash_start_edge_totals.csv');prediction=pd.read_csv(H/'prediction_means.csv')
    effects=fixed[fixed.candidate.isin(['DIV','D_GATE','B1','HIST','HIST_GATE'])]
    components=annual[annual.candidate.isin(['DIV','HIST','D_MEAN_HIST_RESID','HIST_MEAN_D_RESID','D_FLAT_MEAN'])]
    rank=short[short.candidate.isin(['B0','DIV','D_GATE','HIST','HIST_GATE'])]
    ver=[json.loads((root/'verification.json').read_text()) for root in [H,FIX]]
    execution={'new_fits':0,'new_accounts':sum(v['accounts'] for v in ver),'new_neural_inferences':0,
      'generated_seed_specific_diagnostic_distributions':3514,'new_LLM_calls':0,'workers':0,'real_submissions':0,
      'account_rounds':sum(v['rounds'] for v in ver),'max_NAV_error':max(v['max_NAV_error'] for v in ver),
      'LP_solves_including_initial_numerical_check':2008}
    write('study_summary.json',{'utc':now().isoformat(),'conclusion':'KEEP_FROZEN_DIV; final feasible gate not adopted; next scientific target is absolute mean forecasts under costs and diversification',
      'execution':execution,'all_original_files_unchanged':True,'confirmed_final_profit_inconsistency_days':n,
      'diagnostic_scope':'No new model fit; only fixed forecast components and one policy intervention',
      'no_claim_of_fresh_holdout':True,'no_claim_of_full_model_reproduction':True})
    plot()
    text=f'''# v6 DIV의 예측과 투자 정책 효과 분리 결과

**기존 v6는 보존합니다. 최종 비중 재검사 한 가지를 실제 가상매매했지만, 단기 평균순위가 두 연도 모두 악화돼 채택하지 않습니다. 다음 연구 대상은 비용·분산 제약 아래에서 투자 가능한 절대 수익률 평균 예측입니다. 단순히 문턱을 낮추거나 새 모델을 섞을 근거는 아닙니다.**

이번 점검은 새 예측 모델을 여러 개 학습한 연구가 아닙니다. 저장된 Diffolio 표본을 재사용해 평균·공동 잔차를 분리했고, 하나의 판단 과정만 바꿔 검증했습니다. 실제 새 계좌 {execution['new_accounts']}개, 검산 {execution['account_rounds']:,}라운드입니다. 새 fit·신경망 추론·LLM·worker·대회 제출은 모두0입니다.

## 확인한 의사결정 문제

기존 과정은 `Diffolio 공동 수익률100×30 → 비용 포함 최적화 → 목표 변화25% 반영 → 수익성 검사 → 분산 제한 적용 → 규정 검사 → 매매`입니다. 마지막 분산 조정 뒤 수익성을 다시 검사하지 않습니다.

2024·2025 × 두 seed의 일별 결정1,004개 중 분산 조정 뒤 예상 순 로그수익 개선이 음수인 결정은416개였습니다. 그중 **{n}개는 기존 보유 비중이 이미 단일종목30% 상한과 v6 내부 상위3종목50% 분산 제한을 만족했습니다.** 즉 이 경우에는 거래 없이 보유해도 제약을 지켰는데, 최종 목표가 모델 자신의 수익성 판단에서는 보유보다 불리했습니다. 계산은 이미 주어진 예측을 이용하며 실현 수익률을 넣지 않았습니다.

416개 모두를 구현 오류라고 부르지 않습니다. 기존 비중이 제약을 어겼다면 수익보다 위험 감소를 우선할 수 있습니다. 상위3종목50%는 v6 자체 투자 정책이고 대회 단일종목 상한과 구분합니다. 주가 변동으로 기존 비중이30%를 넘은 경우도 존재했습니다.

`policy_daily_audit.csv`, `policy_category_totals.csv`, `projection_feasibility.csv`에 거래 원인·비용·예상 이익을 남겼습니다. 분산 조정을 생략한 하루짜리 그림자 계산은 실제 이전 보유 상태에서 시작합니다. 이것을 합한 수치는 전체 기간의 대안 NAV 경로가 아니며, 별도 전략 수익률로 표시하지 않았습니다. 추가 분산이 항상 수수료를 늘리는 것도 아니었습니다.

## 한 가지 수정과 실제 비용 후 결과

수정한 과정은 최종 목표와 **기존 보유를 제약에 맞게 최소 조정한 대안**의 예상 비용 후 로그효용을 비교합니다. 기존 비중이 제약을 만족하면 보유가 대안입니다. 위반하면 필요한 분산 조정을 유지합니다. 위험 신호에서 전량 현금 전환도 유지합니다. 예측값·seed·문턱·거래비용·일별 주기·25% 반영·종목 제약은 바꾸지 않았습니다.

{table(effects,['year','candidate','CR','Sharpe','MDD','turnover','fees','exposure'])}

DIV·D_GATE는 두 seed의 지표 산술 평균입니다. HIST는 독립 모델이 아니라 당시까지 관측 가능한63개 공동 수익률을 이용한 단일 고정 분포입니다. 평균 NAV 그림을 하나의 앙상블 계좌로 해석하지 않습니다.

**수정은 비용과 MDD를 줄였지만, 주식 노출도 크게 줄여 수익률·Sharpe를 악화시켰습니다.** 2025년 평균 주식 노출은43.70%→20.94%, 수수료는9,437.80→4,722.21달러입니다. 비용 감소가 금융 개선을 보장하지 않았습니다. 2024년 seed04 수정본은 현금만 유지해0%였고 seed05는-0.614%였습니다. 2025년 seed04는3.091%, seed05는12.776%입니다. 좋은 seed만 선택하지 않았습니다.

seed05만 보면2025년에는 원래11.448% / Sharpe1.341 / MDD5.535% / turnover0.389%에서 수정12.776% / 1.579 / 3.806% / 0.254%로 네 지표 모두 개선됐습니다. 그러나2024년 수익률은3.723%→-0.614%로 낮아졌고,2025년 단기 평균순위도4.031→4.469로 악화됐습니다. 연간 결과 한 부분만 골라 수정본을 채택하지 않습니다.

### 같은9개 비교군 안의 단기 네 지표 순위

각 연도의1·4·7·10월 첫15거래일 계좌를 비교했습니다. 수익률·Sharpe는 높을수록, MDD·전체 라운드 평균 turnover는 낮을수록 좋고 지표 동률은 평균순위입니다. 비교군은 현금·매수보유·일별 동일비중·31개 동일비중·단순추세·DIV·HIST·D_GATE·HIST_GATE입니다.

{table(rank,['year','candidate','mean_rank','CR','Sharpe','MDD','turnover'])}

낮은 평균순위가 좋습니다. 수정본은 두 연도 모두 DIV보다 나빴습니다. 이9개 비교군의 순위 숫자를 이전8개·이번 구성 분리10개 비교군의 숫자와 직접 비교하면 안 됩니다. 실제 대회 순위 예측도 아닙니다.

## 예측 평균과 불확실성을 분리한 결과

- HIST: 과거63개 공동 수익률의 평균과 잔차를 사용합니다.
- D_MEAN_HIST_RESID: Diffolio의 종목별 **산술 평균을 정확히 유지**하고, 공동 잔차만 과거 분포로 바꿉니다.
- HIST_MEAN_D_RESID: 평균만 과거 분포로 바꾸고 Diffolio 공동 잔차는 유지합니다.
- D_FLAT_MEAN: Diffolio 전체 종목 평균은 유지하되30종목의 평균을 모두 같게 만듭니다. 잔차는 유지합니다.

같은 투자 정책·위험 신호·비용·계좌 엔진을 사용했습니다. 중간 수익률 표본을 양수로 밀거나 -100% 이하를 잘라내지 않았습니다. 네 구성의 seed별 공동 분포3,514개를 생성했고 모두 유한하며 -100%보다 컸습니다. 예측과 공동 잔차의 분해가 의도한 평균을 유지하는지도 검사했습니다.

{table(components,['year','candidate','CR','Sharpe','MDD','turnover'])}

**2025년에는 Diffolio 평균이 과거 평균보다 금융 성과에 기여했습니다.** Diffolio 평균+과거 잔차는14.98%, 과거 평균+Diffolio 잔차는5.78%였습니다. 단순 과거 분포는4.21%입니다. 따라서 전체 예측기를 쓸모없다고 결론내릴 수 없습니다. 다만 노출과 거래 경로가 달라지므로 이 차이를 순수 종목 선택 수익으로 단정하지 않습니다.

**공동 잔차의 추가 금융 효과는 평균 효과보다 작았습니다.** 2025년 원래 DIV16.49%와 평균 유지·잔차 교체14.98%의 차이는1.51%p입니다. 2024년에도 원래 DIV8.64% 대7.32%였습니다. 과거 잔차는 CRPS와 구간 포함률을 개선했지만 수익률은 두 연도 모두 낮아졌습니다. 분포 점수 개선과 금융 개선을 구분해야 합니다.

종목별 평균 차이를 없앤 구성은 두 연도 모두 현금만 유지했습니다. Diffolio의 전체 평균이 비용 문턱보다 소극적이라는 증거이며, 이 결과 하나가 종목 순위 예측의 정확성을 증명하지는 않습니다.

예측 순위 상관은2024 약0.016~0.027, 2025 약0.031~0.033입니다. 과거 평균은2024 약0.0256, 2025 약-0.0081입니다. 같은 날을 짝지은20일 블록·500회 재표집에서2024의 예측 평균 MSE 우위는 불확실했습니다. 2025는 두 seed 모두 MSE 차이 구간이0 아래였지만, 순위 상관 우위는 seed05에서만 해당 구간이0을 벗어났습니다. 탐색적 구간이며 여러 번 본 자료의 선택 편향을 제거하는 검증이 아닙니다.

## 비용과 분산 제약 아래에서 가능한 매수 자체를 점검

수익률 평균과 기존 제약만 사용해, **현금에서 시작하는 모든 허용 비중** 중 예상 순 단순수익률의 최대값을 선형계획법으로 계산했습니다. 상위3종목 합계 제한은 보조변수로 정확히 표현했습니다. 실현 수익률은 계산에 쓰지 않았습니다. 양의 예상 순 단순수익률조차 없으면 Jensen 부등식에 따라 양의 예상 로그효용도 불가능합니다. 수치 허용범위1e-10 안의 판정이며 쌍대 상한도 검산했습니다.

{table(edge,list(edge.columns))}

2024 seed04는 위험 규칙이 매수를 허용한215일 중207일(96.3%)에, 모델이 비용과 분산 제약을 함께 만족하며 이익을 기대할 배분을 제시하지 못했습니다. 이것은 배분기의 임의 문턱을 내려서 해결할 문제가 아닙니다. **현재 평균 예측이 비용·분산 제약과 결합하면 투자 기회를 거의 부정하는 시기가 있다**는 뜻입니다. 이 상한은 현금에서 시작할 때의 모델 기대값이며, 실제 미래 시장에 투자 기회가 없다는 뜻이나 기존 보유의 매매 이득 전체에 대한 상한이 아닙니다.

## 판단과 다음 수정 대상

1. 기존 v6 DIV를 첫 결과물로 그대로 보존합니다. 이번 D_GATE는 채택하지 않습니다.
2. 계좌 엔진은 이번 오류의 원인이 아닙니다. 최종 목표를 다시 비교하도록 만드는 의사결정 수정은 논리적 근거가 있었지만 실현 금융 성과는 악화됐습니다.
3. 다음 대상은 **절대 평균 수익률 예측의 시간순 학습·검증**입니다. 시장 전체 방향과 종목별 상대수익률을 분리해 어느 쪽이 소극성을 만드는지 확인할 근거가 있습니다. 양수를 더하거나 수익이 좋았던 seed를 선택하는 수정은 하지 않습니다.
4. 종목별 평균에는2025의 추가 가치가 있고, 잔차 교체·LightGBM 단순 결합으로 안정적인 개선을 얻지 못했습니다. 전체 Diffolio를 바로 폐기하거나 새 앙상블을 먼저 붙일 결론은 아직 아닙니다.

이번 이후 새 학습이나 추가 정책 실험은 시작하지 않았습니다. 위 다음 방향은 이번 진단의 결론이며 실행 완료로 표시하지 않습니다.

## 검증·보존·재현

- 새 계좌102개(구성 분리70+원본 동일성 smoke2+정책 수정30), 모델 fit0, 새 신경망 추론0, LLM0, worker0, 실제 제출0.
- 과거 분포는63개의30종목 공동 수익률을 사용하고, 각 수익률의 종료일이 결정일보다 엄격히 이전이어야 합니다. 예:2024-01-02의 입력은2023-09-29 시작~2023-12-29 종료입니다. 당일 시가까지 끝나는 수익률은 마감 전에 알 수 없으므로 제외했습니다.
- 정답을 원시 시가에서 다시 계산해 기존 labels와 대조했고, 미래 정답 변조 시 기존 입력 불변을 검사했습니다. 마지막 날 다음 시가 정답이 없는 경우 예측 점수에서 제외했습니다. 계좌 연말 종료는 원래처럼 마지막 장마감입니다.
- 가상계좌와4지표를 별도 수식으로 검산했습니다. 새 계좌 NAV 최대 오차는{execution['max_NAV_error']:.12g}달러입니다. 같은 작업자의 별도 계산 검증이며 독립 연구원 검수로 부르지 않습니다.
- 원본 v6·보존 모델·비교군·원시 parquet 보호 해시가 유지됐습니다. 수정은 별도 폴더에만 있습니다.
- 진단용 분산 생략 그림자 계산은30% 제약을 어길 수 있어 실제 계좌 엔진이 거부했습니다. 실제 엔진은 바꾸지 않고 설명용 수식으로 분리했습니다. 금융 계좌 실행 전 오류입니다.
- 초기 재표집 코드에 seed 필터 누락을 찾아 해당 신뢰구간만 다시 계산했습니다. 계좌 성과와 예측 평균 표는 변하지 않았습니다. 수정 기록과 초안은 보존했습니다.
- 기대값 상한은 기본 정밀도 계산1,004회 후 쌍대 상한과 더 엄격한 정밀도로1,004회를 추가 확인했습니다. 총 선형계획 계산2,008회이며 모델 fit·신경망 추론과 구분했습니다.
- 시간봉 체결 가격·bar 정보 가용 시각은 기존 연구 가정입니다. Diffolio 과거 거시 자료 공개본은 완전히 검증되지 않았습니다. 2024·2025는 이미 반복 관찰한 자료이며 새 holdout이 아닙니다. 공식 서버 HOLD·최신 데이터 운영 완료로 보고하지 않습니다.

결과 폴더: `{H}` 및 `{FIX}`. 계좌·전체30종목 비중·거래·최종 판단은 각 폴더 `accounts/`와 `final_gate_decisions.csv`에서 확인할 수 있습니다.

저장 결과만 검산하는 명령(새 fit·예측·계좌·파일 변경0):

```sh
PYTHONDONTWRITEBYTECODE=1 .venv-model-comparison/bin/python experiments/div_component_audit_v1_20261005/verify_saved.py
```

![2024 비용 후 NAV]({H}/policy_effect_2024.png)

![2025 비용 후 NAV]({H}/policy_effect_2025.png)
'''
    report=R/'docs/ICAIF2026_DIV_component_audit_20261005.md';report.write_text(text)
    # Seal after reports/figures. Self manifest and runtime cache are excluded.
    for root in [H,FIX]:
        files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p.name!='final_manifest.json' and '.mpl_cache' not in p.parts}
        (root/'final_manifest.json').write_text(json.dumps({'utc':now().isoformat(),'files':files},indent=2)+'\n')
    print(report);print(json.dumps(execution,ensure_ascii=False))
if __name__=='__main__':main()
