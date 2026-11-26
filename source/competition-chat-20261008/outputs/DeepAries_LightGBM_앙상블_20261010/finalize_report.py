"""Evidence-only report; no promotion merely for a higher primary return."""
from pathlib import Path
import csv,json,hashlib,datetime,collections
import numpy as np,pandas as pd
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
SCENARIOS=['15_sessions_one_round_cancelled','complete_11_sessions','carried_account_11_sessions','actual_validation_dates_replay']
KEYS=['cumulative_return','sharpe_ratio','maximum_drawdown','turnover']

def main():
    result=json.loads((ROOT/'COMPARISON_ALL.json').read_text());contract=json.loads((ROOT/'EXPERIMENT_CONTRACT.json').read_text())
    assert len(result['comparisons'])==4*len(contract['variants'])
    train=json.loads((ROOT/'TRAINING_RESULTS.json').read_text());rank=json.loads((ROOT/'TRAINING_RANK_RESULTS.json').read_text())
    rows=list(result['comparisons'])
    for row in rows:
        if row['scenario']=='carried_account_11_sessions':
            ledger=json.loads((ROOT/'experiments/15_sessions_one_round_cancelled'/row['policy']/'ledger.json').read_text())
            selected=[x for x in ledger if x['start_time'][:10]>='2026-09-23']
            row['average_stock_exposure']=float(np.mean([1-x['cash']/(x['nav_before']-x['fee']) for x in selected]))
    for s in SCENARIOS[:2]+SCENARIOS[3:]:
        for v in ['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95']:
            rows.append(json.loads((ROOT/'experiments'/s/v/'summary.json').read_text()))
    fields=['scenario','policy']+KEYS+['average_stock_exposure','total_fees','trade_rounds','all_four_non_worsening']
    with (ROOT/'ALL_MODELS_COMPARISON.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    coverage=collections.Counter()
    for p in (ROOT/'private/aligned_features').glob('*.json'):
        d=json.loads(p.read_text())['features'];coverage[d['aligned_status']+':'+d.get('aligned_reason','exact_window')]+=1
    representative='runtime_ensemble05_agent'
    ledger=json.loads((ROOT/'experiments/15_sessions_one_round_cancelled'/representative/'ledger.json').read_text())
    base=json.loads((ROOT/'experiments/15_sessions_one_round_cancelled/runtime_baseline/ledger.json').read_text())
    byrid={r['round_id']:r for r in base};px={}
    data=Path('/Users/soobeenkim/Projects/ICAIF2026/data_preparation/mock_2026_15sessions_20260917_20261007/twelvedata_user_runs/20261008T081847404121Z_collect/evaluation_future_pricestore/exactexecutionpanel.jsonl')
    for line in data.read_text().splitlines():
        d=json.loads(line)
        if d['status']=='success':px.setdefault(d['round_id'],{})[d['symbol']]=d['price_open_1m']
    symbols='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
    days=sorted({rid[5:15] for rid in px});fp=[];tp=[];truth=[]
    for row in ledger:
        detail=row['decision_detail'];rid=row['round_id'];day=rid[5:15]
        if 'ensemble_tree_predictions' not in detail or days.index(day)+1>=len(days):continue
        target='mock-'+days[days.index(day)+1]+rid[15:]
        if len(px.get(rid,{}))!=30 or len(px.get(target,{}))!=30:continue
        y=np.log(np.array([px[target][s] for s in symbols])/np.array([px[rid][s] for s in symbols]));y-=y.mean()
        b=np.array(byrid[rid]['decision_detail']['predicted_returns']);b-=b.mean()
        fp.append(b);tp.append(detail['ensemble_tree_predictions']);truth.append(y)
    a,b,y=map(np.asarray,[fp,tp,truth])
    def ic(p):
        pr=rankdata(p,axis=1);yr=rankdata(y,axis=1);pr-=pr.mean(1,keepdims=True);yr-=yr.mean(1,keepdims=True)
        return float(np.mean((pr*yr).sum(1)/np.maximum(1e-12,np.sqrt((pr*pr).sum(1)*(yr*yr).sum(1)))))
    diag=dict(period='reused Sept17-Oct7 2026; next-session same-time targets; valid aligned forecast rows only',events=len(y),baseline_rankic=ic(a),lightgbm_rankic=ic(b),forecast_correlation=float(np.corrcoef(a.ravel(),b.ravel())[0,1]),error_correlation=float(np.corrcoef((a-y).ravel(),(b-y).ravel())[0,1]),baseline_centered_rmse=float(np.sqrt(np.mean((a-y)**2))),lightgbm_centered_rmse=float(np.sqrt(np.mean((b-y)**2))),unseen_validation=False,account_outcome_prices_entered_agent=False)
    (ROOT/'COMPLEMENTARITY_DIAGNOSTIC.json').write_text(json.dumps(diag,indent=2)+'\n')
    preserved=json.loads((ROOT/'BASELINE_PRESERVATION.json').read_text());old=Path(preserved['path'])
    assert all(hashlib.sha256((old/n).read_bytes()).hexdigest()==h for n,h in preserved['files_sha256'].items())
    assert hashlib.sha256((WS/'outputs/ACTIVE_CANDIDATE.json').read_bytes()).hexdigest()==preserved['active_candidate_sha256']
    gate=dict(comparison_complete=True,checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),qualification_rule='All four metrics nonworsening in all four scenarios,15-day return floor and one strict improvement',qualified=result['metric_qualified_candidates'],deployment_allowed=False,active_runtime=json.loads((WS/'outputs/ACTIVE_CANDIDATE.json').read_text())['selected_runtime'],preserved_version_unchanged=True,official_uploads=0,new_external_llm_calls=0,verification=json.loads((ROOT/'VERIFICATION.json').read_text()),source_coverage=dict(coverage),variants=len(contract['variants']),scenario_comparisons=len(rows),training_results= 'TRAINING_RESULTS.json and TRAINING_RANK_RESULTS.json')
    if gate['qualified']:raise RuntimeError('Qualified candidate requires deployment integration and review before this report can finalize')
    (ROOT/'DEPLOYMENT_GATE.json').write_text(json.dumps(gate,indent=2)+'\n')
    lines=['DeepAries + LightGBM 앙상블 및 agent 개선 검증 결과',gate['checked_at'],'',
           '판정: 구현·오프라인 비교를 완료했지만 모든 교체 조건을 만족한 개선 후보는 0개입니다. 기존 4.995951031% 본대회 버전과 ACTIVE_CANDIDATE.json은 보존했습니다.',
           '실험 폴더는 연구용입니다. 여기서 본대회 운영을 시작하지 마세요. 기존 본대회 실행 순서는 변경하지 않았습니다.',
           '', '실제로 수행한 내용',
           'LightGBM4.7.0: 수익률 회귀와 Lambdarank 순위 모델, 각각3설정×2seed. 2021~2023 학습,2024 설정 선택·크기 보정,2024까지 재학습 후2025 회고 평가,2025까지 최종 재학습.2026 정답으로 학습하지 않았습니다.',
           '입력66개: 완성30분봉 수익률·범위·거래량·나이·라운드,10개 종목 메타 지표,시장 집계,완료 일봉1/5/20일 요약,종목ID. 예측: 다음 거래일 같은 :30 시각의 종목 상대 로그수익률. 앙상블 직전 단순수익률로 변환합니다.',
           'DeepAries의 시장 평균 예측을 유지한5/10/25% 혼합,측정된 LightGBM 신호를 추가하는25/50/100% 방식,seed 불일치·신뢰도로 신호를 제한하고 비용 후 효용을 확인하는 agent,기존 판단보다 두 예측에서 모두 나을 때만 변경하는 agent를 비교했습니다.',
           f"기존 버전 포함 {len(contract['variants'])}개 설정×4구간. 현금·동일비중·Diffolio·통계전략의3구간 비교도 완료. 총{len(rows)}개 요약표.",
           '매 라운드 재판단. 하루1회 거래 강제 규칙 없음. 비용 매수·매도 각각0.1%,직전 실제 보유량 및 비용 차감 후NAV 방정식으로 계산. 기존 배분 한도·상한·현금 상태·결측 처리 동일.',
           '', '대표 비교: 수익률/샤프/최대낙폭/회전율(수익률·낙폭·회전율은 %)',]
    for scenario in SCENARIOS:
        lines.append(scenario)
        for variant in ['runtime_baseline',representative]:
            d=next(x for x in rows if x['scenario']==scenario and x['policy']==variant)
            lines.append(f"  {variant}: {d['cumulative_return']*100:.6f}% / {d['sharpe_ratio']:.6f} / {d['maximum_drawdown']*100:.6f}% / {d['turnover']*100:.6f}%; 평균 주식노출 {d.get('average_stock_exposure',float('nan'))*100:.4f}%")
    lines+=['','해석',
            '5% 혼합+agent는15일 수익률이 높아졌지만 최대낙폭이 악화되어 탈락했습니다.11일 현금 초기화 구간은4개 지표 모두 개선했으나,그 결과만으로 채택하지 않았습니다. 기존 판단을 보존하는 안전한 agent는 성과도 대부분 동일하여 개선으로 인정하지 않았습니다.',
            f"회귀 모델:2024 RankIC={train['selection']['selection_2024']['rankic']:.6f},2025 RankIC={train['retrospective_2025']['rankic']:.6f}. 순위 모델:2024 RankIC={rank['selection']['selection_2024']['rankic']:.6f},2025 RankIC={rank['retrospective_2025']['rankic']:.6f}. 낮은 값이며 최신 모델이라는 이유로 강한 예측력을 전제하지 않았습니다.",
            'LLM의 설정·프롬프트·연결은 기존 버전을 보존했습니다. 이번은 숫자 모델/agent만 분리한 실험이며 새 LLM 호출은0회입니다. 기존 규칙과 동등한 regime fallback으로 비교하여 LLM이 별도 수익을 만들었다고 주장하지 않습니다.',
            '', '검증과 한계',
            '완성봉·미래봉·결측·중복·잘못된OHLCV·미완료 입력 검사,재시작 판단 동일성,비중 상한,학습 정답 연도,기존 파일SHA와활성 후보 불변 검사를 통과했습니다. 모델286KB(회귀2seed),첫 판단 약0.02초이며 전체 시장 수집 시간은 이 수치에 포함되지 않습니다.',
            '15일: GS9/22r5 체결가 누락으로 모든 정책에서 같은 라운드 전체를 제외한104개 기간.11일:9/23부터77개 기간,현금 초기화와기존 계좌 이어받기를 별도 비교.사전검증2일:공식 체결·종점 가격14개 기간,10/8r2입력 없음으로 모든 정책HOLD.',
            'Diffolio 기준 전략은 기존 비교 입력을 사용하며,사전검증2일의2026거시 입력은 갱신되지 않았습니다. 같은 가격·비용의 제한된 기준 비교이며 최신Diffolio실전입력을 완전 재현한 평가로 주장하지 않습니다.',
            'LightGBM 역사적 가격은 제공 일봉 기준으로 정규화한 :30봉이며 주최 피드와 동일하다고 검증되지 않았습니다. 일부 사전검증분봉은 사후 재조회 자료라 당시 배포본임을 보증하지 못합니다. 불완전한30분 창은 대체하지 않고 기존DeepAries로 돌아갑니다.',
            '기존DeepAries는2021~2025 재학습 모델이므로2024에서 두 모델의 오차 상관을 새 검증처럼 측정하지 않았습니다.2026 비교와 추가 설정은 이미 본 자료를 사용하는 회고적 개발이며 미래 우월성을 보장하지 않습니다.',
            '', '파일',str(ROOT/'lightgbm_h7.joblib'),str(ROOT/'lightgbm_rank_h7.joblib'),str(ROOT/'candidate_policy.py'),str(ROOT/'ALL_MODELS_COMPARISON.csv'),str(ROOT/'COMPARISON_ALL.json'),str(ROOT/'VERIFICATION.json'),str(ROOT/'DEPLOYMENT_GATE.json'),
            '', '본대회: 기존 최신 버전 운영 경로와10/12 실행 명령을 그대로 유지합니다.',gate['active_runtime'],str(WS/'outputs/본대회_10월12일_실행순서.txt')]
    (ROOT/'최종_비교검증_보고서.txt').write_text('\n'.join(lines)+'\n')
    artifact_files=['train_lightgbm.py','candidate_policy.py','aligned_source.py','features.py','EXPERIMENT_CONTRACT.json','lightgbm_h7.joblib','lightgbm_rank_h7.joblib','TRAINING_RESULTS.json','TRAINING_RANK_RESULTS.json','evaluate_candidates.py','evaluate_validation.py','compare_experiments.py']
    (ROOT/'FINAL_ARTIFACT_HASHES.json').write_text(json.dumps({n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in artifact_files},indent=2)+'\n')
    print(json.dumps({k:v for k,v in gate.items() if k not in ['verification','source_coverage']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
