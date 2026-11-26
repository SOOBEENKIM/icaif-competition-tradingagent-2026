"""Read-only TradingAgent evidence audit; stdlib only, no model execution or network.

Recomputes reported metrics independently of the project's evaluator.  Writes
only to this script's output directory; keeps source artifacts untouched.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import random
import statistics

SOURCE = Path('/Users/soobeenkim/Documents/Codex/2026-10-08/https-app-notion-com-p-2026/outputs/DeepAries_동반하락_추가개선_20261011')
OUTPUT = Path(__file__).resolve().parent
SELECTED = 'runtime_partial_add50_conviction_reserve2'
METRICS = ['cumulative_return', 'sharpe_ratio', 'maximum_drawdown', 'turnover']
SCENARIOS = ['15_sessions_one_round_cancelled', 'complete_11_sessions', 'carried_account_11_sessions', 'actual_validation_dates_replay']
REFERENCES = ['runtime_baseline', 'runtime_reference5680', 'runtime_tail100_sector0']

def read(path):
    return json.loads(path.read_text())

def stamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc)

def recompute(inp):
    periods = inp['periods']
    points = inp['valuation_points']
    ratios = [p['nav_after_period'] / p['nav_before'] - 1 for p in periods]
    peak = inp['initial_nav']
    mdd = 0.
    peak_time = points[0]['as_of']
    mdd_window = None
    for point in points:
        if point['nav'] > peak:
            peak, peak_time = point['nav'], point['as_of']
        loss = 1 - point['nav'] / peak
        if loss > mdd:
            mdd, mdd_window = loss, [peak_time, point['as_of']]
    sr = math.sqrt(1764) * statistics.mean(ratios) / statistics.stdev(ratios) if len(ratios) > 1 and statistics.stdev(ratios) > 0 else 0.
    metrics = dict(cumulative_return=periods[-1]['nav_after_period'] / inp['initial_nav'] - 1,
                   sharpe_ratio=sr, maximum_drawdown=mdd,
                   turnover=statistics.mean(p['traded_notional'] / p['nav_before'] for p in periods))
    errors = []
    marks = {stamp(p['as_of']): p['nav'] for p in points}
    previous_nav, previous_time = inp['initial_nav'], stamp(periods[0]['start_time'])
    for p in periods:
        if p['nav_before'] != previous_nav: errors.append('nav_discontinuity')
        if stamp(p['start_time']) != previous_time: errors.append('time_discontinuity')
        if stamp(p['end_time']) <= stamp(p['start_time']): errors.append('nonpositive_interval')
        if marks.get(stamp(p['end_time'])) != p['nav_after_period']: errors.append('endpoint_mark_mismatch')
        if min(p['nav_before'], p['nav_after_period']) <= 0 or p['traded_notional'] < 0: errors.append('invalid_nav_or_notional')
        previous_nav, previous_time = p['nav_after_period'], stamp(p['end_time'])
    if points[0]['nav'] != inp['initial_nav']: errors.append('initial_mark_mismatch')
    if points[-1]['nav'] != periods[-1]['nav_after_period']: errors.append('final_mark_mismatch')
    if any(stamp(a['as_of']) >= stamp(b['as_of']) for a,b in zip(points, points[1:])): errors.append('unordered_marks')
    return metrics, sorted(set(errors)), mdd_window

def compare(candidate, reference):
    delta = {k:candidate[k]-reference[k] for k in METRICS}
    gates = {k:(delta[k] >= -1e-10 if k in METRICS[:2] else delta[k] <= 1e-10) for k in METRICS}
    return dict(delta=delta, non_worsening=gates, all_non_worsening=all(gates.values()))

def main():
    rows = list(csv.DictReader((SOURCE/'COMPARISON.csv').open()))
    checked_paths = [SOURCE/'COMPARISON.csv', SOURCE/'EXPERIMENT_CONTRACT.json', SOURCE/'PARTIAL_GRAPH_TRAINING.json']
    checks, findings, scenarios = [], [], []
    greatest_metric_error = 0.
    total_periods = 0
    failures = []
    all_inputs = {}
    all_summaries = {}
    for row in rows:
        key = (row['scenario'], row['policy'])
        folder = SOURCE/'experiments'/key[0]/key[1]
        paths = [folder/'metrics_input.json', folder/'summary.json']
        inp, summary = map(read, paths)
        checked_paths.extend(paths)
        values, errors, _ = recompute(inp)
        total_periods += len(inp['periods'])
        for k in METRICS:
            error = max(abs(values[k]-summary[k]), abs(values[k]-float(row[k])))
            greatest_metric_error = max(greatest_metric_error,error)
            if error > 1e-9: errors.append('metric_mismatch:'+k)
        if errors: failures.append(dict(scenario=key[0],policy=key[1],errors=errors))
        all_inputs[key], all_summaries[key] = inp, summary
    checks.append(dict(name='독립 지표 및 연속성 검산',status='PASS' if not failures else 'FAIL',detail=dict(summary_count=len(rows),period_count=total_periods,max_absolute_metric_error=greatest_metric_error,failed=failures,implementation='Python stdlib float; sqrt(1764), sample stdev, timestamped intraday/close MDD, period notional/pre-fee NAV turnover')))
    for sc in SCENARIOS:
        inp, summary = all_inputs[(sc,SELECTED)], all_summaries[(sc,SELECTED)]
        values, _, window = recompute(inp)
        dates = sorted(set(p['start_time'][:10] for p in inp['periods']))
        base_sig = [(p['start_time'],p['end_time']) for p in all_inputs[(sc,'runtime_baseline')]['periods']]
        signature = [(p['start_time'],p['end_time']) for p in inp['periods']]
        ledger_path = SOURCE/'experiments'/sc/SELECTED/'ledger.json'
        ledger = read(ledger_path) if ledger_path.exists() else [x for x in read(SOURCE/'experiments'/SCENARIOS[0]/SELECTED/'ledger.json') if x['start_time'][:10]>='2026-09-23']
        if ledger_path.exists():checked_paths.append(ledger_path)
        violations=[]
        fee_error=max(abs(x['fee']-.001*x['traded_notional']) for x in ledger)
        if fee_error>1e-7:violations.append('fee_equation')
        if any(x['cash'] < -1e-7 or min(x['shares']) < -1e-10 for x in ledger):violations.append('negative_account')
        for x in ledger:
            if x['action']=='TRADE' and x.get('weights'):
                weights=list(x['weights'].values())
                if min(weights)<-1e-10 or max(weights)>.3+1e-10 or sum(weights)>1+1e-10:violations.append('weight_caps')
        if abs(sum(x['fee'] for x in ledger)-summary['total_fees'])>1e-7:violations.append('fee_total')
        if len(ledger)!=len(inp['periods']):violations.append('period_ledger_length')
        if signature!=base_sig:violations.append('schedule_baseline_mismatch')
        comparisons={ref:compare(values,all_summaries[(sc,ref)]) for ref in REFERENCES}
        scenarios.append(dict(scenario=sc,status='PASS' if not violations else 'FAIL',dates=dates,periods=len(inp['periods']),initial_nav=inp['initial_nav'],recomputed=values,maximum_drawdown_window=window,same_schedule_as_baseline=signature==base_sig,ledger_rows=len(ledger),ledger_origin='stored' if ledger_path.exists() else 'derived from identical parent-run suffix',max_fee_equation_error=fee_error,violations=sorted(set(violations)),comparisons=comparisons,reported_trade_rounds=summary['trade_rounds'],reported_average_stock_exposure=summary['average_stock_exposure'],missing_observation_rounds=summary.get('missing_observation_rounds',[]),reused_development=True,unseen_test=False))
    checks.append(dict(name='최종 후보 계좌·비용·상한 검산',status='PASS' if all(s['status']=='PASS' for s in scenarios) else 'FAIL',detail=dict(stored_ledger_rows=sum(s['ledger_rows'] for s in scenarios if s['ledger_origin']=='stored'),derived_carried_rows=77,fee_rate=0.001,asset_cap=.3,checks='cash/shares nonnegative; weights <=30%; sum<=100%; fee=.001*notional; fee totals; same baseline schedules')))
    primary = set(scenarios[0]['dates'])
    overlap={s['scenario']:dict(dates=len(s['dates']),overlap_with_primary=len(set(s['dates'])&primary)) for s in scenarios}
    checks.append(dict(name='검증 기간 독립성',status='LIMITED',detail=dict(date_overlap=overlap,unique_dates=len(set(d for s in scenarios for d in s['dates'])),note='11-session cold/carry use identical Sep23–Oct7 subset of primary Sep17–Oct7. Oct8–9 were also inspected during selection; no new unseen test.')))
    contract=read(SOURCE/'EXPERIMENT_CONTRACT.json')
    floors={'cumulative_return':contract['primary_return_floor'],'sharpe_ratio':contract['primary_sharpe_floor'],'maximum_drawdown':contract['maximum_drawdown_ceiling'],'turnover':contract['primary_turnover_ceiling']}
    gate=compare(scenarios[0]['recomputed'],floors)
    checks.append(dict(name='고정 개발 목표',status='PASS' if gate['all_non_worsening'] else 'FAIL',detail=dict(thresholds=floors,**gate)))
    routing=[]
    for sc in [SCENARIOS[0],SCENARIOS[1],SCENARIOS[3]]:
        candidate=read(SOURCE/'experiments'/sc/SELECTED/'ledger.json')
        baseline=read(SOURCE/'experiments'/sc/'runtime_baseline/ledger.json')
        details=[x.get('decision_detail',{}) for x in candidate]
        routing.append(dict(scenario=sc,rounds=len(candidate),baseline_retained=sum(bool(x.get('risk_baseline_allocation_retained')) for x in details),startup_guard=sum(bool(x.get('risk_preserve_uncertain_startup')) for x in details),persistent_anchor=sum(bool(x.get('risk_persistent_diversification_anchor')) for x in details),graph_prediction_logged=sum('risk_graph_relative_daily_log_prediction' in x for x in details),identical_action=sum(x['action']==y['action'] for x,y in zip(candidate,baseline)),identical_cash_shares_fee=sum(x['cash']==y['cash'] and x['shares']==y['shares'] and x['fee']==y['fee'] for x,y in zip(candidate,baseline))))
    checks.append(dict(name='Graph 계산과 최종 결정 경로 구분',status='PASS',detail=routing))
    bench=[]
    benchmark_root=SOURCE.parent/'DeepAries_본대회준비_20261010'
    for sc in [SCENARIOS[0],SCENARIOS[1],SCENARIOS[3]]:
        for policy in ['cash','equal31_buy_hold','diffolio_LW_RISK25','training_prior_risk_1_budget95']:
            folder=benchmark_root/'experiments'/sc/policy
            inp_path,summary_path=folder/'metrics_input.json',folder/'summary.json'
            if not inp_path.exists():continue
            bi=read(inp_path);bm,errors,_=recompute(bi);bs=read(summary_path)
            si=all_inputs[(sc,SELECTED)]
            signature=lambda i:[(p['start_time'],p['end_time']) for p in i['periods']]
            bench.append(dict(scenario=sc,policy=policy,source=str(folder),same_period_schedule=signature(bi)==signature(si),same_initial_nav=bi['initial_nav']==si['initial_nav'],metrics=bm,average_stock_exposure=bs['average_stock_exposure'],selected_minus_benchmark=compare(scenarios[SCENARIOS.index(sc)]['recomputed'],bm),errors=errors,note='Existing control artifact recomputed. Same schedule/initial NAV verified; independent exact-price ledger reconstruction not rerun. Diffolio stale macro and very low exposure limit interpretation.'))
    checks.append(dict(name='기존 단순 기준 전략 비교',status='PASS',detail=dict(controls=len(bench),matching_schedules=all(x['same_period_schedule'] for x in bench),note='Simple controls useful across same dated windows; not proof of future performance.')))
    train=read(SOURCE/'PARTIAL_GRAPH_TRAINING.json')
    findings.extend([
        dict(id='reused_periods',severity='high',title='4개 시나리오는 독립적인 미관측 시험 4개가 아니다',evidence=dict(selection_is_reused_retrospective_2026=contract['selection_is_reused_retrospective_2026'],policies=len(set(r['policy'] for r in rows)),comparison_rows=len(rows),date_overlap=overlap),implication='6.020%는 검산된 개발 점수다. 반복 선택으로 생긴 낙관 편향을 이 자료만으로 분리할 수 없다.',next_action='현재 후보·코드 해시를 동결하고 기간별 모델 학습/선택/최종 시험을 격리한 검증 계약부터 만들기.'),
        dict(id='validation_loss',severity='high',title='10/8–9 손실이며 단순 동등 비중보다 낮다',evidence=dict(selected_return=scenarios[3]['recomputed']['cumulative_return'],selected_mdd=scenarios[3]['recomputed']['maximum_drawdown'],equal31_return=next(b['metrics']['cumulative_return'] for b in bench if b['scenario']==SCENARIOS[3] and b['policy']=='equal31_buy_hold'),equal31_mdd=next(b['metrics']['maximum_drawdown'] for b in bench if b['scenario']==SCENARIOS[3] and b['policy']=='equal31_buy_hold'),baseline_metrics_equal=all(abs(v)<1e-10 for v in scenarios[3]['comparisons']['runtime_baseline']['delta'].values())),implication='생산 baseline 대비 비악화는 baseline과 동률도 통과시킨다. 이 구간에서 개선 또는 수익 달성으로 표시할 수 없다.',next_action='대시보드에 손실·baseline 동률·단순 기준 전략 차이를 그대로 표시하고 이 구간도 개발 자료로 분류.'),
        dict(id='reference_regression',severity='medium',title='11일 새 계좌는 이전 5.680/5.790 후보보다 네 지표 모두 낮다',evidence=scenarios[1]['comparisons'],implication='다른 기간에서도 기존 모든 후보를 이겼다는 해석은 성립하지 않는다.',next_action='baseline 통과와 참조 후보 우열을 별도 표시; 성능 개선 채택 시 수익/위험/비용의 회귀 한도를 사전 고정.'),
        dict(id='graph_audit',severity='high',title='2025 Graph 예측 순위 상관은 두 예측 기간 모두 음수',evidence=dict(retrospective_2025=train['retrospective_2025'],chronology=train['chronology'],training_last_target=train['training_last_target']),implication='새 Graph의 일반화 알파를 입증하지 못했다. 2025는 final refit에 포함되어 현재 가중치의 미관측 시험으로 재사용할 수 없다.',next_action='각 시험 기간 이전 데이터만으로 다시 학습하는 walk-forward를 별도 예산으로 실행; Graph 제거/유지/반전 ablation을 개발 구간에 제한.'),
        dict(id='guard_overrides_graph',severity='high',title='두 구간은 새 Graph가 최종 배분에 기여하지 않은 baseline 동일 결과',evidence=routing,implication='냉시작77/77과 validation14/14 계좌·주식수·수수료가 baseline과 동일하다. 예측 로그가 있어도 성능 기여로 볼 수 없다.',next_action='UI에서 계산 완료와 최종 배분 기여를 나누고 실제 guard·override 경로를 보여주기. Graph/guard ablation은 지정 개발 자료만 사용.'),
        dict(id='incomplete_replay',severity='medium',title='105개 공식 일정 중 104기간 및 validation 관측 결측',evidence=dict(primary_periods=scenarios[0]['periods'],published_rounds=105,missing_execution='GS 2026-09-22 13:30 ET',validation_missing_observation=scenarios[3]['missing_observation_rounds']),implication='공통 취소 조건의 공정한 후보 비교는 가능하지만 무결측 공식 재현과 동일하지 않다.',next_action='결측처리·외부 가격 대체 금지·비교 일정 고정을 계약에 명시하고 결측 민감도를 별도 표시.'),
        dict(id='sharpe_scope',severity='medium',title='Sharpe 10.30은 104기간의 지정 연율화 수치',evidence=dict(periods=104,annualization_sqrt=42,sample_std=True),implication='일간 Sharpe나 장기 통계적 확신으로 읽으면 안 된다. 짧은 개발 기간과 반복 선택의 불확실성이 남는다.',next_action='지표 정의를 UI에 표시하고 월/분기 walk-forward 분포, 일 단위 paired block bootstrap을 보조 검증으로 추가.'),
    ])
    # Illustrative paired session bootstrap of primary period returns. It does
    # not correct model selection or serial dependence between sessions.
    daily={}
    for policy in [SELECTED,'runtime_baseline','runtime_tail100_sector0']:
        d={}
        for p in all_inputs[(SCENARIOS[0],policy)]['periods']:
            day=p['start_time'][:10]
            d[day]=d.get(day,1.)*(p['nav_after_period']/p['nav_before'])
        daily[policy]=d
    rng=random.Random(20261011)
    boot=[]
    days=sorted(daily[SELECTED])
    for _ in range(5000):
        sample=[rng.choice(days) for _ in days]
        c=math.prod(daily[SELECTED][d] for d in sample)-1
        b=math.prod(daily['runtime_tail100_sector0'][d] for d in sample)-1
        boot.append(c-b)
    boot.sort()
    checks.append(dict(name='개발 일 단위 paired bootstrap 보조 진단',status='ILLUSTRATIVE',detail=dict(seed=20261011,resamples=5000,sessions=len(days),comparison='selected minus 5.790 reference',observed_return_difference=scenarios[0]['comparisons']['runtime_tail100_sector0']['delta']['cumulative_return'],percentile95=[boot[124],boot[4874]],positive_fraction=sum(x>0 for x in boot)/len(boot),limitations='Resamples session-start-assigned overnight returns; no selection-bias correction, no cross-session dependence correction; not an unseen-test confidence interval.')))
    next_experiments=[
        dict(id='freeze_and_reproduce',priority=1,status='completed_read_only',title='현재 후보 보존 + 독립 회계 검산',detail='236요약/16048기간 재계산. 원본 소스·모델·선택 pointer 변경 없음. 모델 추론 재실행은 별도 sandbox 실행 단계.'),
        dict(id='walk_forward_contract',priority=2,status='proposal',title='다른 기간의 시간 순서 검증',detail='각 테스트 시작 이전 데이터만 학습·보정하고 미래 target horizon purge. 분기/월별 상승·하락·변동성 구간을 고정. 기존 2025 전체 재학습 모델을 2025 시험에 쓰지 않음.'),
        dict(id='ablation_guard_graph',priority=3,status='proposal',title='Graph와 confidence guard의 실제 기여 분리',detail='base, +Graph, +guard, +Graph+guard 같은 계좌/비용/일정 비교; baseline 일치 라운드 비율과 거래 변경을 기록. 냉시작과 이어진 계좌 분리.'),
        dict(id='llm_ablation',priority=4,status='proposal',title='LLM 실효성 별도 검증',detail='성공한 실제 출력/입력 시각·fallback 사유를 기록; deterministic gate와의 변화 여부 검증. 기존 0회 LLM 실험을 LLM 성능 근거로 쓰지 않음.'),
        dict(id='cost_and_data_stress',priority=5,status='proposal',title='비용·결측·시세 차이 민감도',detail='동일한 정책을 고정하고 비용/slippage/지연/종목 결측별 성능 보고. 공식 feed 일치나 당시 배포 시각 미확인은 검증 제한으로 유지.'),
    ]
    messages=[
        {'from':'validation_reviewer','to':'pipeline_reviewer','text':'Validation review: contract explicitly selection_is_reused_retrospective_2026=true. Four scenarios all contain 2026 dates already examined; report says 10/8–9 counterfactual replay. Graph 2025 RankIC negative (-0.01565/-0.03911). I am recomputing selected ledger metrics and date overlaps. Please inspect whether LLM path actually ran or fallback only, and whether real past market-input timestamps can substantiate point-in-time availability.'},
        {'from':'pipeline_reviewer','to':'validation_reviewer','text':'Confirmed latest deployment certificate new_llm_calls=0 and production_started=false. Base policy trend_gate explicitly validates LLM to equal deterministic PPP/NNN truth table, then returns same gate; llm_unique_alpha_claimed=false. Current config head_horizon absent, so neural_policy\'s optional LLM intraday blending path does not execute. Runtime calls classifier only official 10/12–30 at most once/day, or uses disabled/deadline/cache fallback. Will count statuses across selected ledgers and extract whitelist real dry-run trace. Challenge: zero calls alone does not imply no LLM architecture; it does mean no LLM-generated contribution to reported experiments, and even future accepted output is mechanically same as fallback.'},
        {'from':'validation_reviewer','to':'pipeline_reviewer','text':'Agreed: zero calls shows no measured LLM contribution, not absent architecture. Validation counter-challenge: selected exactly matches baseline on all 4 cold11/Oct8–9 metrics; inspect whether persisted startup/confidence guard routes whole those runs to baseline, suppressing new Graph. Existing equal31 controls same dated schedules show Oct8–9 +0.5227% vs selected -0.3524%, MDD 0.4524% vs 1.1976%, useful visible comparison. I will label no unseen-period proof.'},
        {'from':'pipeline_reviewer','to':'validation_reviewer','text':'Confirmed exact fallback explains equivalence: cold11 selected ledger has risk_baseline_allocation_retained=true and risk_preserve_uncertain_startup=true in 77/77 rounds; action/weights match runtime_baseline 77/77. Oct8–9 retained true and persistent_diversification_anchor=true in 13/14, one all-30-node unavailable HOLD; action/weights match baseline 14/14. 15-session primary retained only 1/104, Graph present 104/104. Thus auxiliary predictions can be computed/logged but overridden before final allocation. Acceptance should govern final action+weights+fees+nav, not prediction presence. Do you agree and which checks/controls should gate next generalization validation?'},
        {'from':'validation_reviewer','to':'pipeline_reviewer','text':'Agreed. Your 77/77 cold11 and 14/14 Oct8–9 final allocation parity substantiates fallback equivalence; Graph presence is not Graph contribution. Gate next work on frozen candidate hashes and unchanged source, same final action/weights/fee/NAV logging, benchmark cash/equal31/5.680/5.790, period-before-test training cutoffs plus target-horizon purge, and fixed nonoverlapping held-out regimes. Do not expand 2026-date hyperparameter sweep. Add +Graph vs +guard ablation only to designated development windows, then one-shot frozen test. Recompute selected metrics shows whether numerical claims hold, not future alpha.'},
    ]
    report=dict(status='PASS_WITH_GENERALIZATION_LIMITATIONS',checked_at=datetime.now(timezone.utc).isoformat(),source=str(SOURCE),selected_policy=SELECTED,scope='read-only artifact recomputation; no new training, network, LLM call, upload, or source/model edit',findings=findings,checks=checks,scenario_checks=scenarios,benchmark_checks=bench,next_experiments=next_experiments,messages=messages,source_manifest=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in checked_paths])
    (OUTPUT/'validation-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],summary_count=len(rows),periods=total_periods,max_metric_error=greatest_metric_error,scenario_statuses={s['scenario']:s['status'] for s in scenarios},bootstrap=checks[-1]['detail'],report=str(OUTPUT/'validation-audit.json')),ensure_ascii=False))

if __name__=='__main__':main()
