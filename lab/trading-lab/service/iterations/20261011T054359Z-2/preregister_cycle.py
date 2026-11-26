"""이전 상충의 독립 분해와 승인 복사본을 이번 유한 실험 계약에 묶는다."""
from cycle_io import *

SEEDS = [20261010, 20261011, 20261012]

def jobs():
    rows = []
    for arm, coefficient in [('control', '0'), ('downside', '2.5')]:
        for gpu, seed in enumerate(SEEDS):
            job = f'{arm}_seed_{seed}'
            argv = ['env', f'TRADING_PROJECT_ROOT={ROOT}',
                    f'TRADING_DOWNSIDE_COEFFICIENT={coefficient}', 'PYTHONDONTWRITEBYTECODE=1',
                    str(ROOT / '.venv/bin/python'), str(LAB / 'remote-runtime/launch_job.py'),
                    '--run-id', CID, '--job-id', job, '--seed', str(seed), '--penalty', '0.001',
                    '--gpu', str(gpu), '--mode', 'fit', '--max-epochs', '40', '--max-seconds', '600',
                    '--code-dir', str(FOLDER / 'code')]
            rows.append({'arm': arm, 'seed': seed, 'job_id': job, 'gpu': gpu,
                         'downside_coefficient': float(coefficient),
                         'turnover_regularization': .001, 'command_argv': argv})
    return rows

def main():
    code = FOLDER / 'code'
    hashes = {p.name: sha(p) for p in sorted(code.glob('*.py'))}
    hashes['origin-snapshot.json'] = sha(code / 'origin-snapshot.json')
    for n in ('common_daily_replay.py', 'origin-snapshot.json', 'runtime_config.py', 'audit.py', 'launch_job.py'):
        assert sha(code / n) == sha(LAB / 'remote-runtime' / n), n
    old = FOLDER.parent / '20261011T052918Z-1'
    prior = read(old / 'hypothesis.json')
    source = LAB / 'remote-verification/cuda-graph-environment/workers/wider_policy_seed_20261010'
    inputs = prior['preregistration']['input_artifacts']
    for ref in inputs:
        assert sha(ref['path']) == ref['sha256']
    evidence = [artifact(old / 'decision.json'), artifact(old / 'paired-results.json'),
                artifact(FOLDER / 'validation-diagnostics.json')]
    evidence += [artifact(source / (n + '.json')) for n in
                 ('results', 'independent-audit', 'ledger', 'surrogate_discrepancy', 'architecture-lineage')]
    h = {'iteration_id': CID, 'status': 'research_only', 'created_at': now(),
         'hypothesis': '직전 회전율 정규화의 비용 절감에도 공통 하락 구간의 종목 보유손익이 악화했다. 같은 모델·λ=.001에서 훈련 순수익의 하방 second moment 항을 추가하면 2024 개발의 일별 하방 second moment와 최대낙폭이 각각 감소하는지 검증한다. 목적항 부재를 관측된 악화의 확정 원인으로 주장하지 않는다.',
         'failure_evidence': evidence,
         'changed_component': '양 arm의 wider DirectPortfolio·기존 mean-variance·회전율 정규화λ=.001은 고정하고 훈련 효용의 -c*mean(min(net,0)^2) 항만 c=0에서2.5로 변경한다.',
         'development_period': '2024', 'closed_test_periods': ['2025'],
         'control_set': ['동일 wider 모델·λ=.001·하방계수0', '30종목+현금 균등 equal31', '현금'],
         'seeds': SEEDS, 'budget': {'max_epochs': 40, 'max_seconds': 600, 'max_gpus': 3, 'max_jobs': 6},
         'execution_plan': jobs(),
         'preregistration': {'status': '사전등록 확정·실행 전', 'primary_seed': SEEDS[0], 'primary_arm': 'downside',
             'formula': 'net=sum(weights*returns)-.001*turnover; utility=mean(net)-2.5*var(net)-.001*mean(turnover)-c*mean(min(net,0)^2)',
             'coefficient_basis': 'c=2.5는 기존 GAMMA/2를 사전 고정한 하나의 비교값이다. 최적계수 탐색은 없다.',
             'training': prior['preregistration']['training'], 'development': prior['preregistration']['development'],
             'initialization': '세 시드별 새 초기화. 양 arm 구조·초기 state·optimizer 동일. 이전 checkpoint 재사용 없음.',
             'unit': 'fraction', 'downside_second_moment_unit': 'fraction^2', 'evaluation_fee': .001, 'initial_nav_usd': 1000000,
             'gpu_memory_max_mib_per_device': 24576,
             'gpu_memory_peak_measurement': '실측이 없으면 null. 물리 GPU 총 메모리와 구분한다.',
             'validation_check_epochs': [5, 10, 20, 30, 40],
             'checkpoint_selection': prior['preregistration']['checkpoint_selection'],
             'prediction_1': '대응 세 시드 모두 251개 2024 exact open-to-open 순수익 r=nav_after_period/nav_before-1의 mean(min(r,0)^2)가 감소한다. 차이는 1e-12보다 커야 한다.',
             'prediction_2': '대응 세 시드 모두 동일 intraday close/open valuation_points의 최대낙폭이 감소한다. 차이는 1e-12보다 커야 한다.',
             'prediction_rule': '두 예측을 독립 판정한다. 하나만 충족하면 부분 지지, 둘 다 충족할 때만 공동 예측 지지. 사후 peak 구간이나 특정 종목은 학습·선택 규칙에 넣지 않는다.',
             'performance_rule': '모든 대응 시드의 수익·Sharpe·낙폭·회전율을 공개한다. 사전 고정 대표 시드의 동일 equal31 네 지표 비열세·하나 이상 개선일 때만 improved=true이며 종합 공식 순위가 아니다.',
             'stop_conditions': ['전체 마감2026-10-11T06:13:59Z. 새 실행은 잔여900초 이상일 때만 시작한다.',
                                 '작업당40epoch·600초. 사전등록6개 외 추가 탐색 없음.',
                                 '독립 peer 검토·코드 해시·실행 계약 불일치면 실행 보류.',
                                 '원본 해시 불일치·timeout 후 잔여 worker면 후속 학습 중지. 실패·부분 결과 보존.'],
             'input_artifacts': inputs, 'code_hashes': hashes,
             'baseline_model_code': artifact(old / 'code/model_core.py'),
             'baseline_train_code': artifact(old / 'code/train.py')},
         'observations': {'drawdown_window': '2024-07-16 close부터2024-08-05 open까지이며08-05 거래는 제외한다.',
                          'stock_pnl_delta_per_peak_nav': [p['stock_pnl_fraction_delta'] for p in read(FOLDER / 'validation-diagnostics.json')['pairs']],
                          'fee_savings_per_peak_nav': [p['fee_fraction_delta'] for p in read(FOLDER / 'validation-diagnostics.json')['pairs']],
                          'cash_interpretation': '정확 구간 현금은 한 시드 감소·두 시드 증가이므로 현금 감소를 공통 원인으로 쓰지 않는다.',
                          'attribution_scope': 'q×Δprice와 fee 분해는 사후 회계 귀속이다. INTC/NVDA 기여는 설명용이며 종목별 새 설정에 쓰지 않는다.'},
         'limitations': prior['limitations'] + ['하방 second moment는 순서에 무관한 통계로 경로 의존 최대낙폭과 다르다.',
                                                '훈련 net·turnover는 보유 수수료 차이를 생략한 근사이고 평가 비용은 고정 exact 계좌다.']}
    write(FOLDER / 'hypothesis.json', h)
    write(FOLDER / 'hypothesis-preregistered.json', h)
    i = {'iteration_id': CID, 'status': 'research_only', 'hypothesis_sha256': sha(FOLDER / 'hypothesis.json'),
         'command_argv': jobs()[3]['command_argv'],
         'changed_files': [artifact(code / n) for n in ('model_core.py', 'train.py')],
         'input_artifacts': inputs, 'actual_execution': None,
         'fit_cutoffs': read(old / 'implementation.json')['fit_cutoffs'],
         'code_bundle': {'directory': str(code), 'code_hashes': hashes, 'approved_change': h['changed_component']},
         'execution_plan': jobs(), 'planned_checks': ['independent_accounting', 'period_alignment', 'metric_recalculation', 'input_cutoffs', 'preservation'],
         'execution_stage': '사전등록·실행 전', 'actual_executions': [],
         'cpu_checks': artifact(code / 'cpu-regression-checks.json'),
         'change_diff': artifact(code / 'approved-change.diff'),
         'independent_failure_diagnosis': artifact(FOLDER / 'validation-diagnostics.json')}
    write(FOLDER / 'implementation.json', i)
    write(FOLDER / 'implementation-preregistered.json', i)
    event('가설·코드 사전등록', h['hypothesis'], hypothesis=artifact(FOLDER / 'hypothesis.json'), code_hashes=hashes)
    print(json.dumps({'hypothesis_sha256': sha(FOLDER / 'hypothesis.json'), 'code_hashes': hashes}, ensure_ascii=False))

if __name__ == '__main__':
    main()
