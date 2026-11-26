"""사전등록 전체 작업의 실제 실행 증거·동일 조건 결과를 묶는다."""
from preregister_cycle import *
import statistics

def command_proof(argv):
    found = []
    for line, raw in enumerate((FOLDER / 'codex-events.jsonl').read_text().splitlines(), 1):
        event = json.loads(raw)
        item = event.get('item', {})
        if (event.get('type') == 'item.completed' and item.get('type') == 'command_execution'
            and item.get('status') == 'completed' and item.get('exit_code') == 0
            and all(a in item.get('command', '') for a in argv)):
            found.append({'line': line, 'item_id': item['id'], 'line_sha256': hashlib.sha256(raw.encode()).hexdigest()})
    assert len(found) == 1, (argv, len(found))
    return found[0]

def pareto(m, eq):
    delta = [m['cumulative_return'] - eq['cumulative_return'], m['sharpe_ratio'] - eq['sharpe_ratio'],
             eq['maximum_drawdown'] - m['maximum_drawdown'], eq['turnover'] - m['turnover']]
    return all(x >= -1e-12 for x in delta) and any(x > 1e-12 for x in delta)

def main():
    h = read(FOLDER / 'hypothesis.json')
    rows, executions = [], []
    for job in jobs():
        d = ROOT / 'runs/remote' / CID / 'workers' / job['job_id']
        launch = ROOT / 'runs/remote' / CID / 'launches' / job['job_id']
        result, audit, state = read(d / 'results.json'), read(d / 'independent-audit.json'), read(launch / 'state.json')
        ledger = read(d / 'ledger.json')
        assert result['status'] == state['status'] == 'COMPLETED' and audit['status'] == 'PASS'
        assert result['downside_coefficient'] == result['preregister']['downside_coefficient'] == job['downside_coefficient']
        assert result['turnover_regularization'] == result['preregister']['turnover_regularization'] == .001
        expected = {n: v for n, v in h['preregistration']['code_hashes'].items() if n.endswith('.py')}
        assert result['preregister']['code_sha256'] == audit['code_sha256'] == expected
        assert audit['input_sha256']['results.json'] == sha(d / 'results.json')
        assert audit['input_sha256']['ledger.json'] == sha(d / 'ledger.json')
        ended = datetime.datetime.fromisoformat(state['updated_at'])
        started = ended - datetime.timedelta(seconds=state['elapsed_seconds'])
        execution = {'kind': 'training', 'command_argv': job['command_argv'], 'device': result['device'],
                     'started_at': started.isoformat(), 'ended_at': ended.isoformat(), 'exit_code': state['exit_code'],
                     'log': artifact(launch / 'stdout.log'), 'results': artifact(d / 'results.json'),
                     'ledger': artifact(d / 'ledger.json'), 'model': artifact(d / 'model.pt'),
                     'command_evidence': command_proof(job['command_argv']), 'launcher_pid': state['launcher_pid'],
                     'worker_pid': state['worker_pid'], 'physical_gpu': state['physical_gpu'],
                     'gpu_uuid': result['preregister']['GPU배타잠금']['gpu_uuid'],
                     'gpu_lock': result['preregister']['GPU배타잠금'],
                     'launch_state': artifact(launch / 'state.json'), 'device_smoke': artifact(d / 'device-smoke.json'),
                     'audit': artifact(d / 'independent-audit.json'),
                     'time_basis': 'wrapper 종료 UTC와 측정 elapsed_seconds에서 시작 시각 복원',
                     'arm': job['arm'], 'seed': job['seed'], 'downside_coefficient': job['downside_coefficient'],
                     'gpu_peak_memory_bytes': None}
        executions.append(execution)
        returns = [r['nav_after_period'] / r['nav_before'] - 1 for r in ledger]
        rows.append({'job_id': job['job_id'], 'arm': job['arm'], 'seed': job['seed'],
                     'metrics': result['results'][0]['validation'], 'equal31_metrics': result['results'][2]['validation'],
                     'downside_second_moment': statistics.mean(min(r, 0.)**2 for r in returns),
                     'downside_second_moment_unit': 'fraction^2',
                     'selected_epoch': result['results'][0]['selected_epoch'], 'epochs_completed': result['results'][0]['epochs_completed'],
                     'total_fees_usd': sum(r['fee'] for r in ledger),
                     'mean_cash_weight': statistics.mean(r['cash'] / (r['nav_before'] - r['fee']) for r in ledger),
                     'target_l1_change': statistics.mean(sum(abs(a-b) for a,b in zip(x['target_weights'],y['target_weights'])) for x,y in zip(ledger[1:],ledger[:-1])),
                     'fallback_count': sum(r['action'] != 'TRADE' for r in ledger),
                     'substituted_execution_count': sum(bool(r['execution_price_substituted']) for r in ledger),
                     'results': execution['results'], 'ledger': execution['ledger'], 'audit': execution['audit'],
                     'launch_state': execution['launch_state']})
    pairs = []
    for seed in SEEDS:
        control = next(r for r in rows if r['seed'] == seed and r['arm'] == 'control')
        t = next(r for r in rows if r['seed'] == seed and r['arm'] == 'downside')
        delta = {k: t['metrics'][k] - control['metrics'][k] for k in control['metrics']}
        dd = t['downside_second_moment'] - control['downside_second_moment']
        pairs.append({'seed': seed, 'metric_delta_treatment_minus_control': delta,
                      'downside_second_moment_delta': dd, 'prediction_1_met': dd < -1e-12,
                      'prediction_2_met': delta['maximum_drawdown'] < -1e-12,
                      'joint_prediction_met': dd < -1e-12 and delta['maximum_drawdown'] < -1e-12,
                      'fee_savings_usd': control['total_fees_usd'] - t['total_fees_usd'],
                      'mean_cash_weight_delta': t['mean_cash_weight'] - control['mean_cash_weight'],
                      'equal31_pareto_improved': pareto(t['metrics'],t['equal31_metrics'])})
    primary = next(r for r in rows if r['seed'] == SEEDS[0] and r['arm'] == 'downside')
    report = {'iteration_id': CID, 'status': 'COMPLETED', 'observed_at': now(), 'period': '2024',
              'evaluation_fee': .001, 'unit': 'fraction', 'rows': rows, 'pairs': pairs,
              'all_registered_jobs_completed': True, 'all_audits_passed': True,
              'prediction_1_met_all_seeds': all(p['prediction_1_met'] for p in pairs),
              'prediction_2_met_all_seeds': all(p['prediction_2_met'] for p in pairs),
              'joint_prediction_met_all_seeds': all(p['joint_prediction_met'] for p in pairs),
              'improved': pareto(primary['metrics'],primary['equal31_metrics']),
              'limitations': '2024 일별 개발 진단이다. 대표시드는사전고정20261010이며 최선시드 선택이 아니다. 각 예측과 네지표 상충을 별도 판정한다.'}
    write(FOLDER / 'paired-results.json', report)
    h['status'] = 'executed'
    write(FOLDER / 'hypothesis.json', h)
    i = read(FOLDER / 'implementation.json')
    i.update(status='executed', hypothesis_sha256=sha(FOLDER / 'hypothesis.json'),
             actual_execution=executions[3], actual_executions=executions,
             execution_stage='등록6개 CUDA학습 및 같은 bundle 감사6개 완료',
             paired_results=artifact(FOLDER / 'paired-results.json'),
             pre_execution_agent_verification=artifact(FOLDER / 'pre-execution-agent-verification.json'),
             postflight=artifact(FOLDER / 'postflight.json'))
    write(FOLDER / 'implementation.json', i)
    event('등록 작업·감사 완료', '등록된6개 CUDA학습과 같은 코드 감사6개를 완료하고 두 예측과 모든시드의 네지표를 집계했다. 가설 status 변경으로 세역할 새SHA 최종검토가 필요하다.',
          paired_results=artifact(FOLDER / 'paired-results.json'))
    print(json.dumps({'pairs': pairs, 'hypothesis_sha256': sha(FOLDER / 'hypothesis.json')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
