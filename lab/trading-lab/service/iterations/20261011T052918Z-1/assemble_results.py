"""완료된 실제 작업과 원장 비교를 묶는다. 성능에 따른 새 실행은 하지 않는다."""
from record_cycle import *
import statistics

def command_proof(argv):
    found = []
    for line, raw in enumerate((FOLDER / 'codex-events.jsonl').read_text().splitlines(), 1):
        event = json.loads(raw)
        item = event.get('item', {})
        if (event.get('type') == 'item.completed' and item.get('type') == 'command_execution'
                and item.get('status') == 'completed' and item.get('exit_code') == 0
                and all(arg in item.get('command', '') for arg in argv)):
            found.append({'line': line, 'item_id': item['id'],
                          'line_sha256': hashlib.sha256(raw.encode()).hexdigest()})
    if len(found) != 1:
        raise ValueError('실제 실행 명령의 유일한 native 증거가 필요합니다: ' + str(len(found)))
    return found[0]

def main():
    h = read(FOLDER / 'hypothesis.json')
    assert h['status'] == 'executed'
    rows, executions = [], []
    for job in jobs():
        d = ROOT / 'runs/remote' / CID / 'workers' / job['job_id']
        launch = ROOT / 'runs/remote' / CID / 'launches' / job['job_id']
        result, audit, state = read(d / 'results.json'), read(d / 'independent-audit.json'), read(launch / 'state.json')
        ledger = read(d / 'ledger.json')
        assert result['status'] == state['status'] == 'COMPLETED' and audit['status'] == 'PASS'
        assert result['turnover_regularization'] == job['turnover_regularization']
        assert result['preregister']['turnover_regularization'] == job['turnover_regularization']
        assert result['preregister']['code_sha256'] == {k: v for k, v in h['preregistration']['code_hashes'].items() if k.endswith('.py')}
        assert audit['input_sha256']['results.json'] == sha(d / 'results.json')
        assert audit['input_sha256']['ledger.json'] == sha(d / 'ledger.json')
        ended = datetime.datetime.fromisoformat(state['updated_at'])
        started = ended - datetime.timedelta(seconds=state['elapsed_seconds'])
        execution = {'kind': 'training', 'command_argv': job['command_argv'], 'device': result['device'],
                     'started_at': started.isoformat(), 'ended_at': ended.isoformat(), 'exit_code': state['exit_code'],
                     'log': artifact(launch / 'stdout.log'), 'results': artifact(d / 'results.json'),
                     'ledger': artifact(d / 'ledger.json'), 'model': artifact(d / 'model.pt'),
                     'command_evidence': command_proof(job['command_argv']),
                     'launcher_pid': state['launcher_pid'], 'worker_pid': state['worker_pid'],
                     'physical_gpu': state['physical_gpu'], 'gpu_uuid': result['preregister']['GPU배타잠금']['gpu_uuid'],
                     'launch_state': artifact(launch / 'state.json'), 'device_smoke': artifact(d / 'device-smoke.json'),
                     'audit': artifact(d / 'independent-audit.json'),
                     'time_basis': 'wrapper가 기록한 종료 UTC와 측정 elapsed_seconds로 시작 시각 복원',
                     'arm': job['arm'], 'seed': job['seed'], 'turnover_regularization': job['turnover_regularization']}
        executions.append(execution)
        row = {'job_id': job['job_id'], 'arm': job['arm'], 'seed': job['seed'],
               'metrics': result['results'][0]['validation'],
               'equal31_metrics': result['results'][2]['validation'],
               'selected_epoch': result['results'][0]['selected_epoch'],
               'epochs_completed': result['results'][0]['epochs_completed'],
               'total_fees_usd': sum(r['fee'] for r in ledger),
               'mean_cash_weight': statistics.mean(r['cash'] / (r['nav_before'] - r['fee']) for r in ledger),
               'target_l1_change': statistics.mean(sum(abs(a-b) for a,b in zip(x['target_weights'], y['target_weights'])) for x,y in zip(ledger[1:], ledger[:-1])),
               'fallback_count': sum(r['action'] != 'TRADE' for r in ledger),
               'substituted_execution_count': sum(bool(r['execution_price_substituted']) for r in ledger),
               'results': artifact(d / 'results.json'), 'ledger': artifact(d / 'ledger.json'),
               'audit': artifact(d / 'independent-audit.json'), 'launch_state': artifact(launch / 'state.json')}
        rows.append(row)
    pairs = []
    for seed in h['seeds']:
        control = next(r for r in rows if r['seed'] == seed and r['arm'] == 'control')
        treatment = next(r for r in rows if r['seed'] == seed and r['arm'] == 'regularized')
        delta = {k: treatment['metrics'][k] - control['metrics'][k] for k in control['metrics']}
        eq = treatment['equal31_metrics']
        m = treatment['metrics']
        changes = [m['cumulative_return'] - eq['cumulative_return'], m['sharpe_ratio'] - eq['sharpe_ratio'], eq['maximum_drawdown'] - m['maximum_drawdown'], eq['turnover'] - m['turnover']]
        pairs.append({'seed': seed, 'metric_delta_treatment_minus_control': delta,
                      'turnover_relative_reduction': 1 - m['turnover'] / control['metrics']['turnover'],
                      'target_l1_relative_reduction': 1 - treatment['target_l1_change'] / control['target_l1_change'],
                      'fee_savings_usd': control['total_fees_usd'] - treatment['total_fees_usd'],
                      'mean_cash_weight_delta': treatment['mean_cash_weight'] - control['mean_cash_weight'],
                      'equal31_pareto_improved': all(x >= -1e-12 for x in changes) and any(x > 1e-12 for x in changes),
                      'mechanism_prediction_met': delta['turnover'] < -1e-12 and treatment['target_l1_change'] < control['target_l1_change'] - 1e-12})
    report = {'iteration_id': CID, 'status': 'COMPLETED', 'observed_at': now(), 'period': '2024',
              'evaluation_fee': .001, 'unit': 'fraction', 'rows': rows, 'pairs': pairs,
              'all_registered_jobs_completed': True, 'all_audits_passed': True,
              'mechanism_prediction_met_all_seeds': all(p['mechanism_prediction_met'] for p in pairs),
              'candidate_status': 'tradeoff_candidate', 'improved': False,
              'summary': '세 시드 모두 회전율·목표비중 변화·수수료는 감소하고 순수익은 소폭 증가했으나 최대낙폭이 모두 악화됐다. 첫 시드 Sharpe도 하락했다. equal31보다 모든 시드 회전율이 높아 종합 우위가 아니며 상충 후보로 보류한다.',
              'limitations': '2024 일별 개발 진단이며 공식 점수·미관측 일반화가 아니다. 감사 PASS는 실행·회계 계약 통과다. 초기 사전등록의 대표 시드20261010을 고정해 review.metrics에 사용한다.'}
    atomic(FOLDER / 'paired-results.json', report)
    i = read(FOLDER / 'implementation.json')
    i.update(status='executed', hypothesis_sha256=sha(FOLDER / 'hypothesis.json'),
             actual_execution=executions[3], actual_executions=executions,
             execution_stage='등록6개 학습 및 같은 bundle 감사6개 완료',
             paired_results=artifact(FOLDER / 'paired-results.json'),
             pre_execution_agent_verification=artifact(FOLDER / 'pre-execution-agent-verification-final.json'),
             postflight=artifact(FOLDER / 'postflight.json'))
    atomic(FOLDER / 'implementation.json', i)
    print(json.dumps({'executions': len(executions), 'pairs': pairs,
                      'hypothesis_sha256': sha(FOLDER / 'hypothesis.json'),
                      'implementation_sha256': sha(FOLDER / 'implementation.json')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
