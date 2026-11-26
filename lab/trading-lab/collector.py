"""Read-only projection of verified local TradingAgent artifacts. No network calls."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path('/Users/soobeenkim/Documents/Codex/2026-10-08/https-app-notion-com-p-2026/outputs/DeepAries_동반하락_추가개선_20261011')
METRICS = ('cumulative_return', 'maximum_drawdown', 'turnover', 'sharpe_ratio', 'average_stock_exposure', 'total_fees', 'trade_rounds')

def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default

def state():
    errors = []
    status = read_json(SOURCE / 'FINAL_STATUS.json', {})
    experiments = []
    try:
        with (SOURCE / 'COMPARISON.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                item = {key: row[key] for key in ('scenario', 'policy')}
                for key in METRICS:
                    item[key] = float(row[key]) if row.get(key) else None
                for key in ('all_four_non_worsening', 'all_strict_best_of_both'):
                    item[key] = row.get(key, '').lower() == 'true'
                experiments.append(item)
    except (OSError, ValueError, KeyError) as exc:
        errors.append('비교 자료 읽기 실패: ' + type(exc).__name__)
    pipeline = read_json(HERE / 'pipeline-audit.json', {})
    validation = read_json(HERE / 'validation-audit.json', {})
    trace = pipeline.get('trace', {})
    try:
        from trace_reader import read_trace
        trace = read_trace(SOURCE)
    except ImportError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as exc:
        trace = {'missing': True, 'assets': [], 'detail': '최신 trace 읽기 실패: ' + type(exc).__name__}
        errors.append('최신 판단 추적 읽기에 실패했습니다. 이전 스냅샷을 최신 결과로 표시하지 않습니다.')
    audits = []
    for agent, audit in [('validation_reviewer', validation), ('pipeline_reviewer', pipeline)]:
        if audit:
            audits.append({'agent': agent, **audit})
    pilot_audit = read_json(HERE / 'challenger-pilot' / 'pilot-independent-audit.json', {})
    if pilot_audit:
        audits.append({'agent': 'validation_reviewer · 새 GPU pilot', 'status': pilot_audit.get('status'), 'checks': [
            {'name': '15개 모델 · 비용/NAV/비중 독립 검산', 'status': pilot_audit.get('status'), 'detail': str(pilot_audit.get('validation_plus_test_cashflow_periods_checked')) + '기간 · 지표 최대 오차 ' + str(pilot_audit.get('max_metric_error'))},
            {'name': '실제 MPS와 저장 모델 CPU 추론 일치', 'status': pilot_audit.get('actual_mps_smoke', {}).get('forward_backward'), 'detail': '저장 비중 최대 차이 ' + str(pilot_audit.get('max_saved_neural_cpu_inference_difference'))},
            {'name': '학습만 정규화 · 검증만 선택 · 3seed 모두 보고', 'status': 'PASS' if pilot_audit.get('selection_used_test') is False else '확인 필요', 'detail': pilot_audit.get('selection_audit_basis')},
        ], 'findings': [{'severity': '결과 해석', 'title': '새 모델의 성능 개선 미확인', 'evidence': pilot_audit.get('equal31_vs_cost_ensemble', {}).get('interpretation'), 'implication': '수익률·Sharpe·회전율 개선 미충족. 일부 낙폭만 낮음.', 'next_action': '기존 후보 보존. 이미 조사한 2025 일별 진단을 공식 점수 또는 새 미관측 검증으로 승격하지 않음.'}]})
    events = []
    event_file = HERE / 'events.jsonl'
    if event_file.exists():
        for line in event_file.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                errors.append('작성 중인 이벤트 1개를 다음 갱신까지 보류')
    # Actual inter-agent messages are supplied by the agents, never synthesized.
    # Pipeline report includes Korean summaries of the exact exchanges that the
    # validation report preserves verbatim. Display once, explicitly as summaries.
    message_audit = pipeline if pipeline.get('messages') else validation
    names = {'검증 agent': 'validation_reviewer', '파이프라인 agent': 'pipeline_reviewer'}
    for message in message_audit.get('messages', []):
            if not any(e.get('text') == message.get('text') and e.get('from') == message.get('from') for e in events):
                events.append({'timestamp': message.get('timestamp'), 'from': names.get(message.get('from'), message.get('from')), 'to': names.get(message.get('to'), message.get('to')), 'type': '실제 교환 요약', 'text': message.get('text', '')})
    primary = status.get('primary', {})
    research = read_json(HERE / 'research-catalog.json', {})
    workflow = read_json(HERE / 'research-workflow.json', {})
    training = read_json(HERE / 'challenger-pilot' / 'progress.json', {})
    new_runs = []
    for path in sorted((HERE / 'experiments').glob('*/dashboard-result.json')):
        run = read_json(path, {})
        if run:
            new_runs.append(run)
    pilot = read_json(HERE / 'challenger-pilot' / 'dashboard-result.json', {})
    if pilot:
        new_runs.append(pilot)
    safe_status = {key: status.get(key) for key in ('status', 'candidate', 'production_started', 'official_uploads', 'no_unseen_validation_claim')}
    safe_status['primary'] = {key: primary.get(key) for key in METRICS}
    manifest = []
    for name in ('FINAL_STATUS.json', 'COMPARISON.csv', 'IMPROVEMENT_REPORT_KO.txt', 'RELEASE_VERIFICATION.json'):
        path = SOURCE / name
        if path.exists():
            manifest.append({'file': name, 'modified_at': datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(), 'bytes': path.stat().st_size})
    return {
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'migration': read_json(HERE / 'migration-status.json', {}),
        'source_root': str(SOURCE), 'status': safe_status,
        'session': {'new_training_started': training.get('actual_training_started', False), 'new_official_uploads': 0, 'mode': 'research_and_offline_validation', 'auto_experiment_loop_started': False},
        'training': training,
        'experiments': experiments, 'scenarios': list(dict.fromkeys(e['scenario'] for e in experiments)),
        'pipeline': {'stages': pipeline.get('stages', []), 'trace': trace},
        'audits': audits, 'events': events,
        'benchmarks': validation.get('benchmark_checks', []),
        'activity': read_json(HERE / 'activity.json', []),
        'next_experiments': workflow.get('experiments', validation.get('next_experiments', [])),
        'research': research, 'workflow': workflow, 'new_runs': new_runs,
        'warnings': [
            '현재 점수는 반복 선택에 사용한 개발 구간의 회고 결과입니다. 새 미관측 구간의 성능은 아직 확인되지 않았습니다.',
            '실험 비교의 네 시나리오는 서로 중첩하거나 짧은 기간입니다. 독립된 네 번의 검증으로 해석할 수 없습니다.',
            '독립 검토: 냉시작 11일은 77/77라운드, 10/8–9는 14/14라운드의 최종 판단이 baseline과 같습니다. 보조 예측을 계산해도 guard가 최종 배분을 덮어씁니다.',
            'LLM 호출 여부와 모델·전략 단계별 값은 저장된 추적으로만 표시합니다. 없는 값은 확인 필요로 남깁니다.',
            '기존 후보를 보존한 상태에서 규정·문헌 연구와 오프라인 검증을 진행합니다. 새 학습 및 공식 주문 제출 여부는 실행 기록에 따로 표시합니다.'
        ] + errors,
        'evidence_files': manifest,
        'refresh_seconds': 5,
    }

if __name__ == '__main__':
    print(json.dumps(state(), ensure_ascii=False, indent=2, allow_nan=False))
