"""Evidence gate for candidate promotion; does not train, deploy or spawn agents.

Use: python3 review_gate.py experiment-review.json
Diagnostics can pass reproduction while remaining ineligible for promotion.
"""
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

METRICS = ('cumulative_return', 'sharpe_ratio', 'maximum_drawdown', 'turnover')


def evaluate(record):
    reasons = []
    data = record.get('data', {})
    checks = record.get('checks', {})
    try:
        if datetime.fromisoformat(record['preregistered_at']) > datetime.fromisoformat(record['started_at']):
            reasons.append('Hypothesis was registered after execution started')
    except (KeyError, ValueError, TypeError):
        reasons.append('Missing valid hypothesis/execution timestamps')
    for key in ('hypothesis', 'changed_component', 'code_sha256', 'data_sha256', 'evaluation_contract_sha256'):
        if not record.get(key):
            reasons.append('Missing evidence: ' + key)
    for key in ('code_sha256', 'data_sha256', 'evaluation_contract_sha256', 'result_sha256'):
        if not re.fullmatch(r'[0-9a-f]{64}', str(record.get(key, ''))):
            reasons.append('Invalid SHA256 evidence: ' + key)
    for key in ('same_schedule', 'same_initial_account', 'same_execution_prices',
                'metric_reconciliation', 'portfolio_constraints', 'fees_and_close_marks'):
        if checks.get(key) is not True:
            reasons.append('Unverified comparison: ' + key)
    owner = record.get('owner')
    reviews = record.get('reviews', [])
    for role in ('rules', 'evaluation'):
        if not any(r.get('role') == role and r.get('status') == 'pass'
                   and r.get('reviewer') and r.get('reviewer') != owner
                   and r.get('artifact_sha256') == record.get('result_sha256')
                   and record.get('result_sha256') for r in reviews):
            reasons.append('Missing independent review of exact result: ' + role)
    diagnostic = record.get('kind') in ('diagnostic', 'development')
    if record.get('kind') != 'heldout':
        reasons.append('Only a heldout full-policy experiment can support promotion')
    if record.get('full_policy_reevaluated') is not True:
        reasons.append('Policy was not reevaluated against changing account and inputs')
    for key in ('public_free_source_verified', 'license_verified', 'deadline_availability_verified',
                'all_component_training_cutoffs_verified', 'label_endpoints_verified'):
        if data.get(key) is not True:
            reasons.append('Unverified data: ' + key)
    if data.get('previously_used_for_selection') is not False:
        reasons.append('Evaluation data used for selection or use history unknown')
    if data.get('test_use_count') != 1:
        reasons.append('Final test must be used exactly once for this selection round')
    try:
        start = datetime.fromisoformat(data['evaluation_start'])
        for key in ('latest_training_label_end', 'preprocessing_fit_end', 'selection_end'):
            if datetime.fromisoformat(data[key]) >= start:
                reasons.append('Chronological boundary violation: ' + key)
    except (KeyError, ValueError, TypeError):
        reasons.append('Missing comparable chronological boundaries')
    candidate = record.get('metrics', {})
    baselines = record.get('references', [])
    if not baselines:
        reasons.append('No same-condition reference strategies')
    if sum(r.get('role') == 'incumbent' for r in baselines) != 1:
        reasons.append('Exactly one preserved incumbent reference is required')
    if any(not isinstance(candidate.get(k), (int, float)) or isinstance(candidate.get(k), bool)
           or not math.isfinite(candidate[k]) for k in METRICS):
        reasons.append('Missing finite candidate metric vector')
    else:
        for baseline in baselines:
            ref = baseline.get('metrics', {})
            if any(not isinstance(ref.get(k), (int, float)) or isinstance(ref.get(k), bool)
                   or not math.isfinite(ref[k]) for k in METRICS):
                reasons.append('Missing reference metric vector: ' + str(baseline.get('name')))
                continue
            nonworse = [candidate[k] >= ref[k] - 1e-10 if k in METRICS[:2]
                        else candidate[k] <= ref[k] + 1e-10 for k in METRICS]
            strictly_better = any(candidate[k] > ref[k] + 1e-10 if k in METRICS[:2]
                                  else candidate[k] < ref[k] - 1e-10 for k in METRICS)
            if baseline.get('role') == 'incumbent' and (not all(nonworse) or not strictly_better):
                reasons.append('Conservative four-metric improvement not established: ' + str(baseline.get('name')))
    if record.get('unresolved_critical_findings'):
        reasons.append('Unresolved critical findings remain')
    return {'id': record.get('id'), 'promotion_eligible': not reasons,
            'classification': 'diagnostic_only' if diagnostic else 'heldout_review',
            'reasons': reasons,
            'policy': 'Conservative Pareto gate vs preserved incumbent chosen for this research, not an official requirement. Cash/simple/paper controls are separately reported; passing does not certify paper superiority.',
            'official_rank_calculated': False,
            'automatic_deployment': False}


if __name__ == '__main__':
    record = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(evaluate(record), ensure_ascii=False, indent=2, allow_nan=False))
