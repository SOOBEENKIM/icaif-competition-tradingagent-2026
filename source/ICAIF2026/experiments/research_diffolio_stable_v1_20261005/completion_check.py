"""Read-only post-run evidence check; never trains, predicts, or opens an account."""
import csv, datetime, hashlib, json
from pathlib import Path

H = Path(__file__).resolve().parent

def read(name):
    return json.loads((H / name).read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check():
    budget = read('budget_ledger.json')
    contract = read('budget_contract.json')
    freeze = read('freeze_manifest.json')
    packet = read('reviews/final_packet.json')
    reviews = read('reviews/final_review_results.json')
    audit = read('independent_verification_report.json')
    preservation = read('preservation_check.json')
    timing = read('verification/time_accounting.json')
    fit_rows = []
    for p in sorted((H / 'fits').glob('*/completed.json')):
        x = json.loads(p.read_text())
        fit_rows.append({'fit': p.parent.name, 'steps': x['steps'], 'seconds': x['seconds'],
                         'train_rows': x['scaler']['train_rows'], 'checkpoint_sha256': x['checkpoint_sha256']})
    with (H / 'annual_comparison.csv').open() as f:
        annual = list(csv.DictReader(f))
    with (H / 'window_comparison.csv').open() as f:
        windows = list(csv.DictReader(f))
    checkpoints = {}
    for p in (H / 'fits').glob('*/completed.json'):
        x = json.loads(p.read_text())
        # Names are obtained from actual sealed fit folders, without model execution.
        cps = [q for q in p.parent.glob('*.pt') if digest(q) == x['checkpoint_sha256']]
        checkpoints[p.parent.name] = bool(cps)
    worker_rows = {}
    for role in ['core_review', 'financial_review']:
        x = read('reviews/final_' + role + '.json')
        worker_rows[role] = {k: x.get(k) for k in ['returncode', 'elapsed_seconds', 'actual_codex_invocations', 'market_model_fits', 'portfolio_accounts']}
        worker_rows[role]['decision'] = reviews[role]['decision']
        worker_rows[role]['digest_matches'] = x['input_digest'] == reviews[role]['reviewed_artifact_digest']
    bad_freeze = [n for n, v in freeze['hashes'].items() if digest(H / n) != v]
    bad_packet = [n for n, v in packet['hashes'].items() if digest(H / n) != v]
    count_caps = {k: {'used': budget['actual'][k], 'limit': contract['limits'][k],
                      'remaining': contract['limits'][k] - budget['actual'][k]}
                  for k in ['fits', 'accounts', 'origins', 'workers']}
    basic_annual = [x for x in annual if x['candidate'] in ['B0', 'B1', 'B2', 'D', 'S']]
    basic_windows = [x for x in windows if x['candidate'] in ['B0', 'B1', 'B2', 'D', 'S']]
    checks = {'successful_fits_8': len(fit_rows) == 8,
              'final_refits_4': sum(x['fit'].endswith('train2024') for x in fit_rows) == 4,
              'completed_checkpoint_hashes_match': all(checkpoints.values()) and len(checkpoints) == 8,
              'each_completed_fit_within_120min': all(x['seconds'] <= contract['limits']['fit_seconds'] for x in fit_rows),
              'basic_annual_rows_14_and_window_rows_56': len(basic_annual) == 14 and len(basic_windows) == 56,
              'account_audit_119_passed': audit['passed'] and audit['accounts_checked'] == 119 and not audit['failures'],
              'protected_7514_passed_at_recorded_utc': preservation['passed'] and preservation['protected_files_checked'] == 7514,
              'frozen_science_unchanged': not bad_freeze,
              'reviewed_packet_unchanged': not bad_packet,
              'two_final_workers_completed_within_900sec': all(x['returncode'] == 0 and x['elapsed_seconds'] <= contract['limits']['worker_seconds'] and x['digest_matches'] for x in worker_rows.values()),
              'counts_within_registered_caps': all(x['remaining'] >= 0 for x in count_caps.values()),
              'conservative_final_time_within_36h': timing['current_conservative_charge_seconds'] <= contract['limits']['active_seconds']}
    return {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'checks': checks,
            'all_planned_execution_evidence_checks_passed': all(checks.values()),
            'financial_review_approved': reviews['financial_review']['decision'] == 'approve',
            'model_adoption_approved': False, 'registered_caps_source': 'budget_contract.json',
            'registered_caps_sha256': digest(H / 'budget_contract.json'),
            'caps_comparison_authorship': 'Root post-run check; budget_contract was absent from final reviewer inputs. No retroactive independent-review claim.',
            'counts_and_caps': count_caps, 'completed_fits': fit_rows, 'final_workers': worker_rows,
            'freeze_hash_mismatches': bad_freeze, 'review_packet_hash_mismatches': bad_packet,
            'account_audit': {'accounts': audit['accounts_checked'], 'passed': audit['passed'],
                              'max_error': max(audit['maxerrors'].values())},
            'preservation': preservation,
            'final_run_conservative_seconds': timing['current_conservative_charge_seconds'],
            'remaining_seconds_at_run_end': contract['limits']['active_seconds'] - timing['current_conservative_charge_seconds'],
            'scope': 'All planned execution ended; financial rejection and invalid D samples remain. This script reads saved evidence, hashes frozen/reviewed files and checkpoints. It does not repeat full raw arithmetic or protected-manifest hashing.'}

if __name__ == '__main__':
    print(json.dumps(check(), ensure_ascii=False, indent=2))
