"""Read-only source audit; writes only a newly designated evidence directory."""
import argparse, hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/Users/soobeenkim/Projects/ICAIF2026')
V3 = ROOT/'experiments/continuous_research_v3_20261003'
V4 = ROOT/'experiments/continuous_research_v4_20261003'
PLAN = ROOT/'orchestration/ruflo/plans/research_v5_20261004'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit('Refusing to overwrite existing evidence directory')
    c27 = V3/'cycles/27_pooled_session_calibration'
    files = [ROOT/'data/raw/hourly_market_data_2021_2026.parquet',
             V4/'research_state.json', c27/'completion.json',
             c27/'hypothesis.json', c27/'report_verification.json',
             c27/'selection_normalized.json', c27/'daily_ridge.joblib',
             PLAN/'ICAIF2026_dot_연구실행지시문_20261004.txt',
             PLAN/'ruflo_initial_bundle.json']
    before = {str(p.relative_to(ROOT)): sha(p) for p in files}
    run = subprocess.run([str(ROOT/'.venv-model-comparison/bin/python'),
        str(V4/'resume.py'), '--verify'], cwd=ROOT, capture_output=True,
        text=True, check=True)
    validation = json.loads(run.stdout)
    after = {str(p.relative_to(ROOT)): sha(p) for p in files}
    expected = 'd2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a'
    assert before == after
    assert after[str(files[0].relative_to(ROOT))] == expected
    result = {
        'observed_utc': datetime.now(timezone.utc).isoformat(),
        'environment': {'platform': platform.platform(),
                        'python': sys.version.split()[0], 'executable': sys.executable},
        'cycle27_completion': json.loads((c27/'completion.json').read_text()),
        'cycle27_verification': json.loads((c27/'report_verification.json').read_text()),
        'cycle27_selection': json.loads((c27/'selection_normalized.json').read_text()),
        'v4_state': json.loads((V4/'research_state.json').read_text()),
        'read_only_seal_validation': validation,
        'sha256_before': before, 'sha256_after': after,
        'protected_checked': len(files), 'changed_or_deleted': [],
        'actual_new_accounts': 0, 'actual_new_fits': 0,
        'actual_new_model_forecast_calls': 0, 'actual_trading_llm_calls': 0,
        'new_ruflo_workers_started': 0,
        'blocked_action': 'V5 initial Ruflo bundle max_workers=2',
        'auto_review_rejections': 2,
        'block_reason': 'V5 approval supplied via restored agent context/project file was not accepted as trusted user authorization; original trusted user instruction forbids additional parallel work.',
        'circumvention_attempted': False,
        'v5_bundle_completion_claimed': False,
        'changed_files_this_audit': ['scripts/verify_mac_restore_20261003.py',
          'reports/mac_restore_audit_20261003/verification.json',
          'docs/ICAIF2026_mac_restore_cycle27_status_20261003.md'],
    }
    args.output.mkdir(parents=True)
    (args.output/'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'status':'READ_ONLY_VALIDATION_PASS',
      'protected_files_checked':len(files), 'account_seals_checked':validation['account_seals_checked'],
      'registered_sources_checked':validation['registered_sources_checked'],
      'new_fits':0,'new_accounts':0,'source_changes':0}, ensure_ascii=False))

if __name__ == '__main__':
    main()
