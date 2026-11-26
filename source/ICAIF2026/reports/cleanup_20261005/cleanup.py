"""Dependency-aware reversible cleanup. No training, inference, or recursive deletion."""
from pathlib import Path
import argparse
import csv
import datetime
import hashlib
import json
import os
import shutil

ROOT = Path('/Users/soobeenkim/Projects/ICAIF2026')
HERE = Path(__file__).resolve().parent
CURRENT = ROOT / 'experiments/diffolio_development_v2_20261005'
OLD = ROOT / 'experiments/research_diffolio_stable_v1_20261005'
FULL = [
    'hourly_proxy_v1_20261002',
    'continuous_research_v2_20261003',
    'continuous_research_v3_20261003',
    'continuous_research_v4_20261003',
    'research_v5_20261004',
    'ppo_recap_research_v2_20261004',
    'diffusion_allocation_comparison_v1_20261004',
]


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def leaves(p):
    if p.is_symlink() or p.is_file():
        yield p
        return
    for base, ds, fs in os.walk(p, followlinks=False):
        for n in list(ds):
            q = Path(base) / n
            if q.is_symlink():
                yield q
                ds.remove(n)
        for n in fs:
            yield Path(base) / n


def record(p):
    if p.is_symlink():
        return {'type': 'symlink', 'target': os.readlink(p)}
    return {'type': 'file', 'bytes': p.stat().st_size, 'sha256': digest(p)}


def save(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def protect_snapshot():
    paths = set(leaves(CURRENT))
    prereg = json.loads((CURRENT / 'preregistration.json').read_text())
    paths.update(Path(p) for p in prereg['protected_hashes'])
    paths.add(ROOT / 'experiments/model_comparison_v1_20261003/ledger.py')
    for p in (OLD / 'accounts').iterdir():
        if p.name.startswith(('B0_', 'B1_', 'B2_')):
            paths.update(leaves(p))
    for folder in ('data', 'vendor', 'registration'):
        paths.update(leaves(ROOT / folder))
    return {str(p.relative_to(ROOT)): record(p) for p in sorted(paths)}


def plan():
    if (HERE / 'plan.json').exists():
        raise RuntimeError('Plan already exists; inspect and use it rather than overwrite.')
    candidates = [ROOT / 'experiments' / name for name in FULL]
    # The active fee ledger is imported from the first comparison study.
    candidates += [p for p in sorted((ROOT / 'experiments/model_comparison_v1_20261003').iterdir())
                   if p.name != 'ledger.py']
    candidates += [OLD / 'fits', OLD / 'forecasts']
    for p in sorted((OLD / 'accounts').iterdir()):
        if p.name.startswith(('B0_', 'B1_', 'B2_')):
            continue
        # Historical financial summaries remain readable by current make_report.py.
        candidates += [q for q in sorted(p.iterdir())
                       if q.name not in ('summary.json', 'sealed.json', 'identity.json')]
    candidates = [p for p in candidates if p.exists() or p.is_symlink()]
    protected = protect_snapshot()
    protected_paths = [ROOT / p for p in protected]
    for p in candidates:
        assert p.is_relative_to(ROOT / 'experiments') and not p.is_symlink()
        assert p != CURRENT and not p.is_relative_to(CURRENT)
        assert not any(q == p or q.is_relative_to(p) for q in protected_paths), p
    inventory = {}
    for p in candidates:
        for q in leaves(p):
            assert q not in protected_paths
            inventory[str(q.relative_to(ROOT))] = record(q)
    # Compact failed-study metrics stay in the audit folder alongside old docs.
    hist = HERE / 'historical_metrics'
    hist.mkdir(exist_ok=True)
    for name in FULL + ['model_comparison_v1_20261003']:
        folder = ROOT / 'experiments' / name
        for p in folder.glob('*.csv'):
            if p.stat().st_size > 2 * 1024 * 1024:
                continue
            dst = hist / name / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    trash = Path('/Users/soobeenkim/.Trash') / ('ICAIF2026_previous_experiments_' + stamp)
    result = {
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'root': str(ROOT), 'trash_root': str(trash),
        'operation': 'os.rename into new Trash folder; no permanent deletion',
        'move_roots': [str(p.relative_to(ROOT)) for p in candidates],
        'file_count': len(inventory),
        'bytes': sum(x.get('bytes', 0) for x in inventory.values()),
        'protected_file_count': len(protected),
        'preserved_current_model': str(CURRENT),
        'no_new_fit_inference_account_llm': True,
    }
    save('protected_before.json', protected)
    save('moved_inventory_before.json', inventory)
    save('plan.json', result)
    print(json.dumps({k: result[k] for k in ('trash_root', 'file_count', 'bytes', 'protected_file_count')}, indent=2))


def unchanged_protected(protected):
    failures = []
    for name, expected in protected.items():
        p = ROOT / name
        if not p.exists() or record(p) != expected:
            failures.append(name)
    if failures:
        raise RuntimeError('Protected files changed: ' + repr(failures[:10]))


def apply():
    cfg = json.loads((HERE / 'plan.json').read_text())
    inventory = json.loads((HERE / 'moved_inventory_before.json').read_text())
    protected = json.loads((HERE / 'protected_before.json').read_text())
    unchanged_protected(protected)
    trash = Path(cfg['trash_root'])
    assert trash.parent == Path('/Users/soobeenkim/.Trash') and not trash.exists()
    # Confirm every cleanup candidate still matches the inspected version.
    for name, expected in inventory.items():
        if record(ROOT / name) != expected:
            raise RuntimeError('Candidate changed since inspection: ' + name)
    trash.mkdir(parents=True)
    shutil.copy2(HERE / 'plan.json', trash / 'cleanup_plan.json')
    moved = []
    try:
        for name in cfg['move_roots']:
            src, dst = ROOT / name, trash / name
            assert src.is_relative_to(ROOT / 'experiments') and not src.is_relative_to(CURRENT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.rename(src, dst)
            moved.append(name)
            save('move_progress.json', {'moved': moved, 'trash_root': str(trash)})
        unchanged_protected(protected)
        for name, expected in inventory.items():
            if record(trash / name) != expected:
                raise RuntimeError('Moved artifact differs: ' + name)
        assert all(not (ROOT / name).exists() for name in moved)
    except BaseException as e:
        # Roll back all successful moves if any safety check fails.
        for name in reversed(moved):
            src, dst = trash / name, ROOT / name
            assert not dst.exists()
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.rename(src, dst)
        save('rollback.json', {'error': repr(e), 'restored': moved, 'trash_root': str(trash)})
        raise
    result = {'status': 'COMPLETE', 'move_root_count': len(moved),
              'moved_files': cfg['file_count'], 'moved_bytes': cfg['bytes'],
              'trash_root': str(trash), 'all_moved_hashes_match': True,
              'all_protected_hashes_match': True, 'protected_files': len(protected),
              'seed05_and_entire_current_study_unchanged': True,
              'permanent_deletions': 0, 'training_inference_accounts': 0,
              'restoration': 'Run this script with restore; it refuses destination conflicts.'}
    save('completion.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def restore():
    cfg = json.loads((HERE / 'plan.json').read_text())
    trash = Path(cfg['trash_root'])
    names = cfg['move_roots']
    assert all(not (ROOT / n).exists() for n in names), 'Restore would overwrite existing files.'
    assert all((trash / n).exists() for n in names)
    for n in names:
        dst = ROOT / n
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(trash / n, dst)
    save('restoration.json', {'restored': names})
    print('All archived experiment paths restored without overwriting files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['plan', 'apply', 'restore'])
    args = parser.parse_args()
    {'plan': plan, 'apply': apply, 'restore': restore}[args.mode]()
