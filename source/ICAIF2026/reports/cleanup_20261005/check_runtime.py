"""Read-only runtime checks after cleanup; no fitting, forward pass, or account run."""
from pathlib import Path
import importlib.util
import json
import sys
import hashlib

ROOT = Path('/Users/soobeenkim/Projects/ICAIF2026')
CURRENT = ROOT / 'experiments/diffolio_development_v2_20261005'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT))

import torch
from diffolio import Diffolio
import engine_gradient
import agent

torch.set_num_threads(1)
cp = CURRENT / 'fits/final_20261005/checkpoint.pt'
ck = torch.load(cp, map_location='cpu', weights_only=False)
model = Diffolio()
model.load_state_dict(ck['model'], strict=True)
done = json.loads((cp.parent / 'completed.json').read_text())
actual_hash = hashlib.sha256(cp.read_bytes()).hexdigest()
assert actual_hash == done['checkpoint_sha256']
assert ck['seed'] == 20261005 and ck['step'] == 1000
assert ck['target'] == 'logreturn' and ck['prediction'] == 'velocity'
assert ck['scale']['max_label_end'] <= '2024-12-31'
assert callable(engine_gradient.feeledger.rebalance)
baseline_paths = []
old = ROOT / 'experiments/research_diffolio_stable_v1_20261005/accounts'
for year in [2024, 2025]:
    for b in ['B0', 'B1', 'B2']:
        for win in ['annual', '01', '04', '07', '10']:
            p = old / f'{b}_{year}_{win}'
            assert all((p / n).is_file() for n in ['summary.json', 'rounds.json', 'marks.json', 'sealed.json'])
            baseline_paths.append(str(p))
import csv
with (CURRENT / 'solver_refined_comparison.csv').open() as f:
    row = next(r for r in csv.DictReader(f) if r['year'] == '2025' and r['window'] == 'annual' and r['seed'] == '20261005.0')
assert abs(float(row['CR']) - 0.37490811070948293) < 1e-12
assert abs(float(row['Sharpe']) - 1.3217213871001088) < 1e-12
result = {
    'passed': True,
    'seed': ck['seed'], 'step': ck['step'], 'checkpoint_sha256': actual_hash,
    'strict_checkpoint_load': True, 'fee_ledger_import': True,
    'agent_schema_and_symbols_import': True, 'baseline_accounts_available': len(baseline_paths),
    'saved_2025_metrics_unchanged': {k: float(row[k]) for k in ['CR', 'Sharpe', 'MDD', 'turnover']},
    'fit': 0, 'forward_pass': 0, 'account_execution': 0, 'llm': 0,
}
(HERE / 'runtime_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False, indent=2))
