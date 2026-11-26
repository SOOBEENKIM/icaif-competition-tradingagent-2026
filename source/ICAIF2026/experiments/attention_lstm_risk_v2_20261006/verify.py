"""Separate saved-account formulas, bounds, causal signals and unchanged inputs."""
import json
from pathlib import Path
import numpy as np
from common import H,R,read,write,sha
from verify_direct import check_account

def main():
    reg=read('preregistration.json');assert all(sha(H/n)==s for n,s in reg['source_hashes'].items())
    changed=[p for p,s in reg['protected_hashes'].items() if sha(R/p)!=s];assert not changed
    z=np.load(H/'quotes.npz');indices={t:i for i,t in enumerate(z['times'])}
    checks=[check_account(p.parent,z['quotes'],indices) for p in sorted((H/'accounts').glob('*/sealed.json'))]
    assert len(checks)==34
    signals=read('signals.json');causal=read('signal_causality.json');assert len(causal)==3 and all(t['future_close_mutation_invariant'] for t in causal)
    for p in (H/'accounts').glob('*/sealed.json'):
        rows=json.loads((p.parent/'rounds.json').read_text());days=[r for r in rows if r['round_id'].endswith('-r1')]
        for row in days:
            s=signals[row['time'][:10]];w=np.asarray(row['target_weights']);assert s['signal_end']<row['time'][:10]
            assert abs(w.sum()-s['binary_cap'])<1e-9
            assert all(r['target_weights'] is None for r in rows if not r['round_id'].endswith('-r1'))
    assert sha(H/'engine.py')==sha(R/'experiments/diffolio_risk_attribution_v6_20261005/engine.py')
    actual=read('execution_ledger.json')['actual'];assert actual=={'fits':0,'accounts':34,'inference_origins':0}
    out={'passed':True,'new_fit':0,'new_neural_inference':0,'new_llm':0,'new_worker':0,'new_accounts':34,
         'rounds':sum(c['rounds'] for c in checks),'max_arithmetic_error':max(max(c['errors'].values()) for c in checks),
         'unchanged_protected_files':len(reg['protected_hashes']),'signal_future_mutation_passed':True,
         'risk_cap_and_round2_to7_hold_verified':True,'engine_unchanged':True,'accounts':checks,
         'limitations':['Previously viewed 2024/2025 development comparison','Original hourly execution/time assumptions',
                        'Policy-only guard, not AttentionLSTM learned market timing or LLM judgement','Same author, separate calculations; no independent worker claimed']}
    write('verification.json',out);print(json.dumps({k:v for k,v in out.items() if k!='accounts'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
