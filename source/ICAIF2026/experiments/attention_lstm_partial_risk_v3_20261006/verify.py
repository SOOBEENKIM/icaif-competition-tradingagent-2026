"""Independent policy reconstruction and account arithmetic; no new trading."""
import json
import numpy as np
from common import H,R,read,write,sha
from verify_direct import check_account

def main():
    reg=read('preregistration.json');assert all(sha(H/n)==s for n,s in reg['source_hashes'].items())
    assert all(sha(R/p)==s for p,s in reg['protected_hashes'].items())
    z=np.load(H/'quotes.npz');indices={t:i for i,t in enumerate(z['times'])}
    checks=[check_account(p.parent,z['quotes'],indices) for p in sorted((H/'accounts').glob('*/sealed.json'))]
    assert len(checks)==34
    signals=read('signals.json');features=np.load(H/'features.npz');mp={str(d):i for i,d in enumerate(features['days'])}
    predictions={}
    for seed in reg['seeds']:
        a=np.load(R/'experiments/attention_lstm_v1_20261006/forecasts'/str(seed)/'weights.npz');predictions[seed]=dict(zip(a['days'],a['weights']))
    max_policy_error=0.
    for p in (H/'accounts').glob('*/sealed.json'):
        if 'FEE0' in p.parent.name:continue
        rows=json.loads((p.parent/'rounds.json').read_text());identity=json.loads((p.parent/'identity.json').read_text())
        model=identity['model'];seed=int(p.parent.name.split('_')[2])
        for row in rows:
            if not row['round_id'].endswith('-r1'):
                assert row['target_weights'] is None;continue
            d=row['time'][:10];s=signals[d];assert s['valid'] and s['signal_end']<d
            w=np.asarray(row['target_weights'])
            if s['binary_cap']==0:expected=np.zeros(30)
            else:
                q=np.asarray(row['shares_before']);pc=features['lastclose'][mp[d]];cash=row['cash_before']
                old=q*pc/(cash+q@pc)
                allocation=np.full(30,1/30) if model=='EW_SLOW' else predictions[seed][d]
                expected=.25*allocation+.75*old
                ex=expected.sum();mx=expected.max()
                if mx>.3:
                    fraction=(mx-.3)/(mx-ex/30);expected=(1-fraction)*expected+fraction*ex/30
            max_policy_error=max(max_policy_error,float(np.max(np.abs(expected-w))))
    assert max_policy_error<2e-10
    actual=read('execution_ledger.json')['actual'];assert actual=={'fits':0,'accounts':34,'inference_origins':0}
    assert sha(H/'engine.py')==sha(R/'experiments/diffolio_risk_attribution_v6_20261005/engine.py')
    assert all(t['future_close_mutation_invariant'] for t in read('signal_causality.json'))
    out={'passed':True,'new_fit':0,'new_neural_inference':0,'new_llm':0,'new_worker':0,'new_accounts':34,
         'rounds':sum(c['rounds'] for c in checks),'max_arithmetic_error':max(max(c['errors'].values()) for c in checks),
         'max_policy_reconstruction_error':max_policy_error,'protected_files_unchanged':len(reg['protected_hashes']),
         'engine_unchanged':True,'fast_exit_partial_entry_verified':True,'accounts':checks}
    write('verification.json',out);print(json.dumps({k:v for k,v in out.items() if k!='accounts'},indent=2))

if __name__=='__main__':main()
