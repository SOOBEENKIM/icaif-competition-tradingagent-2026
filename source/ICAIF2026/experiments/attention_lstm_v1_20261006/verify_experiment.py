"""Independent saved-account arithmetic and causal split checks; no model rerun."""
import json, ast
import numpy as np
from common import H,R,read,write,sha
from verify_direct import check_account

def run():
    reg=read('preregistration.json')
    assert all(sha(H/n)==s for n,s in reg['source_hashes'].items())
    preserved={p:sha(R/p)==s for p,s in reg['protected_hashes'].items()}
    assert all(preserved.values())
    z=np.load(H/'quotes.npz');quotes=z['quotes'];indices={t:i for i,t in enumerate(z['times'])}
    accounts=[check_account(p.parent,quotes,indices) for p in sorted((H/'accounts').glob('*/sealed.json'))]
    assert len(accounts)==62,(len(accounts),'Expected 50 primary+8 fee-free+4 static accounts')
    data=np.load(H/'data.npz');days=data['days'];train=data['train'];val=data['val'];cfg=read('config.json')
    assert days[train.max()+60] < days[val.min()]
    assert days[val.max()+60] < '2024-01-01'
    rows=data['scaler_rows'];raw=data['raw_features'][rows]
    med=np.nanmedian(raw,axis=0);q25,q75=np.nanpercentile(raw,[25,75],axis=0);scale=np.where(q75-q25>1e-12,q75-q25,1.)
    assert np.array_equal(med,data['median']) and np.array_equal(scale,data['scale'])
    assert days[rows.max()] < days[train.max()]
    fit_checks=[]
    for seed in cfg['seeds']:
        fit=read('fits/'+str(seed)+'/completed.json');seal=read('forecasts/'+str(seed)+'/sealed.json')
        assert sha(H/'fits'/str(seed)/'checkpoint.pt')==fit['checkpoint_hash']==seal['checkpoint_hash']
        assert fit['max_parameter_change']>1e-6 and fit['epochs_completed']>=50
        assert seal['future_mutation_test_passed']
        assert sha(H/'forecasts'/str(seed)/'weights.npz')==seal['weights_hash']
        f=np.load(H/'forecasts'/str(seed)/'weights.npz');w=f['weights']
        assert w.shape==(len(f['days']),30) and np.isfinite(w).all()
        assert w.min()>=0 and w.max()<=.3+1e-10 and np.max(np.abs(w.sum(-1)-1))<1e-10
        fit_checks.append({'seed':seed,'epochs':fit['epochs_completed'],'best_epoch':fit['best_epoch'],'origins':len(w),'passed':True})
    # Check transferred AUTHOR function bodies equal pinned reviewed source AST.
    upstream=R/'experiments/rienet_candidate_audit_v1_20261006/fgdpo_upstream/src/training/loss_functions.py'
    source=ast.parse(upstream.read_text());dst=ast.parse((H/'fgdpo_loss.py').read_text())
    funcs={n.name:n for n in source.body if isinstance(n,ast.FunctionDef)}
    for n in dst.body:
        if isinstance(n,ast.FunctionDef):
            n.decorator_list=[];original=funcs[n.name];original.decorator_list=[]
            assert ast.dump(n)==ast.dump(original),n.name
    original_core=R/'experiments/rienet_candidate_audit_v1_20261006/fgdpo_core.py'
    assert sha(H/'fgdpo_core.py')==sha(original_core)
    assert sha(H/'engine.py')==sha(R/'experiments/diffolio_risk_attribution_v6_20261005/engine.py')
    assert sha(H/'UPSTREAM_LICENSE')==sha(upstream.parents[2]/'LICENSE')
    actual=read('execution_ledger.json')['actual'];assert actual['fits']==2 and actual['accounts']==62 and actual['inference_origins']==1004
    out={'passed':True,'account_count':len(accounts),'rounds':sum(a['rounds'] for a in accounts),
         'max_arithmetic_error':max(max(a['errors'].values()) for a in accounts),
         'fit_checks':fit_checks,'protected_files_unchanged':len(preserved),'actual':actual,
         'engine_byte_identical_to_v6':True,'author_model_and_loss_function_bodies_unchanged':True,
         'future_quote_mutation_invariance':True,'train_validation_60day_label_purge':True,
         'scaler_reconstruction_from_training_inputs_only':True,
         'accounts':accounts,'no_new_fit_inference_or_account_in_this_verification':True,
         'limitations':['OHLCV proxy inputs and hourly execution prices','Static fit, not original quarterly walk-forward',
                        '2024/2025 previously examined; not virgin holdouts','Training loss has constant weights and no fees',
                        'Separate arithmetic in same author process, not separate human/agent reviewer']}
    write('verification.json',out)
    print(json.dumps({k:out[k] for k in ['passed','account_count','rounds','max_arithmetic_error','actual','protected_files_unchanged']},indent=2))

if __name__=='__main__':run()
