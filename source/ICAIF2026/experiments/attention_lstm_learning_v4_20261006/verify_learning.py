"""Separate account/target reconstruction; no fitting or neural inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import H,R,read,write,sha
from verify_direct import check_account
from signals import close_matrix,compute

def main():
    reg=read('preregistration.json')
    assert all(sha(H/n)==s for n,s in reg['source_hashes'].items())
    assert all(sha(R/n)==s for n,s in reg['protected_hashes'].items())
    assert sha(H/'engine.py')==sha(R/'experiments/diffolio_risk_attribution_v6_20261005/engine.py')
    assert sha(H/'fgdpo_core.py')==sha(R/'experiments/attention_lstm_v1_20261006/fgdpo_core.py')
    assert sha(H/'data.npz')==sha(R/'experiments/attention_lstm_v1_20261006/data.npz')
    z=np.load(H/'data.npz');qz=np.load(H/'quotes.npz');fz=np.load(H/'features.npz')
    reference=float(np.stack([z['returns'][i:i+60] for i in z['train']]).mean(-1).std(ddof=1))
    assert read('preflight.json')['passed']
    days,closes=close_matrix(qz['times'],qz['quotes']);rebuilt=compute(days,closes)
    signals=read('signals.json');assert rebuilt==signals
    imap={str(t):i for i,t in enumerate(qz['times'])};fmap={str(d):i for i,d in enumerate(fz['days'])}
    fit_checks=[];predictions={}
    for variant in reg['variants']:
        for seed in reg['seeds']:
            tag=f'{variant["name"]}_{seed}';c=read('fits/'+tag+'/completed.json')
            assert c['checkpoint_hash']==sha(H/'fits'/tag/'checkpoint.pt')
            assert c['input_scaler_hash']==sha(H/'data.npz') and c['max_parameter_change']>1e-6
            assert c['train_examples']==271 and c['val_examples']==66
            h=variant['horizon'];assert c['last_train_label_date']==str(z['days'][z['train'].max()+h])
            assert c['last_validation_label_date']==str(z['days'][z['val'].max()+h])
            assert c['last_train_label_date']<str(z['days'][z['val'].min()])
            assert c['last_validation_label_date']<'2024-01-01'
            assert abs(c['fixed_reference_daily_sd']-reference)<1e-14
            log=pd.read_csv(H/'fits'/tag/'training_log.csv')
            assert len(log)==c['epochs_completed'] and np.isfinite(log.select_dtypes('number')).all().all()
            assert abs(log.val_loss.min()-c['best_val_loss'])<1e-6
            seal=read('forecasts/'+tag+'/sealed.json');p=np.load(H/'forecasts'/tag/'weights.npz')
            assert sha(H/'forecasts'/tag/'weights.npz')==seal['weights_hash']
            assert seal['checkpoint_hash']==c['checkpoint_hash'] and seal['future_quote_mutation_invariance']
            w=p['weights'];assert w.shape==(502,30) and np.isfinite(w).all()
            assert w.min()>=0 and w.max()<=.3+1e-10 and np.max(np.abs(w.sum(-1)-1))<1e-10
            expected_days=z['days'][(z['days']>='2024-01-01')&(z['days']<='2025-12-31')]
            assert np.array_equal(p['days'],expected_days)
            predictions[tag]=dict(zip(p['days'],w));fit_checks.append(c)
    folders=sorted((H/'accounts').glob('*/sealed.json'));assert len(folders)==96
    checks=[];max_policy_error=0.;fee_pairs=0;max_fee_path_rounding=0.;fee_path_rounding_days=0
    for sealfile in folders:
        folder=sealfile.parent;checks.append(check_account(folder,qz['quotes'],imap))
        identity=json.loads((folder/'identity.json').read_text());rows=json.loads((folder/'rounds.json').read_text())
        candidate,mode,seed,year,window=folder.name.rsplit('_',4);pred=predictions[f'{candidate}_{seed}']
        first_day=identity['days'][0]
        if mode=='fee0':
            original=H/'accounts'/f'{candidate}_slow_{seed}_{year}_{window}'
            replay=json.loads((folder/'target_path.json').read_text());source=json.loads((original/'target_path.json').read_text())
            assert replay.keys()==source.keys()
            for d in source:
                original_weights=np.asarray(source[d]);actual_weights=np.asarray(replay[d])
                # A second schema serialization can floor an already serialized
                # binary float by one decimal tick and correct sum excess by two.
                # Verify that exact serialization transformation, not a blanket
                # financial tolerance. No policy/forecast may be recalculated.
                expected=original_weights.copy()
                # Engine validate() and decision() each serialize once.
                for _ in range(2):
                    expected=np.floor(np.clip(expected,0,.3)*1e12)/1e12
                    total=sum(expected.tolist())
                    if total>1+1e-14:
                        ticks=int(np.ceil((total-1)*1e12))+1;assert ticks<=102
                        expected[int(np.argmax(expected))]=max(0.,expected[int(np.argmax(expected))]-ticks/1e12)
                assert np.array_equal(expected,actual_weights)
                error=float(np.max(np.abs(original_weights-actual_weights)))
                assert error<=2.00001e-12
                max_fee_path_rounding=max(max_fee_path_rounding,error)
                fee_path_rounding_days+=int(error>0)
            assert identity['fee']==0 and all(r['fee']==0 for r in rows);fee_pairs+=1
            continue
        for row in rows:
            if not row['round_id'].endswith('-r1'):
                assert row['target_weights'] is None and row['gross']==0;continue
            d=row['time'][:10];signal=signals[d];assert signal['valid'] and signal['signal_end']<d
            target=np.asarray(row['target_weights']);assert target.shape==(30,)
            if mode=='daily':expected=pred[d]
            elif signal['binary_cap']==0:expected=np.zeros(30)
            else:
                shares=np.asarray(row['shares_before']);pc=fz['lastclose'][fmap[d]];cash=row['cash_before']
                old=shares*pc/(cash+shares@pc)
                allocation=pred[d] if mode=='slow' else pred[first_day]
                expected=.25*allocation+.75*old
                exposure=expected.sum();maximum=expected.max()
                if maximum>.3:
                    mixing=(maximum-.3)/(maximum-exposure/30)
                    expected=(1-mixing)*expected+mixing*exposure/30
            max_policy_error=max(max_policy_error,float(np.max(np.abs(expected-target))))
    assert max_policy_error<2e-10 and fee_pairs==12
    frame=pd.read_csv(H/'comparison.csv',dtype={'window':str});saved=pd.read_csv(H/'short_window_ranks.csv',dtype={'window':str});rank_error=0.
    for (year,window),part in frame[frame.window!='annual'].groupby(['year','window']):
        for seed in reg['seeds']:
            p=part[(part.candidate.isin(['B0','B1','B2','EW_SLOW']))|(part.seed==seed)].copy()
            assert set(p.candidate)==set(reg['primary_comparison_universe']) and len(p)==9
            for column,ascending in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:
                rank=p[column].rank(method='average',ascending=ascending)
                matched=saved[(saved.year==year)&(saved.window==window)&(saved.comparison_seed==seed)].set_index('candidate')
                rank_error=max(rank_error,float(np.max(np.abs(rank.to_numpy()-matched.loc[p.candidate,column+'_rank'].to_numpy()))))
    assert rank_error<1e-12
    actual=read('execution_ledger.json')['actual']
    assert actual=={'fits':6,'accounts':96,'inference_origins':3012,'causality_forward_windows':12}
    result={'passed':True,'actual':actual,'accounts_verified':len(checks),'rounds':sum(c['rounds'] for c in checks),
            'max_arithmetic_error':max(max(c['errors'].values()) for c in checks),
            'max_policy_reconstruction_error':max_policy_error,'rank_reconstruction_error':rank_error,
            'protected_files_unchanged':len(reg['protected_hashes']),'engine_unchanged':True,'model_architecture_unchanged':True,
            'training_input_scaler_unchanged':True,'signals_rebuilt_from_strict_prior_closes':True,
            'fixed_train_reference':reference,'fit_checks':fit_checks,'accounts':checks,
            'fee0_target_path_max_repeated_serialization_difference':max_fee_path_rounding,
            'fee0_target_path_days_with_rounding_difference':fee_path_rounding_days,
            'verification_new_fit_inference_accounts_workers_llm':0,
            'caveats':['2024/2025 already viewed development comparisons','hourly execution proxy remains',
                       'causal mutation tests limited to registered dates','separate formulas, no independent worker reviewer claimed']}
    write('verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['fit_checks','accounts']},indent=2))

if __name__=='__main__':main()
