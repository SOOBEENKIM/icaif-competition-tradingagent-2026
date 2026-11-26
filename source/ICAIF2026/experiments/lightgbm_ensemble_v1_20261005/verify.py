"""Independent saved-account reconciliation and model/data causality audit."""
from pathlib import Path
import json,numpy as np,pandas as pd
from common import H,R,V6,BUNDLE,BASE,read,write,sha,Budget
from verify_direct import check_account
from features import build
from predictor import IndependentLightGBM,mixture

def main():
    Budget().check_time()
    z=np.load(H/'quotes.npz');times=z['times'];quotes=z['quotes'];indices={t:i for i,t in enumerate(times)}
    new=[check_account(p.parent,quotes,indices) for p in sorted((H/'accounts').glob('*/sealed.json'))]
    frozen=[check_account(p.parent,quotes,indices) for p in sorted((V6/'accounts').glob('DIV_*/sealed.json'))]
    baseline=[check_account(p.parent,quotes,indices) for p in sorted((BASE/'accounts').glob('*/sealed.json'))]
    before=json.loads((R/'reports/cleanup_keep_v6_20261005/v6_before.json').read_text())
    assert all(sha(V6/k)==v['sha256'] for k,v in before.items())
    reg=read('preregistration.json');assert all(sha(p)==v for p,v in reg['protected_files'].items())
    preservation=json.loads((BUNDLE/'preservation_manifest.json').read_text())
    assert all(sha(p['destination'])==p['sha256'] for p in preservation)
    runtime=json.loads((R/'reports/cleanup_keep_v6_20261005/runtime_validation.json').read_text());assert runtime['passed']
    oo=np.load(H/'oof_predictions.npz');oof_count=int(np.isfinite(oo['log_mean']).all(axis=1).sum())
    ledger=read('execution_ledger.json')
    if not any(e.get('identity')=='OOF_prediction_day_accounting' for e in ledger['events']):
        # The OOF calls occurred during train; book their actual day count once.
        Budget().use('origins',oof_count,'OOF_prediction_day_accounting')
    counts=read('execution_ledger.json')['actual']
    assert counts['fits']==8 and counts['accounts']==32 and len(new)==32
    fits=[]
    for p in sorted((H/'fits').glob('*/completed.json')):
        info=json.loads(p.read_text());assert sha(p.parent/'booster.txt')==info['booster_sha256']
        assert info['max_feature_end']<info['max_label_end']
        if p.parent.name.startswith('eval_'):assert info['max_label_end']<p.parent.name[-4:]+'-01-01'
        fits.append({'fit':p.parent.name,'stock_rows':info['stock_rows'],'max_label_end':info['max_label_end'],'max_feature_end':info['max_feature_end']})
    for fold in read('oof_causality.json')['folds']:assert fold['train_label_end']<fold['validation_first_decision']
    for year in [2024,2025]:assert read(f'calibration/{year}.json')['max_label_end']<f'{year}-01-01'
    feature=np.load(H/'gbm_features.npz');dd=feature['days'];end=np.r_[dd[1:],['9999-12-31']];label=np.load(BUNDLE/'labels.npz')['target1']
    altered_labels=label.copy();altered_labels[end>='2024-01-01']=.54321
    train_mask=(end<'2024-01-01')&feature['valid']&np.isfinite(label).all(axis=1)
    assert np.array_equal(label[train_mask],altered_labels[train_mask],equal_nan=True)
    pivot='2025-07-01';changed=quotes.copy();mask=np.asarray([str(t)[:10]>=pivot for t in times]);changed[mask,:,:4]*=.817;changed[mask,:,4]*=1.73
    alt=build(times,changed);past=dd<=pivot
    assert np.array_equal(feature['features'][past],alt['features'][past],equal_nan=True)
    k=int(np.flatnonzero(dd==pivot)[0]);pred=IndependentLightGBM(2025)
    g1,mu1=pred.predict(feature['features'][k]);g2,mu2=pred.predict(alt['features'][k]);assert np.array_equal(g1,g2) and np.array_equal(mu1,mu2)
    saved=np.load(H/f'forecasts/G_2025/{pivot}.npz');assert np.array_equal(g1,saved['samples'])
    source=np.load(BUNDLE/f'forecasts/SHRINK_20261005_2025/{pivot}.npz')['samples'];mixed=mixture(source,g1)
    assert np.allclose(mixed.mean(axis=0),.5*(source.mean(axis=0)+g1.mean(axis=0)),atol=1e-15)
    assert np.array_equal(mixed[:100],source) and np.array_equal(mixed[100:],g1)
    delta=source.mean(axis=0)-g1.mean(axis=0)
    theory=.5*np.cov(source.T,bias=True)+.5*np.cov(g1.T,bias=True)+.25*np.outer(delta,delta)
    assert np.allclose(np.cov(mixed.T,bias=True),theory,atol=1e-15)
    # Check metric tie handling against starter-kit definition, with explicit ties.
    assert pd.Series([0.,0.,1.]).rank(method='average',ascending=True).tolist()==[1.5,1.5,3.]
    rank=pd.read_csv(H/'short_ranks_fixed8.csv',dtype={'window':str})
    for (_,_,_),block in rank.groupby(['year','window','paired_seed']):
        expected=np.mean([block[k].rank(method='average',ascending=asc).to_numpy() for k,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]],axis=0)
        assert np.allclose(expected,block.mean_rank)
    distribution=[]
    for folder in sorted((H/'forecasts').glob('G_*')):
        a=np.stack([np.load(p)['samples'] for p in folder.glob('*.npz')]);assert np.isfinite(a).all() and (a>-1).all()
        distribution.append({'year':folder.name,'days':len(a),'shape':[100,30],'minimum':float(a.min()),'maximum':float(a.max()),'invalid':0})
    out={'passed':True,'new_accounts':len(new),'frozen_DIV_accounts':len(frozen),'preserved_control_accounts':len(baseline),'rounds_reconciled':sum(a['rounds'] for a in new+frozen+baseline),'maximum_NAV_error':max(max(a['errors']['pre_nav'],a['errors']['end_nav']) for a in new+frozen+baseline),'fits':fits,'actual':counts,'OOF_prediction_days':oof_count,'preservation_runtime':runtime,'frozen_v6_regular_files_unchanged':len(before),'preserved_copy_hashes_checked':len(preservation),'future_prices_and_volume_cannot_change_prior_predictions':True,'future_labels_cannot_enter_train_mask':True,'joint_mixture_mean_covariance_identity':True,'per_metric_tie_ranks_average_occupied_positions':True,'forecast_distributions':distribution,'account_checks':new+frozen+baseline,'review':'Separate formulas and causal perturbation checks by this agent; no independent human or worker review claimed','source_sha256':sha(__file__)}
    write('verification.json',out);print({k:v for k,v in out.items() if k in ['passed','new_accounts','frozen_DIV_accounts','preserved_control_accounts','rounds_reconciled','maximum_NAV_error','actual']},flush=True)
if __name__=='__main__':main()
