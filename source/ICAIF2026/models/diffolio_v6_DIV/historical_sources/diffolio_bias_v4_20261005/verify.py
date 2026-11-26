"""Saved-account arithmetic and learned-mean transformation checks by same author."""
import json,numpy as np
from common import H,PARENT,read,write,sha
from verify_direct import check_account

def main():
    reg=read('preregistration.json');assert all(sha(p)==h for p,h in reg['protected_hashes'].items())
    for n in ['correction_registration.json','shrink_registration.json','predictor_smoke_registration.json']:
        assert all(sha(H/p)==h for p,h in read(n)['source_hashes'].items())
    assert read('definition_audit.json')['passed'] and read('predictor_smoke.json')['passed']
    z=np.load(H/'features_factor_asof.npz');days=z['days'];end=np.concatenate([days[1:],['9999-12-31']]);y=np.load(H/'labels.npz')['target1'];valid=z['valid'];headchecks=[];maxtransform=0.;maxmean=0.
    for seed in [20261004,20261005]:
        cal=read(f'calibration/{seed}.json');pairs=[];dev=np.load(H/'mean_heads'/f'development_{seed}'/'head.npz')
        for d in cal['calibration_dates']:
            mu=np.load(H/'validation_samples'/str(seed)/(d+'.npz'))['log_mean'];j=int(np.flatnonzero(days==d)[0]);pairs.append((mu-dev['target_mean'],np.log1p(y[j])-dev['target_mean']))
        xx=np.stack([x[0] for x in pairs]);yy=np.stack([x[1] for x in pairs]);beta=float(np.clip((xx*yy).sum()/(xx*xx).sum(),0,1));assert abs(beta-cal['beta'])<1e-12 and max(cal['calibration_dates'])<='2023-11-30'
        for stage,year in [('development',2024),('final',2025)]:
            root=H/'mean_heads'/f'{stage}_{seed}';info=json.loads((root/'completed.json').read_text());h=np.load(root/'head.npz');rep=np.load(root/'representations.npz')['features'];cutoff='2023-09-29' if stage=='development' else '2024-12-31';mask=(days>='2021-01-01')&(days<=cutoff)&(end<=cutoff)&valid&np.isfinite(y).all(axis=1)
            raw=rep[mask].reshape(-1,128).astype(float);fm=raw.mean(axis=0);fs=raw.std(axis=0);fs[fs<1e-6]=1.;assert np.array_equal(fm,h['feature_mean']) and np.array_equal(fs,h['feature_std']);X=np.c_[np.ones(len(raw)),np.arcsinh((raw-fm)/fs)];T=((np.log1p(y[mask])-h['target_mean'])/h['target_std']).reshape(-1);pen=np.eye(129)*len(X);pen[0,0]=0.
            residual=float(np.max(np.abs((X.T@X+pen)@h['coef']-X.T@T)));assert residual<1e-7 and sha(root/'head.npz')==info['head_hash'] and sha(info['source_checkpoint'])==info['source_checkpoint_hash'];assert info['max_label_end']<=cutoff
            headchecks.append({'stage':stage,'seed':seed,'train_days':int(mask.sum()),'normal_equation_residual':residual,'beta':beta,'trained_diffusion_weights_changed':False})
            for p in sorted((H/'forecasts'/f'HEAD_{seed}_{year}').glob('*.npz')):
                j=int(np.flatnonzero(days==p.stem)[0]);x=np.c_[np.ones(30),np.arcsinh((rep[j].astype(float)-fm)/fs)];mu=h['target_mean']+h['target_std']*(x@h['coef']);basefile=PARENT/'forecasts'/f'{stage}_{seed}_{year}'/p.name;base=np.load(basefile)['samples'];ell=np.log1p(base);centered=ell-ell.mean(axis=0)
                for name,m in [('HEAD',mu),('PRIOR',h['target_mean']),('SHRINK',h['target_mean']+beta*(mu-h['target_mean']))]:
                    path=H/'forecasts'/f'{name}_{seed}_{year}'/p.name;v=np.load(path);s=v['samples'];assert s.shape==(100,30) and np.isfinite(s).all() and (s>-1).all();assert np.max(np.abs(v['log_mean']-m))<1e-12
                    e=float(np.max(np.abs(np.log1p(s)-centered-m)));maxtransform=max(maxtransform,e);assert e<1e-12
                    maxmean=max(maxmean,float(np.max(np.abs(np.log1p(s).mean(axis=0)-m))));meta=json.loads(path.with_suffix('.json').read_text());assert meta['base_hash']==sha(basefile) and meta['head_hash']==info['head_hash'] and meta['no_target_read']
    q=np.load(H/'quotes.npz');indices={str(t):i for i,t in enumerate(q['times'])};quotes=q['quotes'];accounts=[check_account(p.parent,quotes,indices) for p in sorted((H/'accounts').glob('*/sealed.json'))];assert len(accounts)==60
    actual=read('execution_ledger.json')['actual'];assert all(actual[k]<=reg['limits'][k] for k in actual)
    write('verification.json',{'passed':True,'accounts':accounts,'account_count':len(accounts),'rounds':sum(x['rounds'] for x in accounts),'max_NAV_cash_error':max(max(x['errors'].values()) for x in accounts),'head_checks':headchecks,'log_residual_distribution_unchanged_max_error':maxtransform,'generated_log_mean_max_error':maxmean,'protected_files':len(reg['protected_hashes']),'protected_changes':0,'actual':actual,'limits':reg['limits'],'scope':'same-author separate account formulas and normal-equation/log-residual algebra, plus standalone predictor matching; no external reviewer','current2025_not_used_to_fit_or_select':True})
    print('VERIFIED',len(accounts),actual,flush=True)
if __name__=='__main__':main()
