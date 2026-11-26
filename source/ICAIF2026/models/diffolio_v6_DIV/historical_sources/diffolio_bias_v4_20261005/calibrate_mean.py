"""One constrained validation-fitted shrink coefficient, no intercept or grid.
Uses Oct-Nov2023 only. December diagnostic;2024/2025 never fit the coefficient.
"""
import json
import numpy as np,pandas as pd
from common import H,PARENT,Budget,read,write,sha,now
from mean_head import recenter

def main():
    reg=read('shrink_registration.json');assert all(sha(H/n)==h for n,h in reg['source_hashes'].items())
    z=np.load(H/'features_factor_asof.npz');days=z['days'];y=np.load(H/'labels.npz')['target1'];byday={str(d):i for i,d in enumerate(days)}
    for seed in [20261004,20261005]:
        target=H/'calibration'/f'{seed}.json'
        if target.exists():raise FileExistsError('Calibration already exists; no refit')
        Budget().use('fits',identity=f'validation_shrink_{seed}')
        h=np.load(H/'mean_heads'/f'development_{seed}'/'head.npz');prior=h['target_mean'];pairs=[]
        for p in sorted((H/'validation_samples'/str(seed)).glob('*.npz')):
            if not ('2023-10-01'<=p.stem<='2023-11-30'):continue
            mu=np.load(p)['log_mean'];truth=np.log1p(y[byday[p.stem]]);pairs.append((mu-prior,truth-prior,p.stem))
        delta=np.stack([x[0] for x in pairs]);truth=np.stack([x[1] for x in pairs]);num=float((delta*truth).sum());den=float((delta**2).sum());beta=float(np.clip(num/den if den else 0.,0.,1.))
        # Explicitly record training/validation roles; this is an internal
        # calibration of already selected checkpoints, not untouched validation.
        info={'seed':seed,'beta':beta,'unconstrained_beta':num/den if den else 0.,'calibration_dates':[x[2] for x in pairs],'max_label_end':'2023-12-01','formula':'sum(delta*truth_minus_train_prior)/sum(delta^2), constrained[0,1]; no additive intercept','MSE_calibration_prior':float((truth**2).mean()),'MSE_calibration_head':float(((delta-truth)**2).mean()),'MSE_calibration_shrink':float(((beta*delta-truth)**2).mean()),'validation_used_for_prior_checkpoint_selection':True,'source':sha(__file__),'source_head':sha(H/'mean_heads'/f'development_{seed}'/'head.npz'),'future2024_2025_targets_not_used':True}
        write(str(target.relative_to(H)),info);print('SHRINK_FIT',seed,beta,flush=True)
        for stage,year in [('development',2024),('final',2025)]:
            hh=np.load(H/'mean_heads'/f'{stage}_{seed}'/'head.npz');mean=hh['target_mean'];headhash=sha(H/'mean_heads'/f'{stage}_{seed}'/'head.npz')
            for p in sorted((H/'forecasts'/f'HEAD_{seed}_{year}').glob('*.npz')):
                mu=np.load(p)['log_mean'];selected=mean+beta*(mu-mean);basepath=PARENT/'forecasts'/f'{stage}_{seed}_{year}'/p.name;base=np.load(basepath)['samples'];out=H/'forecasts'/f'SHRINK_{seed}_{year}'/p.name
                assert not out.exists();Budget().use('origins',identity=f'SHRINK_{seed}_{p.stem}');out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,samples=recenter(base,selected),log_mean=selected)
                write(str(out.with_suffix('.json').relative_to(H)),{'variant':'SHRINK','beta':beta,'base_hash':sha(basepath),'head_hash':headhash,'calibration_hash':sha(target),'no_target_read':True})
        rows=[]
        for p in sorted((H/'validation_samples'/str(seed)).glob('*.npz')):
            if not ('2023-12-01'<=p.stem<='2023-12-31'):continue
            a=np.load(p);mu=prior+beta*(a['log_mean']-prior);s=recenter(a['BASE'],mu);truth=y[byday[p.stem]]
            rows.append({'date':p.stem,'seed':seed,'variant':'SHRINK','bias':float(s.mean()-truth.mean()),'MSE':float(((s.mean(axis=0)-truth)**2).mean())})
        pd.DataFrame(rows).to_csv(H/f'validation_december_shrink_{seed}.csv',index=False)
    write('calibration_done.json',{'passed':True,'utc':now().isoformat(),'actual':read('execution_ledger.json')['actual'],'no2025_selection':True})
if __name__=='__main__':main()
