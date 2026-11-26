"""Frozen Diffolio conditional features + a training-only regularized log-mean head.
No change to the diffusion weights. Fixed lambda=1, no validation grid.
"""
import argparse,json,time
import numpy as np,pandas as pd,torch
from common import H,PARENT,Budget,read,write,sha
from diffolio import Diffolio,transform_features,draw,scores

def recenter(samples,log_mean):
    ell=np.log1p(samples)
    result=np.expm1(ell-ell.mean(axis=0)+log_mean)
    assert np.isfinite(result).all() and (result>-1).all()
    return result

def fit(stage,seed):
    out=H/'mean_heads'/f'{stage}_{seed}'
    if (out/'completed.json').exists():raise FileExistsError('Already completed; use saved head')
    if out.exists():raise FileExistsError('Partial fit requires explicit inspection')
    reg=read('correction_registration.json');assert all(sha(H/n)==h for n,h in reg['source_hashes'].items())
    if not torch.backends.mps.is_available():raise RuntimeError('Use original MPS backend for frozen representations')
    Budget().use('fits',identity=f'mean_head_{stage}_{seed}');out.mkdir(parents=True);start=time.monotonic();torch.set_num_threads(4);torch.mps.set_per_process_memory_fraction(.4);device=torch.device('mps')
    path=PARENT/'fits'/f'{stage}_{seed}'/'checkpoint.pt';ck=torch.load(path,map_location='cpu',weights_only=False);model=Diffolio().to(device);model.load_state_dict(ck['model']);model.eval()
    z=np.load(H/'features_factor_asof.npz');days=z['days'];end=np.concatenate([days[1:],['9999-12-31']]);valid=z['valid'];y=np.load(H/'labels.npz')['target1'];cutoff='2023-09-29' if stage=='development' else '2024-12-31'
    train=(days>='2021-01-01')&(days<=cutoff)&(end<=cutoff)&valid&np.isfinite(y).all(axis=1)
    selected=(days>='2021-01-01')&(days<=('2024-12-31' if stage=='development' else '2025-12-31'))&valid
    ids=np.flatnonzero(selected);A,M,_=transform_features(z,scaler=ck['scale']);features=np.full((len(days),30,128),np.nan,dtype=np.float32);captured=[]
    hook=model.decode.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
    with torch.inference_mode():
        for offset in range(0,len(ids),32):
            ii=ids[offset:offset+32];Budget().use('origins',len(ii),f'head_context_{stage}_{seed}_{offset}');captured.clear()
            model(torch.zeros((len(ii),30),device=device),torch.zeros(len(ii),dtype=torch.long,device=device),torch.from_numpy(A[ii]).to(device),torch.from_numpy(M[ii]).to(device))
            assert len(captured)==1;features[ii]=captured[0].cpu().numpy()
    hook.remove();tm=np.asarray(ck['scale']['target_mean']);ts=np.asarray(ck['scale']['target_std']);targets=(np.log1p(y[train])-tm)/ts
    flat=features[train].reshape(-1,128).astype(float);fm=flat.mean(axis=0);fs=flat.std(axis=0);fs[fs<1e-6]=1.
    X=np.arcsinh((flat-fm)/fs);Z=np.c_[np.ones(len(X)),X];T=targets.reshape(-1);n=len(X);penalty=np.eye(129)*n;penalty[0,0]=0.
    coef=np.linalg.solve(Z.T@Z+penalty,Z.T@T)
    normal_residual=float(np.max(np.abs((Z.T@Z+penalty)@coef-Z.T@T)));assert normal_residual<1e-7
    predict=lambda hh:tm+ts*(np.c_[np.ones(len(hh)),np.arcsinh((hh.astype(float)-fm)/fs)]@coef)
    # The target is exclusively train rows; future target perturbations cannot
    # influence any term in this normal equation, scale or frozen checkpoint.
    altered=y.copy();altered[~train]=.123;perturbed=((np.log1p(altered[train])-tm)/ts).reshape(-1)
    assert np.array_equal(perturbed,T)
    np.savez_compressed(out/'head.npz',coef=coef,feature_mean=fm,feature_std=fs,target_mean=tm,target_std=ts)
    np.savez_compressed(out/'representations.npz',features=features,days=days,selected=selected)
    write(str((out/'completed.json').relative_to(H)),{'stage':stage,'seed':seed,'train_days':int(train.sum()),'train_stock_rows':n,'max_label_end':str(end[train][-1]),'lambda_mean_loss':1.,'hidden_width':128,'source_checkpoint':str(path),'source_checkpoint_hash':sha(path),'head_hash':sha(out/'head.npz'),'normal_equation_max_residual':normal_residual,'future_label_perturbation_invariant':True,'new_diffusion_training':0,'seconds':time.monotonic()-start})
    if stage=='development':
        vv=np.flatnonzero((days>='2023-10-01')&(end<='2023-12-31')&valid&np.isfinite(y).all(axis=1));rows=[]
        folder=H/'validation_samples'/str(seed);folder.mkdir(parents=True)
        for j in vv:
            Budget().use('origins',identity=f'validation_samples_{seed}_{days[j]}');base=draw(model,torch.from_numpy(A[j:j+1]).to(device),torch.from_numpy(M[j:j+1]).to(device),tm,ts,seed+777)
            mu=predict(features[j]);arr={'BASE':base,'PRIOR':recenter(base,tm),'HEAD':recenter(base,mu)}
            np.savez_compressed(folder/(str(days[j])+'.npz'),**arr,log_mean=mu)
            for name,s in arr.items():rows.append({'date':str(days[j]),'seed':seed,'variant':name,'mean_prediction':float(s.mean()),'mean_realized':float(y[j].mean()),'bias':float(s.mean()-y[j].mean()),**scores(s,y[j])})
        pd.DataFrame(rows).to_csv(H/f'validation_{seed}.csv',index=False)
    Budget().duration('mean_head_fit',time.monotonic()-start,f'{stage}_{seed}');print('MEAN_HEAD_COMPLETE',stage,seed,'train days',int(train.sum()),flush=True);del model;torch.mps.empty_cache()

def transform_year(stage,seed,year):
    out=H/'mean_heads'/f'{stage}_{seed}';info=json.loads((out/'completed.json').read_text());assert sha(out/'head.npz')==info['head_hash'];h=np.load(out/'head.npz');z=np.load(out/'representations.npz');features=z['features'];daymap={str(d):j for j,d in enumerate(z['days'])};source=PARENT/'forecasts'/f'{stage}_{seed}_{year}'
    for p in sorted(source.glob('*.npz')):
        base=np.load(p)['samples'];j=daymap[p.stem];f=features[j].astype(float);X=np.arcsinh((f-h['feature_mean'])/h['feature_std']);mu=h['target_mean']+h['target_std']*(np.c_[np.ones(30),X]@h['coef'])
        for name,m in [('PRIOR',h['target_mean']),('HEAD',mu)]:
            folder=H/'forecasts'/f'{name}_{seed}_{year}';folder.mkdir(parents=True,exist_ok=True);target=folder/p.name
            if target.exists():
                meta=json.loads(target.with_suffix('.json').read_text());assert meta['base_hash']==sha(p) and meta['head_hash']==info['head_hash'];continue
            Budget().use('origins',identity=f'{name}_{seed}_{p.stem}_mean_recenter');s=recenter(base,m);np.savez_compressed(target,samples=s,log_mean=m)
            write(str(target.with_suffix('.json').relative_to(H)),{'base_hash':sha(p),'head_hash':info['head_hash'],'source_checkpoint_hash':info['source_checkpoint_hash'],'source':sha(__file__),'variant':name,'no_target_read':True})
    print('TRANSFORM_YEAR_COMPLETE',stage,seed,year,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','final']);p.add_argument('seed',type=int);a=p.parse_args();fit(a.stage,a.seed);transform_year(a.stage,a.seed,2024 if a.stage=='development' else 2025)
