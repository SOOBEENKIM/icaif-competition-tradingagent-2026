"""Two-seed forecast training;2026 prices never become target tensors."""
from pathlib import Path
import json,time
import numpy as np,torch
from scipy.stats import spearmanr
from aligned_net import Correction,inputs
from aligned_labels import target
ROOT=Path(__file__).resolve().parent;torch.set_num_threads(4)
d=np.load(ROOT/'aligned_data.npz');t=[target(d,h) for h in [1,7,35]];y=np.stack([v[0] for v in t],-1);valid=np.logical_and.reduce([v[1] for v in t]);end=t[-1][2];start=d['days'];fit=np.flatnonzero(valid&(end<'2024-01-01'));sel=np.flatnonzero(valid&(start>='2024-01-01')&(end<'2025-01-01'));audit=np.flatnonzero(valid&(start>='2025-01-01')&(end<'2026-01-01'));through=np.flatnonzero(valid&(end<'2025-01-01'));full=np.flatnonzero(valid&(end<'2026-01-01'));raw=inputs(d['X'],d['meta'],d['ex']);F=torch.from_numpy(raw);scale=np.std(y[fit],axis=(0,1)).astype('float32');Y=torch.from_numpy(np.nan_to_num(y/scale).astype('float32'));started=time.time()

def predict(model,ids):
    model.eval();ps=[]
    with torch.inference_mode():
        for ix in torch.tensor(ids).split(64):ps.append(model(F[ix]).numpy())
    return np.concatenate(ps)

def measure(p,ids):
    actual=y[ids]/scale;return [float(np.mean([spearmanr(a,b).statistic for a,b in zip(p[:,:,k],actual[:,:,k])])) for k in range(3)]

def train(ids,seed,epochs,selection=False):
    torch.manual_seed(seed);np.random.seed(seed);model=Correction();model.mean.copy_(F[ids].mean((0,1)));model.std.copy_(F[ids].std((0,1)).clamp(min=.001));model.prior.copy_(Y[ids].mean(0));opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01);sweep=[]
    for epoch in range(1,epochs+1):
        model.train()
        for order in torch.randperm(len(ids)).split(64):
            ix=torch.tensor(ids)[order];p=model(F[ix]);truth=Y[ix];centered=truth-truth.mean(1,keepdim=True);corr=(p*centered).sum(1)/(p.square().sum(1).sqrt()*centered.square().sum(1).sqrt()+1e-8);loss=torch.nn.functional.smooth_l1_loss(p,truth)+.25*(1-corr.mean())+.01*p.square().mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if epoch%8==0:
            record=dict(seed=seed,epoch=epoch)
            if selection:
                p=predict(model,sel);record['rankic_2024']=measure(p,sel);record['mean_rankic_2024']=float(np.mean(record['rankic_2024']));torch.save(model.state_dict(),ROOT/f'aligned_net_pre_{seed}_e{epoch}.pt')
            sweep.append(record);print(json.dumps(dict(event='aligned_network_epoch_complete',seed=seed,epoch=epoch,stage='pre2024' if selection else 'refit',elapsed_seconds=time.time()-started)),flush=True)
    return model,sweep

reports=[]
for seed in [20261031,20261032]:
    _,sweep=train(fit,seed,24,True);best=max(sweep,key=lambda r:r['mean_rankic_2024']);calmodel=Correction();calmodel.load_state_dict(torch.load(ROOT/f'aligned_net_pre_{seed}_e{best["epoch"]}.pt',weights_only=True));p=predict(calmodel,sel);truth=y[sel]/scale;beta=np.clip((p*truth).sum((0,1))/np.maximum((p*p).sum((0,1)),1e-16),0,1);am,_=train(through,seed,best['epoch']);ascore=measure(predict(am,audit),audit);final,_=train(full,seed,best['epoch']);spec=dict(state_dict=final.state_dict(),target_scales=scale,calibration_beta=beta,training_abs_cap=np.quantile(abs(y[fit]),.995,axis=(0,1)),selection=best,retrospective_2025_rankic=ascore,source='Newly queried30min :30 opens, normalized to supplied daily opening basis',train_last_target=max(end[full]),last_selection_target=max(end[sel]),no_2026_gradient_labels=True)
    torch.save(spec,ROOT/f'aligned_net_{seed}.pt');reports.append({k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in spec.items() if k!='state_dict'});(ROOT/'aligned_net_training_results.json').write_text(json.dumps(reports,indent=2)+'\n');print(json.dumps(dict(event='aligned_network_seed_complete',seed=seed,elapsed_seconds=time.time()-started)),flush=True)
