"""Retrain DeepAries backbone causally with a stronger cross-stock ranking loss."""
from pathlib import Path
import sys,json,time
import numpy as np,torch
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
EXP=Path(__file__).resolve().parent;ROOT=EXP/'anchor_training';ROOT.mkdir(exist_ok=True);WS=EXP.parents[1];PREP=EXP.parent/'DeepAries_본대회준비_20261010';sys.path.insert(0,str(PREP/'agent'))
from model import Encoder
torch.set_num_threads(4)
d=np.load(WS/'work/deeparies_joint_v2/data.npz');X=torch.from_numpy(d['X']);M=torch.from_numpy(d['meta']);Y=torch.from_numpy(d['Y']);pre=d['pre'];select=d['select'];valid=d['train'];days=d['days'];audit=np.array([i for i in valid if days[i]>='2025-01-01' and days[i+20]<'2026-01-01']);through2024=np.array([i for i in valid if days[i+20]<'2025-01-01'])
# Convert the opening-anchored label to a prior-close-anchored destination.
first=np.searchsorted(d['day_index'],np.arange(len(d['days'])));previous=np.vstack([d['close'][:1],d['close'][:-1]]);gap=np.log(d['opening'][first]/previous);Y=Y+torch.tensor(gap[:,:,None]/np.sqrt(np.array([1,5,20])[None,None,:]),dtype=torch.float32)
Y=torch.nan_to_num(Y)
def metric(model,indices):
    model.eval();pred=[]
    with torch.no_grad():
        for ix in torch.tensor(indices).split(48):pred.append(model(X[ix],M[ix])[1].numpy())
    p=np.concatenate(pred);y=Y[indices].numpy();scores=[]
    for k in range(3):scores.append(dict(horizon=[1,5,20][k],rankic=float(np.mean([spearmanr(a,b).statistic for a,b in zip(p[:,:,k],y[:,:,k])])),rmse=float(np.sqrt(np.mean((p[:,:,k]-y[:,:,k])**2)))))
    return scores
def fit(indices,rank_weight,epochs,label,selection=False):
    torch.manual_seed(20261020);np.random.seed(20261020);model=Encoder();model.prior.data.copy_(Y[indices].mean(0));scale=float(Y[indices].std());opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.001);records=[]
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(indices)).split(48):
            ix=torch.tensor(indices)[ids];_,p=model(X[ix],M[ix]);t=Y[ix];a=p-p.mean(1,keepdim=True);b=t-t.mean(1,keepdim=True);corr=(a*b).sum(1)/((a.square().sum(1)*b.square().sum(1)).sqrt()+1e-8)
            loss=torch.nn.functional.smooth_l1_loss((p-t)/scale,torch.zeros_like(p))+rank_weight*(1-corr.mean())+.001*(p-model.prior[None]).square().mean()/scale**2
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if epoch%8==0:
            rec=dict(stage=label,epoch=epoch,rank_weight=rank_weight)
            if selection:
                rec['selection_2024']=metric(model,select);torch.save(model.state_dict(),ROOT/f'rank_pre_w{rank_weight}_e{epoch}.pt')
            records.append(rec);(ROOT/f'rank_history_{label}.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items() if k!='selection_2024'}),flush=True)
    return model,records
def main():
    sweep=[]
    for w in (.25,.75):
        _,records=fit(pre,w,32,f'pre_w{w}',True);sweep.extend(records)
    # Median across horizons discourages selecting a single lucky target horizon.
    best=max(sweep,key=lambda r:np.median([v['rankic'] for v in r['selection_2024']]))
    model,_=fit(through2024,best['rank_weight'],best['epoch'],'audit');auditmetrics=metric(model,audit)
    torch.save(dict(state_dict=model.state_dict(),training_end='2024',selection=best),ROOT/'rank_encoder_audit.pt')
    model,_=fit(valid,best['rank_weight'],best['epoch'],'final_refit');cov=LedoitWolf().fit(Y[valid,:,0].numpy()).covariance_
    spec=dict(state_dict=model.state_dict(),selection=best,retrospective_2025=auditmetrics,target='log(open[t+h]/close[t-1])/sqrt(h), h=1,5,20',covariance=cov,training_last_target=str(days[valid[-1]+20]),seed=20261020)
    torch.save(spec,ROOT/'rank_encoder.pt');(ROOT/'rank_encoder_training.json').write_text(json.dumps({k:v for k,v in spec.items() if k not in ['state_dict','covariance']},indent=2)+'\n');print(json.dumps(dict(event='rank_encoder_complete',selected_epoch=best['epoch'])),flush=True)
if __name__=='__main__':main()
