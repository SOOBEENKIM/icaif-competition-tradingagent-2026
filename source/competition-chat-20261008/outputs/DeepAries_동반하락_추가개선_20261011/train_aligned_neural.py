"""Fresh DeepAries forecaster on same-wall-clock execution-return labels."""
from pathlib import Path
import sys,time,json,copy
import numpy as np,torch
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT/'runtime/agent'))
from model import Encoder
torch.set_num_threads(4)

def metric(p,y):
    p=p-p.mean(1,keepdims=True);a=rankdata(p,axis=1);b=rankdata(y,axis=1);a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    return dict(rankic=float(np.mean((a*b).sum(1)/np.maximum(1e-12,np.sqrt((a*a).sum(1)*(b*b).sum(1))))),rmse=float(np.sqrt(np.mean((p-y)**2))))

def main():
    started=time.time();d=dict(np.load(ROOT.parent/'DeepAries_정렬개선_20261010/aligned_data.npz'));calendar=np.load(WS/'work/deeparies_joint_v2/data.npz')['days'].tolist();daymap={s:i for i,s in enumerate(calendar)};lookup={t:i for i,t in enumerate(d['times'])}
    labels=[];ends=[];valids=[]
    for h in [1,5,20]:
        dest=np.array([lookup.get(calendar[daymap[day]+h]+t[10:],-1) if daymap[day]+h<len(calendar) else -1 for day,t in zip(d['days'],d['times'])]);safe=np.maximum(dest,0);valid=(dest>=0)&d['valid']&d['valid'][safe]
        y=np.log(d['execution'][safe]/d['execution']);y-=y.mean(1,keepdims=True);labels.append(y/np.sqrt(h));ends.append(d['days'][safe]);valids.append(valid)
    valid=np.logical_and.reduce(valids);Y=np.stack(labels,-1);daily=[];xs=[];ms=[];ys=[];last=[]
    for day in sorted(set(d['days'])):
        ix=np.flatnonzero(valid&(d['days']==day))
        if len(ix)<5:continue
        daily.append(day);xs.append(d['X'][ix[0]]);ms.append(d['meta'][ix[0]]);ys.append(Y[ix].mean(0));last.append(max(ends[2][ix]))
    X=np.asarray(xs,np.float32);M=np.asarray(ms,np.float32);Y=np.asarray(ys,np.float32);daily=np.array(daily);last=np.array(last)
    masks=dict(train=last<'2024-01-01',select=(daily>='2024-01-01')&(last<'2025-01-01'),audit=(daily>='2025-01-01')&(last<'2026-01-01'),through2024=last<'2025-01-01',full=last<'2026-01-01')
    scale=float(Y[masks['train']].std());history=[]
    def fit(mask,epochs,select=False):
        torch.manual_seed(20261010);model=Encoder();model.prior.data.copy_(torch.from_numpy(Y[mask].mean(0)));optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.001)
        xx=torch.from_numpy(X[mask]);mm=torch.from_numpy(M[mask]);yy=torch.from_numpy(Y[mask]);best=None
        for epoch in range(1,epochs+1):
            model.train();losses=[]
            for b in torch.randperm(len(xx)).split(48):
                _,p=model(xx[b],mm[b]);r=(p-yy[b])/scale;pc=p-p.mean(1,keepdim=True);yc=yy[b]-yy[b].mean(1,keepdim=True)
                corr=(pc*yc).sum(1)/(torch.sqrt((pc*pc).sum(1)*(yc*yc).sum(1))+1e-8)
                loss=torch.nn.functional.smooth_l1_loss(r,torch.zeros_like(r))+.05*(1-corr.mean())+.001*(p-model.prior[None]).square().mean()/scale**2
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
            if select and epoch in [10,20,40]:
                p=predict(model,masks['select'])[:,:,0];truth=Y[masks['select'],:,0];beta=float(np.clip((p*truth).sum()/max(1e-16,(p*p).sum()),0,1));score=metric(p*beta,truth);record=dict(epoch=epoch,beta=beta,selection_2024=score,loss=float(np.mean(losses)),elapsed=time.time()-started);history.append(record)
                if best is None or score['rmse']<best['selection_2024']['rmse']:best=record
                print(json.dumps(dict(event='ALIGNED_DEEPARIES_2024_SELECTION',**record)),flush=True)
        return model,best
    def predict(model,mask):
        model.eval();out=[]
        with torch.inference_mode():
            for chunk in np.array_split(np.flatnonzero(mask),max(1,int(np.ceil(mask.sum()/32)))):
                _,p=model(torch.from_numpy(X[chunk]),torch.from_numpy(M[chunk]));out.append(p.numpy())
        p=np.concatenate(out);return p-p.mean(1,keepdims=True)
    _,selected=fit(masks['train'],40,True);beta=selected['beta'];epoch=selected['epoch']
    audit_model,_=fit(masks['through2024'],epoch);ap=predict(audit_model,masks['audit'])[:,:,0]*beta;audit=metric(ap,Y[masks['audit'],:,0]);print(json.dumps(dict(event='ALIGNED_DEEPARIES_2025_AUDIT',**audit)),flush=True)
    final,_=fit(masks['full'],epoch)
    spec=dict(state_dict=final.state_dict(),calibration_beta=beta,selected_epochs=epoch,seed=20261010,training_last_target=str(max(last[masks['full']])),feature_contract='previous_completed20daily OHLCV plus metadata; no intraday input to encoder',target_contract='cross-sectional log return to next1/5/20 trading session same :30 execution, average at least5 valid origins per day, divide sqrt(horizon)',source_price_basis='historic provided daily opening normalization, organizer equality unverified',backbone_initialization='fresh random seed, no2024/2025-pretrained weights used for2024 selection',original_paper_reproduction=False,no_2026_training_labels=True)
    torch.save(spec,ROOT/'aligned_encoder.pt');report={k:v for k,v in spec.items() if k!='state_dict'};report.update(selection_history=history,retrospective_2025=audit,events={k:int(v.sum()) for k,v in masks.items()},target_endpoint_maxima={k:str(max(last[v])) for k,v in masks.items()},elapsed_seconds=time.time()-started)
    (ROOT/'ALIGNED_NEURAL_TRAINING.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(event='ALIGNED_DEEPARIES_REFIT_FINISHED',**report)),flush=True)

if __name__=='__main__':main()
