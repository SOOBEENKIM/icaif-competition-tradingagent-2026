from pathlib import Path
import sys,json,time,copy
import numpy as np,torch
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parent;WS=ROOT.parents[1]
from graph_alpha import GraphAlpha
from features import features

def main():
    started=time.time();torch.set_num_threads(4)
    d=dict(np.load(ROOT.parent/'DeepAries_정렬개선_20261010/aligned_data.npz'));calendar=np.load(WS/'work/deeparies_joint_v2/data.npz')['days'].tolist();dm={v:i for i,v in enumerate(calendar)};lookup={v:i for i,v in enumerate(d['times'])};hs=[1,5]
    dest=np.array([[lookup.get(calendar[dm[day]+h]+t[10:],-1) if dm[day]+h<len(calendar) else -1 for h in hs] for day,t in zip(d['days'],d['times'])]);safe=np.maximum(dest,0);ends=d['days'][safe[:,-1]];valid=(dest>=0).all(1)&d['valid']&d['valid'][safe].all(1)
    y=np.log(d['execution'][safe]/d['execution'][:,None]).transpose(0,2,1);y-=y.mean(1,keepdims=True)
    masks=dict(train=valid&(ends<'2024-01-01'),select=valid&(d['days']>='2024-01-01')&(ends<'2025-01-01'),audit=valid&(d['days']>='2025-01-01')&(ends<'2026-01-01'),through2024=valid&(ends<'2025-01-01'),full=valid&(ends<'2026-01-01'))
    x=np.zeros((len(y),30,65),np.float32)
    for i in np.flatnonzero(valid):x[i]=features(d['ex'][i],d['meta'][i],d['X'][i])[:,:65]
    mean=x[masks['train']].mean((0,1));std=np.maximum(x[masks['train']].std((0,1)),1e-4);scale=np.maximum(y[masks['train']].std((0,1)),1e-5)
    x=torch.from_numpy(np.clip((x-mean)/std,-8,8).astype('float32'));truth=torch.from_numpy((y/scale).astype('float32'))
    codes=torch.tensor([i//5 for i in range(30)],dtype=torch.long);seeds=[20261010,20261011]
    def score(p,mask,beta):
        result=[]
        for h in range(2):
            a=p[:,:,h]*scale[h]*beta[h];b=y[mask,:,h];ra=rankdata(a,axis=1);rb=rankdata(b,axis=1);ra-=ra.mean(1,keepdims=True);rb-=rb.mean(1,keepdims=True)
            result.append(dict(rmse=float(np.sqrt(np.mean((a-b)**2))),rankic=float(np.mean((ra*rb).sum(1)/np.maximum(1e-12,np.sqrt((ra*ra).sum(1)*(rb*rb).sum(1)))))))
        return result
    def predict(model,mask):
        model.eval();indices=np.flatnonzero(mask);out=[]
        with torch.inference_mode():
            for i in range(0,len(indices),128):out.append(model(x[indices[i:i+128]],codes).numpy())
        return np.concatenate(out)
    def fit(mask,seed,epochs,checkpoints=False):
        torch.manual_seed(seed);rng=np.random.default_rng(seed);model=GraphAlpha();optimizer=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01);indices=np.flatnonzero(mask);history={}
        for epoch in range(1,epochs+1):
            model.train();total=0.
            for batch in np.array_split(rng.permutation(indices),int(np.ceil(len(indices)/64))):
                pred=model(x[batch],codes);t=truth[batch]
                correlation=(pred*t).sum(1)/torch.sqrt((pred**2).sum(1)*(t**2).sum(1)+1e-6)
                loss=torch.nn.functional.smooth_l1_loss(pred,t,beta=.5)+.05*(1-correlation.mean());optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();total+=float(loss.detach())
            if checkpoints and epoch in [8,16]:history[epoch]=dict(state=copy.deepcopy(model.state_dict()),pred=predict(model,masks['select']))
            if epoch in [8,16]:print(json.dumps(dict(event='GRAPH_EPOCH',seed=seed,epochs=epoch,samples=len(indices),loss=total)),flush=True)
        return model,history
    checkpoints=[fit(masks['train'],s,16,True)[1] for s in seeds];grid=[]
    for epoch in [8,16]:
        p=np.mean([v[epoch]['pred'] for v in checkpoints],0);t=truth[masks['select']].numpy();beta=np.clip((p*t).sum((0,1))/np.maximum((p*p).sum((0,1)),1e-12),0,1)
        row=dict(epochs=epoch,beta=beta.tolist(),selection_2024=score(p,masks['select'],beta));grid.append(row);print(json.dumps(dict(event='GRAPH_SELECTION',**row)),flush=True)
    selected=min(grid,key=lambda a:a['selection_2024'][1]['rmse']);epoch=selected['epochs'];beta=np.array(selected['beta'])
    ps=np.stack([v[epoch]['pred'] for v in checkpoints]);confidence=np.sqrt(np.mean((ps.mean(0)*scale*beta)**2,axis=(0,1)))
    audit_models=[fit(masks['through2024'],s,epoch)[0] for s in seeds];audit=score(np.mean([predict(m,masks['audit']) for m in audit_models],0),masks['audit'],beta)
    models=[fit(masks['full'],s,epoch)[0] for s in seeds]
    spec=dict(states=[m.state_dict() for m in models],feature_mean=mean,feature_std=std,target_scale=scale,calibration_beta=beta,confidence_scale_2024=confidence,sector_codes=codes.tolist(),horizon_sessions=hs,training_last_target=str(max(ends[masks['full']])),selected=selected,grid=grid,retrospective_2025=audit,seeds=seeds,events={k:int(v.sum()) for k,v in masks.items()},target_endpoint_maxima={k:str(max(ends[v])) for k,v in masks.items()},elapsed_seconds=time.time()-started,individual_stock_identifier=False,feature_count=65,attention_blocks=2,heads=4,width=32,learning_rate=.0005,weight_decay=.01,no2026_gradient_labels=True,train_normalization_fixed_through2023=True,loss='normalizedSmoothL1+.05negativePearsonIC',chronology='2021-2023train;2024epoch/calibrationselect;2021-2024refit/2025audit;2021-2025finalrefit')
    torch.save(spec,ROOT/'graph_alpha.pt');report={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in spec.items() if k!='states'};(ROOT/'GRAPH_ALPHA_TRAINING.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(event='GRAPH_REFIT_DONE',**report)),flush=True)
if __name__=='__main__':main()
