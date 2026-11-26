"""Loss/horizon ablation only; reuse inputs, scaler, policy and verified ledger."""
import json,time,copy
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import TensorDataset,DataLoader
from common import H,R,read,write,sha,Budget
from fgdpo_core import AttentionLSTM
from fgdpo_loss import smooth_omega_objective,smooth_rockafellar_cvar_regularizer,risk_parity_regularizer
from diagnose import cap
from causal_features import daily_arrays,features
import engine

A=R/'experiments/attention_lstm_v1_20261006'
P=R/'experiments/attention_lstm_partial_risk_v3_20261006'
REG=read('preregistration.json');CFG=REG['base_config']

def fixed_scale(z):
    # ALL training labels only; validation and test never determine this scale.
    y=np.stack([z['returns'][i:i+60] for i in z['train']])
    s=float(y.mean(-1).std(ddof=1));assert s>1e-4
    return s

def loss_terms(w,y,kind,reference):
    p=(w[:,None,:]*y).sum(-1)
    omega=smooth_omega_objective(p)
    if kind=='original':cv=smooth_rockafellar_cvar_regularizer(p)
    else:
        k=max(1,int(np.ceil(.05*p.shape[1])))
        cv=torch.topk(-p,k=k,dim=1).values.mean()/reference
    rp=risk_parity_regularizer(w,y)
    return omega+CFG['loss']['cvar_lambda']*cv+CFG['loss']['risk_p_lambda']*rp

def tensor_data(z,ids,horizon):
    return torch.tensor(np.stack([z['scaled_features'][i-180:i] for i in ids])),torch.tensor(np.stack([z['returns'][i:i+horizon] for i in ids]))

def fit(variant,seed):
    tag=f'{variant["name"]}_{seed}';folder=H/'fits'/tag
    if (folder/'completed.json').exists():
        assert sha(folder/'checkpoint.pt')==read('fits/'+tag+'/completed.json')['checkpoint_hash'];return
    assert not folder.exists(),'Partial fit requires explicit recovery'
    Budget().use('fits',1,tag);folder.mkdir(parents=True);start=time.monotonic()
    torch.manual_seed(seed);np.random.seed(seed);z=np.load(H/'data.npz');reference=fixed_scale(z)
    tx,ty=tensor_data(z,z['train'],variant['horizon']);vx,vy=tensor_data(z,z['val'],variant['horizon'])
    dl=DataLoader(TensorDataset(tx,ty),batch_size=CFG['batch_size'],shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
    m=AttentionLSTM(input_size=181,num_stocks=30,**CFG['model']);before=copy.deepcopy(m.state_dict())
    opt=torch.optim.AdamW(m.parameters(),**CFG['optimizer']);scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=10,min_lr=1e-6)
    best=float('inf');best_epoch=0;stale=0;logs=[]
    m.eval()
    with torch.no_grad():initial=float(loss_terms(cap(m(vx)),vy,variant['loss'],reference))
    for epoch in range(1,CFG['epochs']+1):
        Budget().check_time();m.train();ls=[];maxgrad=0.
        for x,y in dl:
            opt.zero_grad(set_to_none=True);loss=loss_terms(cap(m(x)),y,variant['loss'],reference);assert torch.isfinite(loss)
            loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),CFG['clip_grad_norm']);maxgrad=max(maxgrad,float(norm));opt.step();ls.append(float(loss.detach()))
        m.eval()
        with torch.no_grad():value=float(loss_terms(cap(m(vx)),vy,variant['loss'],reference))
        assert np.isfinite(value);scheduler.step(value)
        if value<best-1e-6:
            best=value;best_epoch=epoch;stale=0;tmp=folder/'checkpoint.tmp';torch.save(m.state_dict(),tmp);tmp.replace(folder/'checkpoint.pt')
        else:stale+=1
        logs.append({'epoch':epoch,'train_loss':float(np.mean(ls)),'val_loss':value,'best_epoch':best_epoch,'lr':opt.param_groups[0]['lr'],'max_gradient_preclip':maxgrad})
        pd.DataFrame(logs).to_csv(folder/'training_log.csv',index=False)
        if epoch==1 or epoch%25==0:print('FIT',tag,logs[-1],flush=True)
        if epoch>=CFG['min_epochs'] and stale>=CFG['patience']:break
    selected=torch.load(folder/'checkpoint.pt',weights_only=True);m.load_state_dict(selected);m.eval()
    change=max(float((selected[k]-before[k]).abs().max()) for k in selected);assert change>1e-6
    with torch.no_grad():
        w=cap(m(vx));ew=torch.full_like(w,1/30);ewloss=float(loss_terms(ew,vy,variant['loss'],reference))
    write('fits/'+tag+'/completed.json',{'variant':variant,'seed':seed,'epochs_completed':epoch,'best_epoch':best_epoch,'initial_val_loss':initial,
          'best_val_loss':best,'uniform_val_loss':ewloss,'checkpoint_hash':sha(folder/'checkpoint.pt'),'max_parameter_change':change,
          'fixed_reference_daily_sd':reference,'scale_from':'Original H60 TRAIN targets uniform portfolio only; fixed across H15/H60 variants',
          'input_scaler_hash':sha(H/'data.npz'),'train_examples':len(tx),'val_examples':len(vx),
          'last_train_label_date':str(z['days'][z['train'].max()+variant['horizon']]),
          'last_validation_label_date':str(z['days'][z['val'].max()+variant['horizon']]),
          'val_allocation_max':float(w.max()),'val_day_to_day_L1':float((w[1:]-w[:-1]).abs().sum(-1).mean()),
          'training_forward_windows':epoch*len(tx),'validation_forward_windows':(epoch+2)*len(vx),
          'wall_seconds':time.monotonic()-start,'chosen_using':'2023 validation loss only; not comparable across different loss definitions'})
    print('FIT_DONE',tag,'epoch',epoch,'best',best_epoch,'seconds',round(time.monotonic()-start,2),flush=True)

def predict(variant,seed):
    tag=f'{variant["name"]}_{seed}';folder=H/'forecasts'/tag
    if (folder/'sealed.json').exists():assert sha(folder/'weights.npz')==read('forecasts/'+tag+'/sealed.json')['weights_hash'];return
    assert not folder.exists();folder.mkdir(parents=True);z=np.load(H/'data.npz');ds=z['days'];ids=np.flatnonzero((ds>='2024-01-01')&(ds<='2025-12-31'))
    Budget().use('inference_origins',len(ids),tag)
    m=AttentionLSTM(input_size=181,num_stocks=30,**CFG['model']);m.load_state_dict(torch.load(H/'fits'/tag/'checkpoint.pt',weights_only=True));m.eval()
    weights=[]
    with torch.no_grad():
        for k in range(0,len(ids),32):
            x=torch.tensor(np.stack([z['scaled_features'][i-180:i] for i in ids[k:k+32]]));weights.append(cap(m(x)).numpy().astype(float))
    w=np.concatenate(weights)
    # Float64 equivalent of the training cap rule after float32 softmax rounding.
    for j in range(len(w)):
        orig=w[j]/w[j].sum();fixed=np.zeros(30,bool);b=orig.copy()
        for _ in range(30):
            new=(~fixed)&(b>.3)
            if not new.any():break
            fixed |= new;free=np.where(fixed,0.,orig);b=np.where(fixed,.3,free*(1-.3*fixed.sum())/free.sum())
        w[j]=b
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=.3+1e-10
    assert np.max(np.abs(w.sum(-1)-1))<1e-10
    # Full feature pipeline: altering origin/future quotes cannot change input.
    qz=np.load(H/'quotes.npz');q=qz['quotes'].copy();times=qz['times'];origin=str(ds[ids[0]])
    q[np.array([t[:10]>=origin for t in times])]*=7
    dd,daily,complete=daily_arrays(q,times);raw=features(daily,complete);i=ids[0]
    assert np.array_equal(raw[i-180:i],z['raw_features'][i-180:i],equal_nan=True)
    x=(np.where(np.isfinite(raw[i-180:i]),raw[i-180:i],z['median'])-z['median'])/z['scale']
    Budget().use('causality_forward_windows',2,tag)
    with torch.no_grad():
        a=cap(m(torch.tensor(x[None],dtype=torch.float32)))
        b=cap(m(torch.tensor(z['scaled_features'][i-180:i][None])))
    assert torch.equal(a,b)
    np.savez_compressed(folder/'weights.npz',days=ds[ids],weights=w)
    frame=pd.DataFrame(w,columns=z['symbols']);frame.insert(0,'date',ds[ids]);frame.to_csv(folder/'all_weights.csv',index=False)
    write('forecasts/'+tag+'/sealed.json',{'variant':variant,'seed':seed,'origins':len(ids),'weights_hash':sha(folder/'weights.npz'),
          'checkpoint_hash':sha(H/'fits'/tag/'checkpoint.pt'),'strictly_prior_inputs':True,'future_quote_mutation_invariance':True,'no_model_refit_after_2023':True})
    print('PREDICT',tag,len(ids),flush=True)

def account(candidate,seed,key,ds,pred=None,mode='slow',fee=.001,path=None):
    tag=f'{candidate}_{mode}_{seed}_{key}';folder=H/'accounts'/tag
    if (folder/'sealed.json').exists():
        seal=read('accounts/'+tag+'/sealed.json');assert all(sha(folder/n)==s for n,s in seal['artifact_hashes'].items());summary=read('accounts/'+tag+'/summary.json')
    elif path is not None:summary=engine.account(tag,ds,weights=path,fee=fee)
    elif mode=='daily':summary=engine.account(tag,ds,weights={d:pred[d] for d in ds})
    else:
        data={d:pred[d] if mode=='slow' else pred[ds[0]] for d in ds}
        summary=engine.account(tag,ds,model='ALSTM_SLOW',samples=data)
    result={**summary,'candidate':candidate,'seed':seed,'year':int(key[:4]),'window':key.split('_')[1],'mode':mode,'source_dir':str(folder),'reused':False}
    print('ACCOUNT',tag,round(summary['CR']*100,3),round(summary['Sharpe'],3),flush=True);return result

def evaluate():
    windows=json.loads((R/'experiments/diffolio_risk_attribution_v6_20261005/evaluation_windows.json').read_text())
    engine.SIGNALS=json.loads((P/'signals.json').read_text());write('signals.json',engine.SIGNALS)
    prior=pd.read_csv(P/'comparison.csv');rows=[]
    for r in prior[prior.candidate.isin(['B0','B1','B2','DIV','EW_SLOW','ALSTM_SLOW'])].to_dict('records'):
        folder=Path(r['source_dir']);seal=json.loads((folder/'sealed.json').read_text());assert all(sha(folder/n)==s for n,s in seal['artifact_hashes'].items())
        if r['candidate']=='ALSTM_SLOW':r['candidate']='BASE_H60'
        r['mode']='slow';r['reused']=True;rows.append(r)
    diagnostics=[]
    for variant in REG['variants']:
        for seed in REG['seeds']:
            f=np.load(H/'forecasts'/f'{variant["name"]}_{seed}'/'weights.npz');pred=dict(zip(f['days'],f['weights']))
            for key,ds in windows.items():
                row=account(variant['name'],seed,key,ds,pred=pred);rows.append(row)
                if key.endswith('annual'):
                    diagnostics.append(account(variant['name'],seed,key,ds,pred=pred,mode='daily'))
                    diagnostics.append(account(variant['name'],seed,key,ds,pred=pred,mode='static'))
                    path=json.loads((Path(row['source_dir'])/'target_path.json').read_text())
                    diagnostics.append(account(variant['name'],seed,key,ds,mode='fee0',fee=0.,path={d:np.asarray(path[d]) if path[d] is not None else None for d in ds}))
    frame=pd.DataFrame(rows);frame.to_csv(H/'comparison.csv',index=False);pd.DataFrame(diagnostics).to_csv(H/'policy_diagnostics.csv',index=False)
    frame[frame.window=='annual'].groupby(['candidate','year'])[['CR','Sharpe','MDD','turnover','fees','exposure']].mean().reset_index().to_csv(H/'annual_aggregate.csv',index=False)
    rs=[]
    for (year,window),part in frame[frame.window!='annual'].groupby(['year','window']):
        for seed in REG['seeds']:
            p=part[(part.candidate.isin(['B0','B1','B2','EW_SLOW']))|(part.seed==seed)].copy()
            assert p.candidate.nunique()==9 and len(p)==9
            for c,asc in [('CR',False),('Sharpe',False),('MDD',True),('turnover',True)]:p[c+'_rank']=p[c].rank(method='average',ascending=asc)
            p['mean_rank']=p[[c+'_rank' for c in ['CR','Sharpe','MDD','turnover']]].mean(axis=1);p['comparison_seed']=seed;rs.append(p)
    ranks=pd.concat(rs,ignore_index=True);ranks.to_csv(H/'short_window_ranks.csv',index=False)
    ranks.groupby(['candidate','year']).mean_rank.mean().reset_index().to_csv(H/'short_rank_aggregate.csv',index=False)
    print('FINANCIAL_DONE',read('execution_ledger.json')['actual'],flush=True)

def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert all(sha(H/n)==s for n,s in REG['source_hashes'].items())
    for variant in REG['variants']:
        for seed in REG['seeds']:fit(variant,seed);predict(variant,seed)
    evaluate()

if __name__=='__main__':main()
