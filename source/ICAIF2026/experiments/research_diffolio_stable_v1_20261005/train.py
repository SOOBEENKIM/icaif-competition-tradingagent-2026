"""Registered bounded fits. No evaluation profitability or2025labels used for trainingselection."""
import sys,time,json,math,argparse,os
import numpy as np,torch
from sklearn.covariance import ledoit_wolf
from common import H,write,sha,Budget,Heavy,now
from models import Diffolio,STABLE,schedule,sample

def tensors(name,z,mask,device):
 if name=='D':
  a=z['asset'];m=z['market'];mu=a[mask].mean(axis=(0,1,2));sd=a[mask].std(axis=(0,1,2));sd[sd<1e-6]=1.;mm=m[mask].mean(axis=(0,1));ms=m[mask].std(axis=(0,1));ms[ms<1e-6]=1.;A=(a-mu)/sd;M=(m-mm)/ms;scale={'asset_mean':mu.tolist(),'asset_std':sd.tolist(),'macro_mean':mm.tolist(),'macro_std':ms.tolist()};return [torch.from_numpy(A).to(device),torch.from_numpy(M).to(device)],scale
 else:
  m=z['stable_macro'];c=z['stable_corporate'];mm=m[mask].mean(axis=0);ms=m[mask].std(axis=0);ms[ms<1e-6]=1.;cm=c[mask].mean(axis=(0,1));cs=c[mask].std(axis=(0,1));cs[cs<1e-6]=1.;scale={'macro_mean':mm.tolist(),'macro_std':ms.tolist(),'corp_mean':cm.tolist(),'corp_std':cs.tolist()};return [torch.from_numpy((m-mm)/ms).to(device),torch.from_numpy((c-cm)/cs).to(device)],scale

def fit(name,seed,year,updates=None):
 assert name in ['D','S'] and seed in [20261004,20261005] and year in [2023,2024] and updates is None,'Unregisteredfitconfiguration'
 budget=Budget();tag=f'{name}_{seed}_train{year}';folder=H/'fits'/tag
 if folder.exists():raise FileExistsError('Neverblindresume '+str(folder))
 start=time.monotonic();budget.use('fits',1,tag);folder.mkdir(parents=True)
 cfg=json.loads((H/'training_config.json').read_text());feature_source=H/cfg.get(name+'_feature_source','features.npz');z=np.load(feature_source);yfile=np.load(H/'labels.npz');days=z['days'];horizon=1 if name=='D' else 20;end=np.concatenate([days[horizon:],np.repeat('9999-12-31',horizon)]);Y=yfile['target1' if name=='D' else 'path'];mask=(days>='2021-01-01')&(days<=f'{year}-12-31')&(end<=f'{year}-12-31')&z['valid']&np.isfinite(Y).all(axis=tuple(range(1,Y.ndim)))
 device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');torch.set_num_threads(4);torch.manual_seed(seed);rng=np.random.default_rng(seed);model=(Diffolio() if name=='D' else STABLE()).to(device)
 C,sc=tensors(name,z,mask,device);ids=np.flatnonzero(mask);targetmu=Y[mask].mean(axis=0 if name=='D' else (0,1));targetsd=Y[mask].std(axis=0 if name=='D' else (0,1));targetsd[targetsd<1e-6]=1.;YY=torch.tensor((Y-targetmu)/targetsd,dtype=torch.float32,device=device)
 sc.update(target_mean=targetmu.tolist(),target_std=targetsd.tolist(),max_label_end=str(end[mask][-1]),train_rows=len(ids),feature_fit_maxdate=str(days[mask][-1]),target_scaling='Explicit ICAIF research adaptation, notpaperassertion')
 corr=None
 if name=='D':
  traincov=np.cov(z['history'][mask][:,-1].T,ddof=1);corr=[]
  for hist in z['history'][:,-63:]:
   _,delta=ledoit_wolf(hist);cov=(1-delta)*np.cov(hist.T,ddof=1)+delta*traincov;sd=np.sqrt(np.diag(cov));corr.append(cov/np.outer(sd,sd))
  corr=torch.tensor(np.asarray(corr),dtype=torch.float32,device=device);sc['covariance_target']='LedoitWolf estimateddelta, customtraincov target; intensityformula approximation explicitlynotoriginalsource';sc['traincov']=traincov.tolist()
 cfg=json.loads((H/'training_config.json').read_text());nsteps=int(updates or (cfg['D_updates'] if name=='D' else math.ceil(len(ids)/cfg['batch'])*cfg['S_epochs']));batch=cfg['batch'];ab=schedule(name,device);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01 if name=='D' else 0);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};log=[];write(f'fits/{tag}/started.json',{'utc':now().isoformat(),'pid':os.getpid(),'name':name,'seed':seed,'year':year,'rows':len(ids),'max_label_end':sc['max_label_end'],'steps':nsteps,'batch':batch,'device':str(device),'source_hashes':{'features':sha(feature_source),'labels':sha(H/'labels.npz'),'models':sha(H/'models.py'),'train':sha(__file__),'config':sha(H/'training_config.json')}})
 with Heavy():
  try:
   model.train()
   for step in range(nsteps):
    if step%25==0:budget.check_time(extra_seconds=time.monotonic()-start)
    if time.monotonic()-start>=7140:raise TimeoutError('FIT120MIN')
    if now().isoformat()>='2026-10-07T09:00:00+00:00':raise TimeoutError('CALENDAR_DEADLINE')
    ii=rng.choice(ids,size=batch,replace=True);x0=YY[ii];t=torch.randint(0,len(ab),(batch,),device=device);eps=torch.randn_like(x0);a=ab[t].reshape((-1,)+(1,)*(x0.ndim-1));xt=a.sqrt()*x0+(1-a).sqrt()*eps
    pred,att=model(xt,t,*[c[ii] for c in C]);noise=(pred-eps).square().mean();reg=-torch.nn.functional.cosine_similarity(att,corr[ii],dim=-1).mean() if name=='D' else sum(p.square().sum() for p in model.parameters());loss=noise+(.05 if name=='D' else .001)*reg
    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);lr=1e-4*min(1.,(step+1)/min(1000,nsteps//10))*max(0.,.5*(1+math.cos(math.pi*max(0,step-1000)/max(1,nsteps-1000))))
    for pg in opt.param_groups:pg['lr']=lr
    if not torch.isfinite(loss) or not torch.isfinite(norm):raise FloatingPointError('Nonfinitefit')
    opt.step()
    if (step+1)%(5000 if name=='D' else 500)==0:
     # Durability only: unchanged optimizer updates, data, model and scientific selection.
     recovery=folder/'recovery_checkpoint.pt';tmp=folder/'recovery_checkpoint.pt.tmp'
     torch.save({'name':name,'seed':seed,'train_year':year,'step':step+1,'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'optimizer':opt.state_dict(),'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state() if device.type=='mps' else None,'scale':sc,'config':cfg,'source_hashes':json.loads((folder/'started.json').read_text())['source_hashes']},tmp);tmp.replace(recovery)
     write(f'fits/{tag}/recovery_checkpoint.json',{'step':step+1,'sha256':sha(recovery),'utc':now().isoformat(),'purpose':'durability only; no evaluation-driven selection'})
    if step%100==0 or step==nsteps-1:
     log.append({'step':step+1,'noise_mse':float(noise.detach().cpu()),'regularizer':float(reg.detach().cpu()),'total_loss':float(loss.detach().cpu()),'gradient_norm':float(norm.detach().cpu()),'lr':lr,'seconds':time.monotonic()-start});write(f'fits/{tag}/training_log.json',log)
   budget.check_time(extra_seconds=time.monotonic()-start)
   change=sum(float((v.cpu()-initial[k]).square().sum()) for k,v in model.state_dict().items());torch.save({'name':name,'seed':seed,'train_year':year,'model':{k:v.cpu() for k,v in model.state_dict().items()},'scale':sc,'config':cfg},folder/'checkpoint.pt');write(f'fits/{tag}/completed.json',{'steps':nsteps,'effective_epochs':nsteps*batch/len(ids),'parameter_change_l2':math.sqrt(change),'parameter_count':sum(p.numel() for p in model.parameters()),'seconds':time.monotonic()-start,'checkpoint_sha256':sha(folder/'checkpoint.pt'),'scaler':sc,'device':str(device),'status':'COMPLETE'});print(tag,'COMPLETE',nsteps,'seconds',time.monotonic()-start,flush=True)
  except BaseException as exc:
   torch.save({'model':{k:v.cpu() for k,v in model.state_dict().items()},'step':step if 'step' in locals() else 0},folder/'failed_checkpoint.pt');write(f'fits/{tag}/failure.json',{'error':repr(exc),'seconds':time.monotonic()-start});raise
  finally:budget.duration('fit_time',time.monotonic()-start,tag)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['D','S']);p.add_argument('seed',type=int);p.add_argument('year',type=int);args=p.parse_args();fit(args.model,args.seed,args.year)
