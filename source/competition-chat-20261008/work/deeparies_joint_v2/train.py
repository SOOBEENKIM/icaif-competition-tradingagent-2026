from pathlib import Path
import argparse,json,time,torch,numpy as np
from model import Encoder,HORIZONS
H=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=20261010);p.add_argument('--epochs',type=int,default=40);args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed)
z=np.load(H/'data.npz',allow_pickle=False);indices=z['train'];X=torch.from_numpy(z['X'][indices]);M=torch.from_numpy(z['meta'][indices]);Y=torch.from_numpy(z['Y'][indices]);dates=z['days']
model=Encoder();scale=float(Y.std());model.prior.data.copy_(Y.mean(0));opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.001);history=[];start=time.time();folder=H/'fits'/f'forecast_{args.seed}';folder.mkdir(parents=True,exist_ok=False)
for epoch in range(args.epochs):
 model.train();losses=[]
 for b in torch.randperm(len(indices)).split(48):
  _,pred=model(X[b],M[b]);res=(pred-Y[b])/scale;p=pred-pred.mean(1,keepdim=True);t=Y[b]-Y[b].mean(1,keepdim=True);corr=(p*t).sum(1)/(torch.sqrt((p*p).sum(1)*(t*t).sum(1))+1e-8)
  loss=torch.nn.functional.smooth_l1_loss(res,torch.zeros_like(res))+.05*(1-corr.mean())+.001*(pred-model.prior[None]).square().mean()/scale**2
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss.detach()))
 record=dict(epoch=epoch+1,loss=float(np.mean(losses)),elapsed_seconds=time.time()-start);history.append(record)
 if epoch%4==0 or epoch==args.epochs-1:print(json.dumps(dict(stage='forecaster',seed=args.seed,**record)),flush=True)
 torch.save(dict(state_dict=model.state_dict(),seed=args.seed,epochs=epoch+1,target='open_t to open_t+h log return / sqrt(h)',training_last_target=dates[indices[-1]+20],scale=scale),folder/'checkpoint.pt')
 (folder/'history.json').write_text(json.dumps(history,indent=2)+'\n')
model.eval();features=[];forecasts=[]
with torch.no_grad():
 for ix in torch.arange(len(z['days'])).split(32):
  f,y=model(torch.from_numpy(z['X'][ix]),torch.from_numpy(z['meta'][ix]));features.append(f.cpu());forecasts.append(y.cpu())
f=torch.cat(features);y=torch.cat(forecasts);torch.save(dict(encoded=f,forecasts=y),folder/'features.pt');print('FORECAST_TRAINING_COMPLETE',args.seed,flush=True)
