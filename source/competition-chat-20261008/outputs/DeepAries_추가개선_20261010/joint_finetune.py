"""Correct stored-action PPO. Joint forecast, portfolio and portfolio-level duration."""
from pathlib import Path
import sys,argparse,json,time,math
import numpy as np,torch
from torch.distributions import Normal,Categorical
from sklearn.covariance import LedoitWolf
OUTPUT=Path(__file__).resolve().parent;sys.path.insert(0,str(OUTPUT.parent/'DeepAries_본대회준비_20261010/agent'))
from model import Encoder,DURATIONS
OUTPUT=Path(__file__).resolve().parent;R=OUTPUT.parents[1];H=R/'work/deeparies_joint_v2';sys.path.insert(0,str(R/'outputs/DeepAries_본대회준비_20261010/agent'));sys.path.append(str(R/'outputs/ICAIF2026_모의대회/agent'))
from base_optimizer import optimize,SYMBOLS
from replay import fill
HD=np.array([1,1,5,20],float)
class Joint(torch.nn.Module):
 def __init__(self):
  super().__init__();self.encoder=Encoder();self.local=torch.nn.Sequential(torch.nn.Linear(147+4,96),torch.nn.Tanh(),torch.nn.Linear(96,64),torch.nn.Tanh())
  self.condition=torch.nn.Embedding(4,64);self.offset=torch.nn.Linear(64,1);self.vol=torch.nn.Linear(64,1);self.pooled=torch.nn.Sequential(torch.nn.Linear(64+3,64),torch.nn.Tanh());self.duration=torch.nn.Linear(64,4);self.value=torch.nn.Linear(64,4);self.reliability=torch.nn.Parameter(torch.full((3,),-2.2))
  torch.nn.init.zeros_(self.offset.weight);torch.nn.init.zeros_(self.offset.bias);torch.nn.init.zeros_(self.duration.weight);torch.nn.init.zeros_(self.duration.bias)
 def feature(self,x,m,extra):
  z,p=self.encoder(x,m);f=torch.zeros((len(x),31,147),dtype=x.dtype);f[:,:30,:128]=z;f[:,:30,128:131]=p;f[:,:30,131:141]=m;f[:,:,141:147]=extra
  return f,p
 def heads(self,f,st,a=None):
  local=self.local(torch.cat([f,st],-1));context=torch.stack([st[:,30,0],st[:,0,2],f[:,0,-1]],-1);g=self.pooled(torch.cat([local.mean(1),context],-1));logits=self.duration(g);values=self.value(g)
  if a is None:return logits,values
  k=torch.tensor([0,0,1,2])[a];pred=f[:,:30,128:131].gather(2,k[:,None,None].expand(-1,30,1)).squeeze(-1)
  prior=self.encoder.prior.T[k];alpha=torch.sigmoid(self.reliability[k])[:,None];p=(1-alpha)*prior+alpha*pred
  scale=torch.tensor(np.sqrt(HD),dtype=f.dtype)[a,None];base=p*scale
  z=local[:,:30]+self.condition(a)[:,None];mu=base+.005*torch.tanh(self.offset(z).squeeze(-1));sd=.0005+.002*torch.sigmoid(self.vol(z).squeeze(-1))
  return logits,values,mu,sd

def state(cash,q,known,peak):
 nav=float(cash+q@known);peak=max(peak,nav);current=q*known/nav;s=np.column_stack([np.r_[current,cash/nav],np.full(31,cash/nav),np.full(31,1-nav/peak),np.full(31,np.log(nav/1e6))]).astype('float32');return s,current,peak

def extra(data,i):
 return data['intraday'][i]

def rollout(model,data,covs,indices,rng,det=False,risk=1.,budget=.95,round_cost=False):
 cash=1e6;q=np.zeros(30);peak=1e6;rows=[];p=0
 model.eval()
 with torch.no_grad():
  while p<len(indices):
   i=indices[p];di=int(data['day_index'][i]);st,current,peak=state(cash,q,data['known'][i],peak);ex=extra(data,i)
   f,_=model.feature(torch.from_numpy(data['X'][di:di+1]),torch.from_numpy(data['meta'][di:di+1]),torch.from_numpy(ex[None]));logits,vs=model.heads(f,torch.from_numpy(st[None]));cat=Categorical(logits=logits);a=torch.zeros(1,dtype=torch.long) if round_cost else (logits.argmax(1) if det else cat.sample());_,_,mu,sd=model.heads(f,torch.from_numpy(st[None]),a);norm=Normal(mu,sd);u=mu if det else norm.sample();logp=(0 if round_cost else cat.log_prob(a))+norm.log_prob(u).sum(1);L=min(DURATIONS[int(a)],len(indices)-p)
   w,detail=optimize(u[0].numpy(),covs[di]*HD[int(a)],current,risk,budget)
   start=float(cash+q@data['opening'][i]);fee=0.
   if w is not None and data['valid'][i]:cash,q,_,fee=fill(cash,q,data['opening'][i],w)
   # Duration reward includes fee at entry, and all held period returns.
   rets=[];prev=start
   for k in range(L):
    endpoint=indices[p+k]+1;end=float(cash+q@data['opening'][endpoint]);rets.append(math.log(end/prev));prev=end
   reward=100*sum(.999**k*v for k,v in enumerate(rets))
   # Mark drawdown at all observed held endpoints, not just decisions.
   path=np.array([cash+q@data['opening'][indices[p+k]+1] for k in range(L)]);peak=max(peak,float(path.max()))
   rows.append(dict(di=di,extra=ex,state=st,action=int(a),sample=u[0],logp=float(logp),value=float(vs[0,int(a)]),length=L,reward=reward,fees=fee))
   p+=L
  if rows:
   endpoint=indices[-1]+1;di=int(data['day_index'][endpoint]);st,_,_=state(cash,q,data['known'][endpoint],peak);f,_=model.feature(torch.from_numpy(data['X'][di:di+1]),torch.from_numpy(data['meta'][di:di+1]),torch.from_numpy(extra(data,endpoint)[None]));logits,values=model.heads(f,torch.from_numpy(st[None]));a=0 if round_cost else int(logits.argmax(1));rows[-1]['bootstrap_value']=float(values[0,a])
 return rows

def main():
 pa=argparse.ArgumentParser();pa.add_argument('--seed',type=int,default=20261010);pa.add_argument('--epochs',type=int,default=128);pa.add_argument('--risk',type=float,default=1.);pa.add_argument('--prior-anchor',action='store_true');pa.add_argument('--forecast-seed',type=int,default=20261010);pa.add_argument('--budget',type=float,default=.95);pa.add_argument('--round-cost',action='store_true');pa.add_argument('--warmstart');args=pa.parse_args();torch.set_num_threads(4);torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
 data={k:v.copy() for k,v in np.load(H/'data.npz').items()};lr=np.diff(np.log(data['close']),axis=0);covs={di:LedoitWolf().fit(lr[max(0,di-61):di-1]).covariance_ for di in np.unique(data['day_index'][data['events']])};
 if args.prior_anchor:
  from hybrid_joint import HybridJoint
  model=HybridJoint();covs={di:model.statistical_cov.numpy()/20 for di in covs}
 else:model=Joint()
 model.encoder.load_state_dict(torch.load(H/f'fits/forecast_{args.forecast_seed}/checkpoint.pt',weights_only=False)['state_dict'])
 if args.warmstart:model.load_state_dict(torch.load(args.warmstart,weights_only=False)['state_dict'])
 opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=1e-5),dict(params=[p for n,p in model.named_parameters() if not n.startswith('encoder.')],lr=1e-4)],weight_decay=.001)
 folder=OUTPUT/f'fits/{"hybrid" if args.prior_anchor else "joint"}_{args.seed}_risk{args.risk:g}_budget{args.budget:g}{"_roundcost" if args.round_cost else ""}';folder.mkdir(parents=True,exist_ok=False);history=[];start=time.time();events=data['events']
 for epoch in range(args.epochs):
  trajectories=[]
  for _ in range(4):
   length=70 if args.round_cost else 350;begin=int(rng.integers(0,len(events)-length));trajectories.append(rollout(model,data,covs,events[begin:begin+length],rng,risk=args.risk,budget=args.budget,round_cost=args.round_cost))
  samples=[]
  for rows in trajectories:
   carry=0.
   for j in reversed(range(len(rows))):
    d=rows[j];nextv=rows[j+1]['value'] if j+1<len(rows) else d.get('bootstrap_value',0.);gamma=.999**d['length'];delta=d['reward']+gamma*nextv-d['value'];carry=delta+gamma*.95**(d['length']/7)*carry;samples.append((d,carry,carry+d['value']))
  st=torch.tensor(np.stack([d['state'] for d,_,_ in samples]));extras=torch.tensor(np.stack([d['extra'] for d,_,_ in samples]));di=np.array([d['di'] for d,_,_ in samples]);actions=torch.tensor([d['action'] for d,_,_ in samples]);u=torch.stack([d['sample'] for d,_,_ in samples]);oldlp=torch.tensor([d['logp'] for d,_,_ in samples]);adv=torch.tensor([v for _,v,_ in samples]);adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8);target=torch.tensor([v for _,_,v in samples],dtype=torch.float32);losses=[]
  model.train()
  for _ in range(2):
   for b in torch.randperm(len(samples)).split(48):
    ii=di[b.numpy()];f,pred=model.feature(torch.from_numpy(data['X'][ii]),torch.from_numpy(data['meta'][ii]),extras[b]);logits,v,mu,sd=model.heads(f,st[b],actions[b]);cat=Categorical(logits=logits);norm=Normal(mu,sd);lp=(0 if args.round_cost else cat.log_prob(actions[b]))+norm.log_prob(u[b]).sum(1);ratio=(lp-oldlp[b]).clamp(-20,20).exp();policy=-torch.minimum(ratio*adv[b],ratio.clamp(.8,1.2)*adv[b]).mean();val=v.gather(1,actions[b,None]).squeeze(1)
    y=torch.from_numpy(data['Y'][ii]);scale=.025;aux=torch.nn.functional.smooth_l1_loss(pred/scale,y/scale)
    loss=policy+.2*torch.nn.functional.smooth_l1_loss(val,target[b])+.2*aux-(0 if args.round_cost else .003*cat.entropy().mean());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step();losses.append(float(loss.detach()))
  record=dict(epoch=epoch+1,loss=float(np.mean(losses)),samples=len(samples),mean_duration=float(np.mean([d['length'] for d,_,_ in samples])),elapsed_seconds=time.time()-start);history.append(record)
  if epoch%8==0 or epoch==args.epochs-1:print(json.dumps(record),flush=True)
  if (epoch+1)%16==0 or epoch==args.epochs-1:torch.save(dict(state_dict=model.state_dict(),seed=args.seed,epoch=epoch+1,risk=args.risk,training='2021-2025 only',mock_used_for_gradients=False,prior_anchor=args.prior_anchor,budget=args.budget,round_cost=args.round_cost),folder/f'epoch_{epoch+1}.pt')
  (folder/'history.json').write_text(json.dumps(history,indent=2)+'\n')
 print('JOINT_TRAINING_COMPLETED',flush=True)
if __name__=='__main__':main()
