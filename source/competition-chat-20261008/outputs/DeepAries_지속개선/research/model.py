"""Private DeepAries extension: original20-step backbone + joint duration/allocation."""
from pathlib import Path
from types import SimpleNamespace
import sys,torch,numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'work/DeepAries'))
from models.ppo import ADA_PPO
HORIZONS=(1,5,20)
DURATIONS=(1,7,35,140)
class Encoder(torch.nn.Module):
 def __init__(self):
  super().__init__()
  c=SimpleNamespace(model='iTransformer',seq_len=20,pred_len=20,d_model=64,c_out=1,horizons=list(HORIZONS),output_attention=False,embed='timeF',freq='d',dropout=0.,factor=5,n_heads=4,d_ff=128,e_layers=1,activation='gelu',dec_in=6,use_adappo=True)
  self.core=ADA_PPO('iTransformer',c,'coupled20');self.asset_id=torch.nn.Embedding(30,128)
  self.metadata=torch.nn.Sequential(torch.nn.Linear(10,128),torch.nn.Tanh());self.cross=torch.nn.MultiheadAttention(128,4,batch_first=True)
  self.norm=torch.nn.LayerNorm(128);self.forecast=torch.nn.Linear(128,3);self.prior=torch.nn.Parameter(torch.zeros(30,3))
  torch.nn.init.normal_(self.asset_id.weight,std=.02);torch.nn.init.zeros_(self.forecast.weight);torch.nn.init.zeros_(self.forecast.bias)
 def forward(self,x,meta):
  n=len(x);z=self.core.model(x[:,:30].reshape(n*30,20,6),None,None,None);z=self.core.shared_rep(self.core.Temporal(z)).reshape(n,30,128)
  z=z+self.asset_id(torch.arange(30,device=x.device))[None]+self.metadata(meta)
  a,_=self.cross(z,z,z,need_weights=False);z=self.norm(z+a)
  return z,self.forecast(z)+self.prior[None]
class JointPolicy(torch.nn.Module):
 def __init__(self,feature_dim=141):
  super().__init__();self.local=torch.nn.Sequential(torch.nn.Linear(feature_dim+4,96),torch.nn.Tanh(),torch.nn.Linear(96,64),torch.nn.Tanh())
  self.condition=torch.nn.Embedding(len(DURATIONS),64);self.mu=torch.nn.Linear(64,1);self.sd=torch.nn.Linear(64,1)
  self.global_net=torch.nn.Sequential(torch.nn.Linear(64+6,64),torch.nn.Tanh());self.horizon=torch.nn.Linear(64,len(DURATIONS));self.value=torch.nn.Linear(64,len(DURATIONS))
  torch.nn.init.zeros_(self.mu.weight);torch.nn.init.zeros_(self.mu.bias);torch.nn.init.zeros_(self.horizon.weight);torch.nn.init.zeros_(self.horizon.bias)
 def heads(self,f,state):
  local=self.local(torch.cat([f,state],dim=-1));p=f[:,:30,128:131]
  context=torch.stack([state[:,30,0],state[:,0,2],state[:,0,3],p[:,:,2].mean(1),p[:,:,2].std(1,unbiased=False),f[:,0,-1]],dim=1)
  pooled=self.global_net(torch.cat([local.mean(1),context],dim=-1))
  return local,self.horizon(pooled),self.value(pooled)
 def conditional(self,local,actions,forecasts):
  joined=local+self.condition(actions)[:,None]
  # A return forecast supplies a learned initialization, not a hand-selected stock rule.
  k=torch.tensor([0,0,1,2],device=actions.device)[actions];base=forecasts.gather(2,k[:,None,None].expand(-1,31,1)).squeeze(-1)
  mu=base/.04+self.mu(joined).squeeze(-1);sd=.015+.10*torch.sigmoid(self.sd(joined).squeeze(-1))
  return mu,sd

def weights(scores):
 z=np.asarray(scores,dtype=float);z-=z.max();mass=np.exp(z);free=np.ones(31,bool);w=np.zeros(31);remaining=1.
 for _ in range(31):
  trial=remaining*mass[free]/mass[free].sum();ix=np.flatnonzero(free);hit=ix[(ix<30)&(trial>.3)]
  if not len(hit):w[free]=trial;break
  w[hit]=.3;remaining-=.3*len(hit);free[hit]=False
 # Fixed shared95% maximum target exposure chosen in previous mock development.
 stock=w[:30]
 if stock.sum()>.95:stock*=.95/stock.sum()
 return stock
