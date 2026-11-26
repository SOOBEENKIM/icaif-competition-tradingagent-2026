"""Original price-only reduction inspired by Diffolio, not author reproduction."""
import numpy as np
import torch
from torch import nn
class Denoiser(nn.Module):
 def __init__(self):
  super().__init__();self.asset=nn.Linear(14,64);self.temporal=nn.Linear(4,64);self.noisy=nn.Linear(2,64)
  self.cross=nn.ModuleList([nn.MultiheadAttention(64,4,dropout=.1,batch_first=True) for _ in range(2)])
  self.market=nn.ModuleList([nn.MultiheadAttention(64,4,dropout=.1,batch_first=True) for _ in range(2)])
  self.norm=nn.ModuleList([nn.LayerNorm(64) for _ in range(4)])
  self.ff=nn.ModuleList([nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64)) for _ in range(2)])
  self.out=nn.Linear(64,1)
 def forward(self,x,t,condition,history,sector):
  b,n=x.shape;h=self.asset(condition)+self.noisy(torch.stack([x,t[:,None].expand(b,n)/99],dim=-1));hist=self.temporal(history).reshape(b*n,14,64)
  attention=None
  for z in range(2):
   a,_=self.cross[z](h.reshape(b*n,1,64),hist,hist,need_weights=False)
   h=self.norm[2*z](h+a.reshape(b,n,64))
   sec=torch.stack([h[:,sector==s].mean(dim=1) for s in range(6)],dim=1);tokens=torch.cat([h,sec,h.mean(dim=1,keepdim=True)],dim=1)
   a,attention=self.market[z](tokens,tokens,tokens,need_weights=True,average_attn_weights=True)
   h=self.norm[2*z+1](h+a[:,:n]);h=h+self.ff[z](h)
  return self.out(h).squeeze(-1),attention[:,:n,:n]
def schedule():
 t=torch.linspace(0,100,101,dtype=torch.float32);a=torch.cos((t/100+.008)/1.008*torch.pi/2)**2;a=a/a[0]
 beta=torch.clamp(1-a[1:]/a[:-1],max=.999);return torch.cumprod(1-beta,dim=0)
def sample(model,condition,history,sector,ab,seed=20261004,return_diagnostics=False):
 clipped=0;total=0
 torch.manual_seed(seed);x=torch.randn(64,30);c=condition.expand(64,-1,-1);h=history.expand(64,-1,-1,-1)
 times=np.unique(np.linspace(99,0,20).astype(int))[::-1];model.eval()
 with torch.inference_mode():
  for p,t in enumerate(times):
   e,_=model(x,torch.full((64,),int(t)),c,h,sector);clean=(x-torch.sqrt(1-ab[t])*e)/torch.sqrt(ab[t])
   # Fixed normalized training-scale bound; not selected using diagnostic performance.
   clipped+=int(((clean < -10.0)|(clean >10.0)).sum().item());total+=clean.numel()
   clean=torch.clamp(clean,min=-10.0,max=10.0)
   if p+1==len(times):x=clean
   else:
    nxt=times[p+1];x=torch.sqrt(ab[nxt])*clean+torch.sqrt(1-ab[nxt])*e
 return (x.numpy(),{'predicted_clean_coordinates_clipped':clipped,'all_step_predicted_clean_coordinates':total,'fraction':clipped/total}) if return_diagnostics else x.numpy()
