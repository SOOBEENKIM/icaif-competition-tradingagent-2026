"""Equation-based core implementations. Unspecified choices are explicitly registered."""
import math,numpy as np,torch
from torch import nn
from torch.nn import functional as F

def timestep(t,width=32):
 f=torch.exp(-math.log(10000)*torch.arange(width//2,device=t.device)/(width//2-1));a=t[:,None]*f[None];return torch.cat([a.sin(),a.cos()],dim=-1)
class Diffolio(nn.Module):
 def __init__(self):
  super().__init__();self.query=nn.Linear(33,128);self.asset=nn.Linear(11,128);self.system=nn.Linear(63,128)
  self.cq=nn.Linear(128,128);self.ck=nn.Linear(128,128);self.cv=nn.Linear(128,128);self.co=nn.Linear(128,128)
  self.sq=nn.Linear(128,128);self.sk=nn.Linear(128,128);self.sv=nn.Linear(128,128);self.so=nn.Linear(128,128)
  self.cn=nn.LayerNorm(128);self.sn=nn.LayerNorm(128);self.cf=nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Linear(512,128));self.sf=nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Linear(512,128));self.decode=nn.Linear(128,1)
 def context(self,asset,macro):
  # B,M,N,F -> B,N,H,M,Dh, shared asset-level layers.
  b,m,n,f=asset.shape;z=self.asset(asset.permute(0,2,1,3));k=self.ck(z).reshape(b,n,m,4,32).permute(0,1,3,2,4);v=self.cv(z).reshape(b,n,m,4,32).permute(0,1,3,2,4);sys=self.system(macro.permute(0,2,1));return k,v,sys
 def forward(self,x,t,asset=None,macro=None,context=None):
  b,n=x.shape;k,v,sys=context if context is not None else self.context(asset,macro);e=timestep(t)[:,None].expand(b,n,32);q=self.query(torch.cat([x[:,:,None],e],dim=-1));q=self.cq(q).reshape(b,n,4,1,32)
  k=k.expand(b,-1,-1,-1,-1).contiguous();v=v.expand(b,-1,-1,-1,-1).contiguous()
  att=F.scaled_dot_product_attention(q,k,v).squeeze(-2).reshape(b,n,128);a=self.co(att);h=a+self.cf(self.cn(a));z=torch.cat([h,sys.expand(b,-1,-1)],dim=1);tokens=z.shape[1]
  Q=self.sq(z).reshape(b,tokens,4,32).transpose(1,2);K=self.sk(z).reshape(b,tokens,4,32).transpose(1,2);V=self.sv(z).reshape(b,tokens,4,32).transpose(1,2);A=torch.softmax(Q@K.transpose(-1,-2)/math.sqrt(32),dim=-1);s=self.so((A@V).transpose(1,2).reshape(b,tokens,128));h2=s+self.sf(self.sn(s));return self.decode(h2[:,:n]).squeeze(-1),A.mean(dim=1)[:,:n,:n]
class ResBlock(nn.Module):
 def __init__(self,cin,cout):
  super().__init__();self.c1=nn.Conv1d(cin,cout,3,padding=1);self.c2=nn.Conv1d(cout,cout,3,padding=1);self.n1=nn.GroupNorm(4,cout);self.n2=nn.GroupNorm(4,cout);self.cond=nn.Linear(64,cout);self.skip=nn.Conv1d(cin,cout,1) if cin!=cout else nn.Identity()
 def forward(self,x,c):
  h=F.silu(self.n1(self.c1(x)))+self.cond(c)[:,:,None];return self.skip(x)+self.c2(F.silu(self.n2(h)))
class ConditionalUNet(nn.Module):
 def __init__(self):
  super().__init__();self.condition=nn.Linear(32,64);self.time=nn.Linear(32,64);self.initial=nn.Conv1d(1,32,3,padding=1);self.down1=ResBlock(32,32);self.down2=ResBlock(32,64);self.mid=ResBlock(64,64);self.up=ResBlock(96,32);self.output=nn.Conv1d(32,1,3,padding=1)
 def forward(self,x,t,c):
  cc=F.silu(self.condition(c)+self.time(timestep(t)));h=self.down1(self.initial(x[:,None]),cc);low=self.down2(F.avg_pool1d(h,2),cc);low=self.mid(low,cc);up=F.interpolate(low,size=20,mode='linear',align_corners=False);return self.output(self.up(torch.cat([h,up],dim=1),cc)).squeeze(1)
class STABLE(nn.Module):
 def __init__(self):
  super().__init__();self.macro=nn.Linear(10,16);self.corporate=nn.Linear(12,16);self.unet=ConditionalUNet();self.gate=nn.Linear(32,1)
 def context(self,m,c):
  b,n,_=c.shape;hm=self.macro(m)[:,None].expand(b,n,16);hc=self.corporate(c);full=torch.cat([hm,hc],dim=-1);shared=torch.cat([hm,torch.zeros_like(hc)],dim=-1);g=2*torch.sigmoid(self.gate(full));return full,shared,g
 def forward(self,x,t,macro=None,corp=None,context=None):
  # B,20,30. Each stock has per-stock UNet, two evaluations with sharedparameters.
  b,l,n=x.shape;full,shared,g=context if context is not None else self.context(macro,corp);full=full.expand(b,-1,-1);shared=shared.expand(b,-1,-1);g=g.expand(b,-1,-1)
  xx=x.permute(0,2,1).reshape(b*n,l);tt=t[:,None].expand(b,n).reshape(-1);bothx=torch.cat([xx,xx]);botht=torch.cat([tt,tt]);bothc=torch.cat([shared.reshape(b*n,32),full.reshape(b*n,32)]);a,f=self.unet(bothx,botht,bothc).chunk(2);eps=a+g.reshape(b*n,1)*(f-a);return eps.reshape(b,n,l).permute(0,2,1),g

def schedule(model,device):return torch.cumprod(1-torch.linspace(1e-4,.02,1000 if model=='D' else 200,device=device),dim=0)
@torch.inference_mode()
def sample(model,name,ctx,seed,device):
 torch.manual_seed(int(seed));k=100 if name=='D' else 50;shape=(k,30) if name=='D' else (k,20,30);x=torch.randn(shape,device=device);ab=schedule(name,device);ts=np.unique(np.linspace(len(ab)-1,0,50 if name=='D' else 30).astype(int))[::-1];model.eval()
 context=model.context(*ctx)
 for pos,t in enumerate(ts):
  eps,_=model(x,torch.full((k,),int(t),device=device),context=context);clean=(x-(1-ab[t]).sqrt()*eps)/ab[t].sqrt()
  x=clean if pos==len(ts)-1 else ab[ts[pos+1]].sqrt()*clean+(1-ab[ts[pos+1]]).sqrt()*eps
 return x.cpu().numpy()
