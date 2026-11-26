from pathlib import Path
import numpy as np,torch
from model import Encoder
R=Path(__file__).resolve().parent
H=R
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

