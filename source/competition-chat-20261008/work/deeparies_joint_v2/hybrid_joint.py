import json,torch,numpy as np
from joint import Joint,H,R,HD
P=json.loads((R/'outputs/ICAIF2026_모의대회/agent/prior.json').read_text())
class HybridJoint(Joint):
 def __init__(self):
  super().__init__();self.register_buffer('statistical_prior',torch.tensor(P['mean'],dtype=torch.float32));self.register_buffer('statistical_cov',torch.tensor(P['covariance'],dtype=torch.float32))
  self.reliability.data.fill_(-2.2)
 def heads(self,f,st,a=None):
  local=self.local(torch.cat([f,st],-1));context=torch.stack([st[:,30,0],st[:,0,2],f[:,0,-1]],-1);g=self.pooled(torch.cat([local.mean(1),context],-1));logits=self.duration(g);values=self.value(g)
  if a is None:return logits,values
  k=torch.tensor([0,0,1,2])[a];pred=f[:,:30,128:131].gather(2,k[:,None,None].expand(-1,30,1)).squeeze(-1);prior=self.encoder.prior.T[k];alpha=torch.sigmoid(self.reliability[k])[:,None];h=torch.tensor(HD,dtype=f.dtype)[a,None]
  base=self.statistical_prior[None]*h/20+alpha*(pred-prior)*h.sqrt()
  joined=local[:,:30]+self.condition(a)[:,None];mu=base+.002*torch.tanh(self.offset(joined).squeeze(-1));sd=.0003+.001*torch.sigmoid(self.vol(joined).squeeze(-1))
  return logits,values,mu,sd
