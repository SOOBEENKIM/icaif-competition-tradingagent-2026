import time,json,torch,numpy as np
from common import H,write,Budget,Heavy
from models import Diffolio,STABLE,sample
from train import tensors
z=np.load(H/'features.npz');mask=z['valid']&(z['days']<'2024');device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');torch.set_num_threads(4);results={}
with Heavy():
 for name,cls in [('D',Diffolio),('S',STABLE)]:
  model=cls().to(device);C,_=tensors(name,z,mask,device);ii=np.flatnonzero(mask)[:32];x=torch.randn((32,30) if name=='D' else (32,20,30),device=device);t=torch.ones(32,device=device)*20;start=time.monotonic()
  for k in range(12):
   model.zero_grad(set_to_none=True);p,_=model(x,t,*[c[ii] for c in C]);p.square().mean().backward()
  if device.type=='mps':torch.mps.synchronize()
  elapsed=time.monotonic()-start;Budget().use('origins',1,'untrainedshape '+name);start=time.monotonic();v=sample(model,name,[c[ii[:1]] for c in C],20261004,device);infer=time.monotonic()-start;results[name]={'device':str(device),'backward_without_optimizer_updates':12,'fit_count':0,'step_seconds':elapsed/12,'inference_seconds':infer,'sample_shape':list(v.shape),'finite':bool(np.isfinite(v).all()),'parameters':sum(p.numel() for p in model.parameters())}
write('throughput.json',results);print(json.dumps(results,indent=2))
