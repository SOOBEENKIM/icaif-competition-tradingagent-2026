"""Separate forecast correction. Existing DeepAries remains the core agent."""
from pathlib import Path
import numpy as np,torch
from torch import nn
ROOT=Path(__file__).resolve().parent

def inputs(x,m,e):
    return np.concatenate([np.asarray(x)[:,:30].reshape(len(x),30,120),np.asarray(m),np.asarray(e)[:,:30]],axis=2).astype('float32')

class Correction(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('mean',torch.zeros(136));self.register_buffer('std',torch.ones(136));self.register_buffer('prior',torch.zeros(30,3));self.embedding=nn.Embedding(30,8);self.local=nn.Sequential(nn.Linear(144,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,64),nn.GELU());self.cross=nn.MultiheadAttention(64,4,batch_first=True,dropout=.1);self.norm=nn.LayerNorm(64);self.head=nn.Linear(64,3)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):
        f=((x-self.mean)/self.std).clamp(-8,8);ids=torch.arange(30,device=x.device);emb=self.embedding(ids)[None].expand(len(x),-1,-1);z=self.local(torch.cat([f,emb],-1));a,_=self.cross(z,z,z,need_weights=False);p=self.head(self.norm(z+a))+self.prior[None];return p-p.mean(1,keepdim=True)

class AlignedNetHead:
    def __init__(self,h):
        self.h=h;self.models=[];self.specs=[]
        for seed in [20261031,20261032]:
            spec=torch.load(ROOT/f'aligned_net_{seed}.pt',map_location='cpu',weights_only=False);model=Correction();model.load_state_dict(spec['state_dict']);model.eval();self.models.append(model);self.specs.append(spec)
        self.spec=dict(horizon_days=h/7,selection={'method':'mean three-horizon2024 RankIC across saved epochs; two separately selected seeds'})
    @torch.inference_mode()
    def predict_members(self,o):
        f=inputs(np.array(o['deep_X'])[None],np.array(o['joint_metadata'])[None],np.array(o['aligned_intraday'])[None]);k={1:0,7:1,35:2}[self.h];p=[]
        for model,spec in zip(self.models,self.specs):
            raw=model(torch.from_numpy(f))[0,:,k].numpy()*spec['target_scales'][k]*spec['calibration_beta'][k];p.append(np.clip(raw,-spec['training_abs_cap'][k],spec['training_abs_cap'][k])/(self.h/7))
        return np.array(p)
    def predict(self,o):return np.mean(self.predict_members(o),axis=0)
