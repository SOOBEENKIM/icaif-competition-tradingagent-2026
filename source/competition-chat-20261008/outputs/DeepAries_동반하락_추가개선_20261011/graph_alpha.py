"""Permutation-equivariant cross-asset attention return expert; no stock ID."""
import numpy as np,torch
from torch import nn
from features import features
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.n1=nn.LayerNorm(32);self.qkv=nn.Linear(32,96);self.out=nn.Linear(32,32);self.n2=nn.LayerNorm(32);self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32));self.drop=nn.Dropout(.1)
    def forward(self,x):
        b,n,_=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,n,3,4,8).permute(2,0,3,1,4).unbind(0)
        attention=torch.softmax(q@k.transpose(-1,-2)/(8**.5),dim=-1);context=(attention@v).transpose(1,2).reshape(b,n,32)
        x=x+self.drop(self.out(context));return x+self.ff(self.n2(x))
class GraphAlpha(nn.Module):
    def __init__(self):
        super().__init__();self.sector=nn.Embedding(6,4);self.input=nn.Linear(69,32);self.blocks=nn.Sequential(Block(),Block());self.output=nn.Linear(32,2)
    def forward(self,x,sectors):
        z=self.input(torch.cat([x,self.sector(sectors)[None].expand(len(x),-1,-1)],-1));p=self.output(self.blocks(z));return p-p.mean(1,keepdim=True)
class GraphExpert:
    def __init__(self,path):
        self.spec=torch.load(path,map_location='cpu',weights_only=False);self.models=[]
        for state in self.spec['states']:
            m=GraphAlpha();m.load_state_dict(state);m.eval();self.models.append(m)
    @torch.inference_mode()
    def predict(self,o,index):
        x=features(o['aligned_intraday'],o['joint_metadata'],o['deep_X'])[:,:65]
        x=np.clip((x-self.spec['feature_mean'])/self.spec['feature_std'],-8,8).astype('float32')
        p=np.stack([m(torch.from_numpy(x)[None],torch.tensor(self.spec['sector_codes']))[0,:,index].numpy() for m in self.models])
        return p*self.spec['target_scale'][index]*self.spec['calibration_beta'][index]
