"""Cross-asset return expert trained with missing nodes; no stock identity."""
import numpy as np,torch
from torch import nn
from features import features

def masked_features(ex,metadata,daily,valid):
    valid=np.asarray(valid,bool)
    if valid.shape!=(30,) or not valid.any():raise ValueError('No complete asset input')
    x=features(ex,metadata,daily)[:,:65]
    e=np.asarray(ex,float)[:30]
    x[:,16]=e[:,0]-e[valid,0].mean()
    x[:,17:23]=e[valid].mean(0)
    x[~valid]=0
    return x

class Block(nn.Module):
    def __init__(self):
        super().__init__();self.n1=nn.LayerNorm(32);self.qkv=nn.Linear(32,96);self.out=nn.Linear(32,32);self.n2=nn.LayerNorm(32);self.ff=nn.Sequential(nn.Linear(32,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32));self.drop=nn.Dropout(.1)
    def forward(self,x,valid):
        b,n,_=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,n,3,4,8).permute(2,0,3,1,4).unbind(0)
        scores=(q@k.transpose(-1,-2)/(8**.5)).masked_fill(~valid[:,None,None,:],-torch.inf)
        context=(scores.softmax(-1)@v).transpose(1,2).reshape(b,n,32)
        x=x+self.drop(self.out(context));return (x+self.ff(self.n2(x)))*valid[:,:,None]

class PartialGraph(nn.Module):
    def __init__(self):
        super().__init__();self.sector=nn.Embedding(6,4);self.input=nn.Linear(69,32);self.blocks=nn.ModuleList([Block(),Block()]);self.output=nn.Linear(32,2)
    def forward(self,x,sectors,valid=None):
        if valid is None:valid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
        if not valid.any(1).all():raise ValueError('All nodes masked')
        z=self.input(torch.cat([x,self.sector(sectors)[None].expand(len(x),-1,-1)],-1))*valid[:,:,None]
        for block in self.blocks:z=block(z,valid)
        p=self.output(z);mean=(p*valid[:,:,None]).sum(1,keepdim=True)/valid.sum(1)[:,None,None]
        return (p-mean)*valid[:,:,None]

class PartialExpert:
    def __init__(self,path):
        self.spec=torch.load(path,map_location='cpu',weights_only=False);self.models=[]
        for state in self.spec['states']:
            model=PartialGraph();model.load_state_dict(state);model.eval();self.models.append(model)
    @torch.inference_mode()
    def predict(self,o,index):
        valid=np.asarray(o['partial_valid_mask'],bool)
        x=masked_features(o['partial_intraday'],o['joint_metadata'],o['deep_X'],valid)
        x=np.clip((x-self.spec['feature_mean'])/self.spec['feature_std'],-8,8).astype('float32');x[~valid]=0
        predictions=np.stack([m(torch.from_numpy(x)[None],torch.tensor(self.spec['sector_codes']),torch.from_numpy(valid)[None])[0,:,index].numpy() for m in self.models])
        return predictions*self.spec['target_scale'][index]*self.spec['calibration_beta'][index]
