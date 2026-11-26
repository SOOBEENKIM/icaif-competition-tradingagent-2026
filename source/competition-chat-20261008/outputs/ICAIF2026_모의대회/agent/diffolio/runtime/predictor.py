"""Runnable corrected Diffolio predictor; no label or future quote input."""
import json,numpy as np,torch
from .common import H,PARENT,sha
from .diffolio import Diffolio,transform_features,draw
from .mean_head import recenter

class CorrectedDiffolio:
    def __init__(self,seed,stage='final',device='mps'):
        if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS backend unavailable')
        self.seed=seed;self.device=torch.device(device);self.stage=stage
        p=PARENT/'fits'/f'{stage}_{seed}'/'checkpoint.pt';c=torch.load(p,map_location='cpu',weights_only=False);self.scale=c['scale'];self.model=Diffolio().to(self.device);self.model.load_state_dict(c['model']);self.model.eval()
        folder=H/'mean_heads'/f'{stage}_{seed}';info=json.loads((folder/'completed.json').read_text());assert sha(p)==info['source_checkpoint_hash'] and sha(folder/'head.npz')==info['head_hash']
        z=np.load(folder/'head.npz');self.head={k:z[k] for k in z.files};z.close();self.beta=json.loads((H/'calibration'/f'{seed}.json').read_text())['beta']

    @torch.inference_mode()
    def predict(self,raw_asset,raw_macro):
        assert raw_asset.shape==(1,63,30,11) and raw_macro.shape==(1,63,8)
        assert np.isfinite(raw_asset).all() and np.isfinite(raw_macro).all()
        A,M,_=transform_features({'asset':raw_asset,'market':raw_macro},scaler=self.scale);A=torch.from_numpy(A).to(self.device);M=torch.from_numpy(M).to(self.device)
        captured=[];hook=self.model.decode.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        self.model(torch.zeros((1,30),device=self.device),torch.zeros(1,dtype=torch.long,device=self.device),A,M);hook.remove();hidden=captured[0][0].cpu().numpy().astype(float)
        X=np.arcsinh((hidden-self.head['feature_mean'])/self.head['feature_std']);mu=self.head['target_mean']+self.head['target_std']*(np.c_[np.ones(30),X]@self.head['coef']);mu=self.head['target_mean']+self.beta*(mu-self.head['target_mean'])
        base=draw(self.model,A,M,self.head['target_mean'],self.head['target_std'],self.seed+777)
        return recenter(base,mu)
