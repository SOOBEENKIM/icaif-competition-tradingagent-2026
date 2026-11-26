"""Inference onlyreads sealedfeatures and fittedcheckpoint; never loads eval labels/quotes."""
import time,json,os
import numpy as np,torch
from common import H,sha,write,Budget,Heavy
from models import Diffolio,STABLE,sample

def conditions(z,sc,name):
 if name=='D':return [(z['asset']-np.array(sc['asset_mean'],np.float32))/np.array(sc['asset_std'],np.float32),(z['market']-np.array(sc['macro_mean'],np.float32))/np.array(sc['macro_std'],np.float32)]
 return [(z['stable_macro']-np.array(sc['macro_mean'],np.float32))/np.array(sc['macro_std'],np.float32),(z['stable_corporate']-np.array(sc['corp_mean'],np.float32))/np.array(sc['corp_std'],np.float32)]
def predict(name,seed,trainyear,testyear):
 assert name in ['D','S'] and seed in [20261004,20261005] and (trainyear,testyear) in [(2023,2024),(2024,2025)],'Unregisteredinferenceconfiguration'
 tag=f'{name}_{seed}_train{trainyear}';checkpoint=H/'fits'/tag/'checkpoint.pt';state=torch.load(checkpoint,map_location='cpu',weights_only=False);sc=state['scale'];device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');model=(Diffolio() if name=='D' else STABLE()).to(device);model.load_state_dict(state['model']);torch.set_num_threads(4);feature_source=H/state['config'].get(name+'_feature_source','features.npz');z=np.load(feature_source);C=conditions(z,sc,name);days=z['days'];cache=H/'forecasts'/tag;cache.mkdir(parents=True,exist_ok=True);out={};start=time.monotonic();budget=Budget();codehash=sha(H/'models.py');cphash=sha(checkpoint);feature_filehash=sha(feature_source);predict_codehash=sha(__file__)
 with Heavy():
  for j in np.flatnonzero(np.char.startswith(days,str(testyear))):
   budget.check_time(extra_seconds=time.monotonic()-start)
   d=str(days[j]);cs=[np.ascontiguousarray(c[j:j+1],dtype=np.float32) for c in C];inputhash=__import__('hashlib').sha256(b''.join(c.tobytes() for c in cs)).hexdigest();identity={'feature_source':feature_source.name,'features_sha256':feature_filehash,'checkpoint':cphash,'model_code':codehash,'predict_code':predict_codehash,'input_sha256':inputhash,'cutoff':d+'T09:09 America/New_York','seed':seed,'samples':100 if name=='D' else 50,'horizon':1 if name=='D' else 20,'units':'simple' if name=='D' else 'step_log_return','joint':'Diffoliomultivariateattention' if name=='D' else 'conditionalindependentstockprior/sharedparameters synchronousscenarioindices'};p=cache/(d+'.npz');meta=cache/(d+'.json')
   if p.exists():
    old=json.loads(meta.read_text());assert old['identity']==identity,'CACHE_IDENTITY_MISMATCH';assert sha(p)==old['sample_sha256'];out[d]=np.load(p)['samples'];continue
   if not z['valid'][j]:raise ValueError('Invalidnativefeatures '+d)
   budget.use('origins',1,tag+' '+d);ss=time.monotonic();raw=sample(model,name,[torch.tensor(c,device=device) for c in cs],seed+int(d.replace('-','')),device);v=raw*np.array(sc['target_std'])+np.array(sc['target_mean']);assert np.isfinite(v).all();np.savez_compressed(p,samples=v);write(str(meta.relative_to(H)),{'identity':identity,'sample_sha256':sha(p),'shape':list(v.shape),'seconds':time.monotonic()-ss,'device':str(device),'invalid_return_fraction':float((v<=-1).mean()) if name=='D' else None});out[d]=v
 budget.check_time(extra_seconds=time.monotonic()-start)
 budget.duration('inference_time',time.monotonic()-start,tag+str(testyear));return out
