"""Causal nonlinear expert with a shared contract for fit and inference."""
from pathlib import Path
import joblib
import numpy as np

def features(ex, metadata, daily):
    e=np.asarray(ex,dtype=float)[:30];m=np.asarray(metadata,dtype=float);x=np.asarray(daily,dtype=float)[:30]
    parts=[e,m,e[:,:1]-e[:,:1].mean(),np.repeat(e.mean(0)[None],30,axis=0),np.repeat(m.mean(0)[None],30,axis=0)]
    # Finished daily candles only. Summaries let trees distinguish momentum,
    # overnight gaps, intraday pressure and volume without flattening 120 lags.
    for h in (1,5,20):
        z=x[:,-h:,:5]
        parts.extend([z.mean(1),z.std(1)])
    parts.extend([m[:,0:1]/np.maximum(m[:,8:9],.005),m[:,1:2]/np.maximum(m[:,8:9],.005),np.arange(30)[:,None]])
    out=np.concatenate(parts,axis=1)
    if out.shape!=(30,66) or not np.isfinite(out).all():raise ValueError('Invalid nonlinear forecast features')
    return out.astype('float32')

class NonlinearHead:
    def __init__(self,path):
        spec=joblib.load(Path(path));self.model=spec['model'];self.covariance=spec['covariance'];self.spec=spec
    def predict(self,ex,metadata,daily):
        return self.model.predict(features(ex,metadata,daily))/self.spec['horizon_days']
