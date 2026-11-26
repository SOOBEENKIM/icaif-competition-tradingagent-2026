"""Chronological, horizon-explicit linear correction; no live-outcome inputs."""
from pathlib import Path
import sys
import numpy as np
import joblib
OLD=Path(__file__).resolve().parent.parent/'DeepAries_추가개선_20261010'
sys.path.insert(0,str(OLD))
from nonlinear_head import features as prior_features

def features(ex,metadata,daily):
    core=prior_features(ex,metadata,daily).astype(float)
    core=core[:,:65] # asset id is encoded explicitly, never as an ordinal number
    ids=np.eye(30)
    clock=np.asarray(ex,float)[:30,5:6]
    state=np.asarray(metadata,float)[:,:4]
    cross=np.concatenate([ids*state[:,k:k+1] for k in range(4)],axis=1)
    out=np.concatenate([core,ids,cross,clock*state,clock**2],axis=1)
    if out.shape!=(30,220) or not np.isfinite(out).all():raise ValueError('Invalid linear features')
    return out.astype('float32')

class LinearHead:
    def __init__(self,horizon):
        self.spec=joblib.load(Path(__file__).resolve().parent/f'linear_h{horizon}.joblib')
        self.model=self.spec['model'];self.covariance=self.spec['covariance']
    def predict(self,o):
        # Predictions describe post-execution log return, not a known-quote return.
        return self.model.predict(features(o['hourly_intraday'],o['joint_metadata'],o['deep_X']))/self.spec['horizon_days']
