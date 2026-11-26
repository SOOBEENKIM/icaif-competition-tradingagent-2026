"""One independent CPU LightGBM mean; training-only joint residual distribution."""
import os, sys, json
import numpy as np
from common import H, sha
os.environ.setdefault('MPLCONFIGDIR',str(H/'.mpl_cache'))
sys.path.insert(0,str(H/'deps'))
import lightgbm as lgb

def joint_samples(log_mean, residual_rows):
    assert log_mean.shape==(30,) and residual_rows.shape==(100,30)
    out=np.expm1(log_mean[None,:]+residual_rows)
    assert np.isfinite(out).all() and (out>-1).all()
    return out

def mixture(diffolio, lightgbm):
    """50:50 mixture of distributions, NEVER row-wise average of random returns."""
    assert diffolio.shape==lightgbm.shape==(100,30)
    out=np.concatenate([diffolio,lightgbm],axis=0)
    assert np.isfinite(out).all() and (out>-1).all()
    return out

class IndependentLightGBM:
    def __init__(self,year):
        folder=H/'fits'/f'eval_{year}';meta=json.loads((folder/'completed.json').read_text())
        assert sha(folder/'booster.txt')==meta['booster_sha256']
        self.model=lgb.Booster(model_file=str(folder/'booster.txt'))
        p=H/'calibration'/f'{year}.npz';info=json.loads(p.with_suffix('.json').read_text())
        assert sha(p)==info['sha256']
        self.residual=np.load(p)['residuals'];self.names=meta['feature_names']
    def predict(self,features):
        assert features.shape==(30,len(self.names))
        mu=self.model.predict(features,num_threads=4)
        return joint_samples(mu,self.residual),mu
