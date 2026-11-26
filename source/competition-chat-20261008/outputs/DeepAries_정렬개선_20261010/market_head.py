"""Market-return innovations, separate from cross-sectional stock alpha."""
from pathlib import Path
import numpy as np,joblib
from aligned_head import features
ROOT=Path(__file__).resolve().parent
def pooled(ex,m,x):
    f=features(ex,m,x)[:,:65]
    return np.r_[f.mean(0),f.std(0)].astype('float32')
class MarketHead:
    def __init__(self,h):
        self.spec=joblib.load(ROOT/f'market_h{h}.joblib');self.model=self.spec['model']
    def predict(self,o):
        f=pooled(o['aligned_intraday'],o['joint_metadata'],o['deep_X'])[None]
        innovation=float(self.model.predict(f)[0])-self.spec['refit_mean']
        daily=innovation*self.spec['calibration_beta']/self.spec['horizon_days']
        return np.full(30,np.clip(daily,-self.spec['innovation_cap'],self.spec['innovation_cap']))
