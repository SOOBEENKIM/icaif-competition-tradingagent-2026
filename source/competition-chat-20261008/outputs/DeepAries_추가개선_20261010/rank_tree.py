from pathlib import Path
import ctypes,sys,json
import numpy as np
from nonlinear_head import features
ROOT=Path(__file__).resolve().parent
ctypes.CDLL(str(ROOT/'deps/lib/libomp.dylib'),mode=ctypes.RTLD_GLOBAL);sys.path.insert(0,str(ROOT/'deps'))
import xgboost as xgb
def tree_features(ex,m,x):
    f=features(ex,m,x);return np.concatenate([f[:,:65],np.eye(30,dtype='float32')],axis=1)
def standardized(scores):
    p=np.asarray(scores);return (p-p.mean(-1,keepdims=True))/np.maximum(p.std(-1,keepdims=True),1e-8)
class RankTree:
    def __init__(self,h):
        self.model=xgb.XGBRanker(n_jobs=1);self.model.load_model(ROOT/f'rank_tree_h{h}.ubj');self.model.set_params(n_jobs=1);self.spec=json.loads((ROOT/f'rank_tree_h{h}.json').read_text());self.covariance=np.array(self.spec['daily_covariance'])
    def predict(self,o):
        score=self.model.predict(tree_features(o['hourly_intraday'],o['joint_metadata'],o['deep_X']));return standardized(score)*self.spec['oos_calibration_beta']
