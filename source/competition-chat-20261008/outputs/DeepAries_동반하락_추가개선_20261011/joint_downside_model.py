"""Symmetric conditional co-loss expert; historical features only."""
import numpy as np
from features import features
PAIRS=np.column_stack(np.triu_indices(30))

def pair_features(ex,meta,daily,sector_codes):
    f=features(ex,meta,daily);i,j=PAIRS.T;x=np.asarray(daily,np.float32)[:30,:,0]
    a=x[i]-x[i].mean(1,keepdims=True);b=x[j]-x[j].mean(1,keepdims=True)
    corr=(a*b).sum(1)/np.maximum(1e-10,np.sqrt((a*a).sum(1)*(b*b).sum(1)))
    co=(np.minimum(x[i],0)*np.minimum(x[j],0)).mean(1)
    neg=((x[i]<0)&(x[j]<0)).mean(1)
    s=np.asarray(sector_codes)
    result=np.column_stack([(f[i,:65]+f[j,:65])/2,abs(f[i,:65]-f[j,:65]),corr,co,neg,s[i]==s[j],i==j,i,j]).astype('float32')
    assert result.shape==(465,137) and np.isfinite(result).all()
    return result

def positive_matrix(values):
    m=np.zeros((30,30));i,j=PAIRS.T;m[i,j]=np.maximum(values,0);m[j,i]=m[i,j]
    eig,U=np.linalg.eigh(m);return (U*np.maximum(eig,1e-10))@U.T

class JointDownside:
    def __init__(self,path):
        import joblib
        self.spec=joblib.load(path)
    def predict(self,o):
        x=pair_features(o['aligned_intraday'],o['joint_metadata'],o['deep_X'],self.spec['sector_codes'])
        p=np.mean([m.predict(x) for m in self.spec['models']],axis=0)*self.spec['target_scale']
        p=self.spec['calibration_beta']*p+(1-self.spec['calibration_beta'])*np.asarray(self.spec['prior_pair_moment'])
        return positive_matrix(p)
