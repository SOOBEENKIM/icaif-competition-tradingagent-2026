import numpy as np
def recenter(samples, log_mean):
 ell=np.log1p(samples)
 out=np.expm1(ell-ell.mean(axis=0)+log_mean)
 assert np.isfinite(out).all() and (out>-1).all()
 return out
