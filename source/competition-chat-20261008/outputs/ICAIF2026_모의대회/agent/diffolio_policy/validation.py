import numpy as np
def constrained(w):
 w=np.asarray(w,float)
 if w.shape!=(30,) or not np.isfinite(w).all() or w.min()<-1e-10 or w.max()>.3+1e-10 or w.sum()>1+1e-10:raise ValueError('Invalidconstrainedweights')
 # SLSQP floating tolerances only; never repair material violations.
 out=np.floor(np.clip(w,0,.3)*1e12)/1e12
 # Remove only the already accepted SLSQP roundoff excess, in decimal ticks.
 # This leaves every previously schema-valid target unchanged; material errors
 # still fail above. It never clips model samples or changes a financial gate.
 total=sum(out.tolist())
 if total>1+1e-14:
  k=int(np.argmax(out));ticks=int(np.ceil((total-1)*1e12))+1
  assert ticks<=102, 'Materialweightrepairforbidden'
  out[k]=max(0.,out[k]-ticks/1e12)
 assert sum(out.tolist())<=1+1e-14
 return out
