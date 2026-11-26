"""Convex proximal solver for capped L1 allocation; exact execution fee gate."""
import numpy as np
from base_optimizer import constrained

def optimize_proximal(mu,cov,cur,risk,budget,margin=0.,asset_cap=.3):
 asset_cap=np.broadcast_to(np.asarray(asset_cap,float),(30,))
 if not np.isfinite(asset_cap).all() or asset_cap.min()<0 or asset_cap.max()>.3:raise ValueError("Invalid asset caps")
 cov=(cov+cov.T)/2;L=risk*np.linalg.eigvalsh(cov)[-1];step=1/max(L,1e-8);cost=.001+margin
 def prox(v):
  def point(lam):
   z=v-lam;return np.clip(cur+np.sign(z-cur)*np.maximum(abs(z-cur)-step*cost,0),0,asset_cap)
  w=point(0.)
  if w.sum()<=budget:return w
  lo,hi=0.,max(1.,float(abs(v).max())+2)
  while point(hi).sum()>budget:hi*=2
  for _ in range(60):
   mid=(lo+hi)/2
   if point(mid).sum()>budget:lo=mid
   else:hi=mid
  return point(hi)
 def objective(w):return float(-mu@w+.5*risk*w@cov@w+cost*abs(w-cur).sum())
 w=np.zeros(30);y=w.copy();t=1.;old=objective(w)
 for iteration in range(3000):
  nw=prox(y-step*(-mu+risk*cov@y));value=objective(nw)
  if value>old+1e-14:y=w.copy();t=1.;nw=prox(y-step*(-mu+risk*cov@y));value=objective(nw)
  nt=(1+np.sqrt(1+4*t*t))/2;ny=nw+(t-1)/nt*(nw-w);w=nw;y=ny;t=nt;old=value
  residual=float(np.max(abs(w-prox(w-step*(-mu+risk*cov@w)))))
  if residual<1e-10:break
 else:raise RuntimeError('Proximal stationarity tolerance failed')
 w=constrained(w);lo,hi=0.,1.
 for _ in range(60):
  post=(lo+hi)/2
  if post+.001*abs(w*post-cur).sum()>1:hi=post
  else:lo=post
 post=(lo+hi)/2;gross=float(abs(w*post-cur).sum())
 gain=post*(1+mu@w-.5*risk*w@cov@w)-(1+mu@cur-.5*risk*cur@cov@cur)-margin*gross
 return w if gain>1e-9 else None,dict(net_utility_gain=float(gain),estimated_fee_fraction=.001*gross,estimated_traded_fraction=gross,proximal_iterations=iteration+1,proximal_stationarity_residual=residual,solver='capped_L1_FISTA',actual_fee=.001)
