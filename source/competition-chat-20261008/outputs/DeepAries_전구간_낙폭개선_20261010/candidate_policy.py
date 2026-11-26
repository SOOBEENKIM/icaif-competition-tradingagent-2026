"""Causal cold-start composition and account-invariant forecast experiments."""
from pathlib import Path
import importlib.util,sys
import numpy as np
LAST=Path(__file__).resolve().parent.parent/'DeepAries_수익유지_다지표개선_20261010'
sys.path.append(str(LAST))
spec=importlib.util.spec_from_file_location('last_return_preserved',LAST/'candidate_policy.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from base_optimizer import SYMBOLS
from proximal_allocation import optimize_proximal
from composition_proposal import fixed_exposure
class CandidateAgent:
 def __init__(self,variant):
  if variant.startswith('runtime_'):
   sys.path.append(str(Path(__file__).resolve().parent/'runtime'))
   from policy import Agent
   self.variant=variant;self.core=Agent();return
  self.variant=variant;self.bootstrap_day=None;self.bootstrap_active=False;self.core=module.CandidateAgent('neural_r75_o100_u94.9_prox')
  if variant.startswith('neutral_'):
   model=self.core.core.base.model;original=model.heads
   def heads(f,st,a=None):
    s=st.clone()
    if variant in ('neutral_all','neutral_nav'):s[:,:,2:4]=0
    if variant in ('neutral_all','neutral_holdings'):
     s[:,:,0]=0;s[:,30,0]=1;s[:,:,1]=1
    return original(f,s,a)
   model.heads=heads
 def decide(self,o):
  if self.variant=='runtime_selected_llm':
   from replay_fixture import signal
   o=dict(o,llm_signal=signal(o))
  answer=self.core.decide(o)
  if self.variant.startswith('runtime_'):return answer
  if self.variant.startswith(('consensus_','anchor_','downside_','bootstrap_','funding_','staged_','onboard_','confirm_','capped_')):return self.adjust(o,answer)
  if not self.variant.startswith('entry_q') or answer['action']!='TRADE':return answer
  px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);cur=q*px/nav
  if cur.sum()>1e-10:return answer
  risk=float(self.variant.split('q')[1]);mu=np.asarray(answer['detail']['predicted_returns']);c=self.core.core
  cov=.75*(c.base.model.statistical_cov.numpy()/20)+.25*c.covcache[(o['session_date'],126)]
  mass=sum(answer['weights'].values());w,d=fixed_exposure(mu,cov,cur,risk,mass)
  post=1-d['estimated_fee_fraction'];gain=post*(1+mu@w-.25*(w@cov@w))-(1+mu@cur-.25*(cur@cov@cur))
  if gain<=1e-9:return dict(answer,action='HOLD',weights=None,cash_weight=None,detail=dict(answer['detail'],cold_start_gain=float(gain)))
  return dict(answer,weights=dict(zip(SYMBOLS,w.tolist())),cash_weight=float(1-w.sum()),detail=dict(answer['detail'],entry_composition_risk=risk,entry_stock_mass=mass,net_utility_gain=float(gain)))

 def adjust(self,o,a):
  px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);cur=q*px/nav;c=self.core.core
  mu=np.asarray(a['detail']['predicted_returns']);cov=.75*(c.base.model.statistical_cov.numpy()/20)+.25*c.covcache[(o['session_date'],126)]
  parts=self.variant.split('_');mode=parts[1];strength=float(parts[2])
  if self.variant.startswith(('consensus_','bootstrap_','funding_','staged_','onboard_','confirm_','capped_')):
   import torch
   model=c.base.model;_,enc=next(iter(c.base.cache.values()))
   residual=float(torch.sigmoid(model.reliability[0]).detach())*(enc[0,:,0].detach().numpy()-model.encoder.prior.T[0].detach().numpy())
   other=mu+.25*residual
   if self.variant.startswith(('bootstrap_','funding_','staged_','onboard_','confirm_','capped_')):
    if self.bootstrap_day is None:
     self.bootstrap_day=o['daily_last_session'];self.bootstrap_active=cur.sum()<1e-10 and a['action']=='TRADE' and sum(a['weights'].values())>=.9-1e-10
    if not self.bootstrap_active:return a
    if self.variant.startswith('bootstrap_') and o['daily_last_session']!=self.bootstrap_day:return a
    if o['daily_last_session']==self.bootstrap_day:mu=mu+.25*residual if self.variant.startswith(('funding_','staged_','onboard_','confirm_','capped_')) else mu+strength*.25*residual
   if self.variant.startswith(('confirm_','capped_')):
    if o['daily_last_session']==self.bootstrap_day:
     mu=mu+.125*residual if mode=='strong' else mu-.25*residual if mode=='base' else mu
    elif mode=='funding':mu=np.where(cur<.01,np.minimum(mu,other),mu)
   if mode=='min':mu=np.minimum(mu,other)
   elif mode=='spread':mu=mu-strength*np.abs(.25*residual)
   elif mode=='entry':
    if cur.sum()>1e-10:return a
    mu=mu+strength*.25*residual
   elif mode=='funding':
    # Independent heads must agree on additions; current holdings kept in cost gate.
    mu=np.where(cur<.01,np.minimum(mu,other),mu)
  elif self.variant.startswith('anchor_'):
   realized=np.asarray(o['hourly_intraday'])[:30,0]
   mu=mu-strength*realized
   if mode=='entry' and cur.sum()>1e-10:return a
  elif self.variant.startswith('downside_'):
   from sklearn.covariance import LedoitWolf
   panel=c.daily[c.daily.session_date<o['session_date']].pivot(index='session_date',columns='symbol',values='close').sort_index().reindex(columns=SYMBOLS).to_numpy()
   r=np.diff(np.log(panel),axis=0)[-126:];bad=r[r.mean(1)<0]
   tail=LedoitWolf().fit(bad).covariance_
   cov=(1-strength)*cov+strength*tail
   if mode=='entry' and cur.sum()>1e-10:return a
  budget=strength/100 if self.variant.startswith(('onboard_','confirm_','capped_')) else .949
  if self.variant.startswith('capped_'):
   from startup_allocation import optimize_proximal as startup_optimize
   w,d=startup_optimize(mu,cov,cur,.5,budget,asset_cap=float(parts[3])/100)
  else:w,d=optimize_proximal(mu,cov,cur,.5,budget)
  if self.variant.startswith(('funding_','staged_')) and (not self.variant.startswith('staged_') or o['daily_last_session']!=self.bootstrap_day) and w is not None and cur.sum()<.9-1e-6 and w.sum()>cur.sum()+1e-8:
   from funding_allocation import monotone_funding
   w,d=monotone_funding(mu,cov,cur,strength,float(w.sum()))
  return dict(a,action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),detail=dict(a['detail'],**d,entry_adjustment=self.variant,predicted_returns=mu.tolist()))
