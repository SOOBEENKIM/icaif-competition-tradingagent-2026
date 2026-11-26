"""DeepAries with causal, trend-gated prior and shrunk recent covariance.

The neural checkpoint is unchanged. LLM classifications are constrained to
public numeric facts; invalid, absent or late replies use the equivalent rule.
No outcome prices or account identifiers are sent to the LLM.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from neural_policy import Agent as NeuralAgent
from base_optimizer import SYMBOLS,optimize
from proximal_allocation import optimize_proximal
from startup_allocation import optimize_proximal as startup_optimize
from llm_signal import market_facts,validate,PROMPT
ROOT=Path(__file__).resolve().parent

def trend_gate(o):
 facts=market_facts(o)
 patterns=[f['facts'][f'a{i}_sign_pattern'] for i,f in enumerate(facts)]
 deterministic=np.array([p in ('PPP','NNN') for p in patterns])
 signal=o.get('llm_signal',{})
 status='deterministic_fallback';reason=signal.get('reason','not_supplied')
 if signal.get('status')=='ok':
  try:
   if pd.Timestamp(signal.get('source_as_of',signal['as_of']))>pd.Timestamp(o['as_of']):raise ValueError('Future LLM source')
   expected=hashlib.sha256(json.dumps(facts,separators=(',',':')).encode()).hexdigest()
   if signal['input_sha256']!=expected:raise ValueError('LLM facts differ from current completed daily facts')
   if signal['prompt_sha256']!=hashlib.sha256(PROMPT.encode()).hexdigest():raise ValueError('Different LLM prompt contract')
   rows=validate(signal,facts);gate=np.array([r['regime']=='stable_trend' and r['confidence']=='high' for r in rows])
   if not np.array_equal(gate,deterministic):raise ValueError('Gate disagrees with truth table')
   return gate,dict(llm_status='validated',llm_provider=signal.get('provider'),llm_model=signal.get('model'),llm_prompt_sha256=signal.get('prompt_sha256'),llm_unique_alpha_claimed=False)
  except (ValueError,KeyError,TypeError):reason='invalid_or_mismatched_classification'
 return deterministic,dict(llm_status=status,llm_fallback_reason=reason,llm_unique_alpha_claimed=False)

class Agent(NeuralAgent):
 def __init__(self,name='deeparies_hybrid',config=None):
  super().__init__(name,config)
  self.original_prior=self.model.statistical_prior.numpy().copy()
  self.original_covariance=self.model.statistical_cov.numpy().copy()
  self.cov_cache={}
  self.startup_state=None
  self.prior_blend=float(self.config['prior_blend']);self.cov_blend=float(self.config['recent_covariance_blend'])
  if not 0<=self.prior_blend<=1 or not 0<=self.cov_blend<=1:raise ValueError('Invalid adaptation blend')
  if self.config['mode']!='round_cost' or self.config.get('head_horizon'):raise ValueError('Unverified runtime configuration')
 @torch.inference_mode()
 def decide(self,o):
  recent=np.asarray(o['recent_prior_log_mean20'],float)
  if recent.shape!=(30,) or not np.isfinite(recent).all() or o['recent_prior_window']!=60:raise ValueError('Invalid completed prior observations')
  if o['recent_prior_last_session']!=o['daily_last_session'] or o['recent_prior_last_session']>=o['session_date']:raise ValueError('Prior uses future or inconsistent daily data')
  gate,signal_detail=trend_gate(o);blend=self.prior_blend*gate
  updated=np.expm1((1-blend)*np.log1p(self.original_prior)+blend*recent)
  self.model.statistical_prior.copy_(torch.tensor(updated,dtype=torch.float32))
  answer=super().decide(o);mu=np.array(answer['detail']['predicted_returns'])
  _,enc=next(iter(self.cache.values()));model=self.model
  residual=float(torch.sigmoid(model.reliability[0]))*(enc[0,:,0].numpy()-model.encoder.prior.T[0].numpy())
  stat=model.statistical_prior.numpy()/20;offset=mu-stat-residual
  mu=stat+float(self.config['forecast_residual_gain'])*residual+float(self.config['forecast_offset_gain'])*offset
  cov=self.original_covariance/20
  if self.cov_blend:
   r=np.asarray(o['recent_daily_returns'],float);window=int(self.config['recent_covariance_window'])
   if r.ndim!=2 or r.shape[1]!=30 or len(r)<window or not np.isfinite(r).all():raise ValueError('Invalid completed covariance inputs')
   r=r[-window:];key=hashlib.sha256(r.tobytes()).hexdigest()
   if key not in self.cov_cache:self.cov_cache={key:LedoitWolf().fit(r).covariance_}
   cov=(1-self.cov_blend)*cov+self.cov_blend*self.cov_cache[key]
  px=np.array(o['known_prices']);q=np.array(o['shares']);nav=float(o['cash']+q@px);current=q*px/nav
  w,detail=optimize_proximal(mu,cov,current,float(self.config['risk']),float(self.config['budget']))
  if self.startup_state is None:
   if np.any(q>0):raise ValueError('Missing startup policy state for already invested account; restore the checkpoint')
   consensus=mu+.25*residual
   cw,_=optimize_proximal(consensus,cov,current,float(self.config['risk']),float(self.config['budget']))
   normal_mass=float(w.sum()) if w is not None else float(current.sum())
   consensus_mass=float(cw.sum()) if cw is not None else float(current.sum())
   active=normal_mass>=float(self.config['startup_normal_mass_threshold'])-1e-10 and consensus_mass<=normal_mass*float(self.config['startup_consensus_mass_ratio'])
   self.startup_state=dict(schema=1,initialization_daily_last_session=o['daily_last_session'],observed_as_of=o['as_of'],uncertain=bool(active),initial_proposed_mass=normal_mass,consensus_proposed_mass=consensus_mass)
  state=self.startup_state
  if state.get('schema')!=1 or not isinstance(state.get('uncertain'),bool) or state['initialization_daily_last_session']>o['daily_last_session'] or pd.Timestamp(state['observed_as_of'])>pd.Timestamp(o['as_of']):raise ValueError('Invalid or future startup policy state')
  active=state['uncertain']
  if active:
   if o['daily_last_session']==state['initialization_daily_last_session']:
    mu=mu+(float(self.config['startup_first_window_residual_gain'])-float(self.config['forecast_residual_gain']))*residual
   w,detail=startup_optimize(mu,cov,current,float(self.config['risk']),float(self.config['startup_budget']),asset_cap=float(self.config['startup_asset_cap']))
  # Final optimizer, not the initial legacy proposal, determines action and gate.
  detail={**answer['detail'],**detail,**signal_detail,'startup_policy_state':dict(state),'actual_stock_budget_limit':self.config['startup_budget'] if active else self.config['budget'],'actual_asset_cap':self.config['startup_asset_cap'] if active else .3,'startup_forecast_adjustment':active and o['daily_last_session']==state['initialization_daily_last_session'],'forecast_disagreement_is_uncalibrated_proxy':True}
  detail.update(predicted_returns=mu.tolist(),forecast_residual_gain=self.config['forecast_residual_gain'],forecast_offset_gain=self.config['forecast_offset_gain'],candidate_version=self.config['candidate_version'],prior_cutoff_exclusive=o['session_date'],prior_blend=blend.tolist(),posterior_statistical_prior=updated.tolist(),prior_units='20-session log posterior converted with expm1',recent_covariance_blend=self.cov_blend,stock_budget_limit=self.config['budget'],neural_weights_unchanged=True,no_daily_frequency_rule=True,no_notional_threshold=True)
  return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
