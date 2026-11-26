"""Frozen causal DeepAries core plus separately trained execution-aligned expert."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd,torch,joblib
from sklearn.covariance import LedoitWolf
from causal_core import Agent as CoreAgent,trend_gate
from base_optimizer import SYMBOLS,optimize
from forecast_features import from_runtime_sources
ROOT=Path(__file__).resolve().parent

class Agent(CoreAgent):
    def __init__(self,name='deeparies_hybrid',config=None):
        super().__init__(name,config)
        self.forecast_kind=self.config['forecast_kind'];self.forecast_horizon=int(self.config['forecast_horizon_steps']);self.forecast_blend=float(self.config['forecast_blend']);self.final_risk=float(self.config['allocation_risk']);self.objective_days=float(self.config['optimization_horizon_days']);self.allocation_mode=self.config['allocation_mode'];self.source_folder=None;self.context_folder=None
        if not 0<=self.forecast_blend<=1 or self.forecast_horizon not in (1,7,35) or self.final_risk<=0 or self.objective_days not in (1,5):raise ValueError('Unverified forecast/risk/horizon configuration')
        if self.forecast_kind=='neural':
            from forecast_network import AlignedNetHead
            self.expert=AlignedNetHead(self.forecast_horizon)
        elif self.forecast_kind in ('tree','market'):self.expert=joblib.load(ROOT/f'correction_{self.forecast_kind}_h{self.forecast_horizon}.joblib')
        elif self.forecast_kind!='none':raise ValueError('Unknown forecast expert')
    def aligned_observation(self,o):
        if self.source_folder is not None:
            return dict(o,**from_runtime_sources(o,self.source_folder,self.context_folder))
        if o.get('aligned_status')=='ok':
            e=np.asarray(o['aligned_intraday'],float);ends=pd.to_datetime(o['aligned_source_ends_utc'],utc=True);deadline=pd.Timestamp(o['decision_cutoff_utc_exclusive']);execution=deadline+pd.Timedelta(minutes=20 if o['round_number']==1 else 5)
            if e.shape!=(31,6) or not np.isfinite(e).all() or len(ends)!=30 or (ends>=deadline).any() or (ends>pd.Timestamp(o['as_of'])).any() or (ends>execution-pd.Timedelta(minutes=30)).any():raise ValueError('Invalid aligned expert observations')
            if o.get('aligned_volume_contract')!='log1p(complete30min raw share volume)/20':raise ValueError('Wrong volume feature contract')
            return o
        return dict(o,aligned_status='fallback',aligned_reason=o.get('aligned_reason','no_verified_raw_feature_window'))
    @torch.inference_mode()
    def decide(self,o):
        base=super().decide(o);alpha=np.zeros(30)
        if self.forecast_kind!='none':
            o=self.aligned_observation(o)
            if o['aligned_status']=='ok':
                if self.forecast_kind=='neural':p=self.expert.predict(o)
                else:
                    from forecast_summary_features import features
                    f=features(o['aligned_intraday'],o['joint_metadata'],o['deep_X']);spec=self.expert
                    if self.forecast_kind=='market':
                        pool=np.r_[f[:,:65].mean(0),f[:,:65].std(0)][None].astype('float32');innovation=float(spec['model'].predict(pool)[0])-spec['refit_mean'];v=innovation*spec['calibration_beta']/spec['horizon_days'];p=np.full(30,np.clip(v,-spec['innovation_cap'],spec['innovation_cap']))
                    else:p=spec['model'].predict(f)*spec['target_scale']*spec['calibration_beta']/spec['horizon_days']
                alpha=p if self.forecast_kind=='market' else p-p.mean()
                if self.config.get('forecast_direction_agreement',False):
                    stable,_=trend_gate(o);m=np.asarray(o['joint_metadata'])[:,:3];sign=np.where(abs(m)<=1e-6,0,np.sign(m));allowed=stable&(np.sign(alpha)==sign[:,0]);alpha=np.where(allowed,alpha,0.);alpha-=alpha.mean()
        else:o=dict(o,aligned_status='not_required',aligned_reason='no_correction_expert')
        if self.final_risk==float(self.config['risk']) and self.objective_days==1 and np.max(abs(self.forecast_blend*alpha))<1e-12:
            base['detail'].update(correction_status='zero_calibrated_alpha',candidate_version=self.config['candidate_version']);return base
        mu=np.asarray(base['detail']['predicted_returns']);mu=np.expm1(self.objective_days*(np.log1p(mu)+self.forecast_blend*alpha))
        returns=np.asarray(o['recent_daily_returns'],float)[-self.config['recent_covariance_window']:];cov=(1-self.cov_blend)*self.original_covariance/20+self.cov_blend*LedoitWolf().fit(returns).covariance_;cov*=self.objective_days
        px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);current=q*px/nav
        if self.allocation_mode=='risk_matched' and np.max(abs(self.forecast_blend*alpha))<1e-12:
            w,d=optimize(mu,cov,current,self.final_risk,float(self.config['budget']));d['forecast_fallback_matches_riskcore']=True
        elif self.allocation_mode in ('matched','risk_matched','full'):
            from composition import fixed_exposure
            if self.allocation_mode=='risk_matched':
                bw,_=optimize(np.asarray(base['detail']['predicted_returns']),cov,current,self.final_risk,float(self.config['budget']));mass=float(bw.sum()) if bw is not None else float(current.sum())
            else:mass=.95 if self.allocation_mode=='full' else sum(base['weights'].values()) if base['action']=='TRADE' else float(current.sum())
            w,d=fixed_exposure(mu,cov,current,self.final_risk,mass,0.)
        elif self.allocation_mode=='free':w,d=optimize(mu,cov,current,self.final_risk,float(self.config['budget']))
        else:raise ValueError('Unknown allocation mode')
        detail={**base['detail'],**d};detail.update(predicted_returns=mu.tolist(),correction_daily_log_alpha=alpha.tolist(),correction_blend=self.forecast_blend,correction_horizon_steps=self.forecast_horizon,forecast_kind=self.forecast_kind,allocation_risk_penalty=self.final_risk,optimization_horizon_days=self.objective_days,candidate_version=self.config['candidate_version'],aligned_status=o['aligned_status'],aligned_reason=o.get('aligned_reason'),aligned_source_ends_utc=o.get('aligned_source_ends_utc',[]),return_composition_units='expm1(objective_days * (log1p(base daily simple return) + blend * daily log correction))',base_neural_weights_unchanged=True,LLM_independent_alpha_claimed=False,no_fixed_trade_frequency=True)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
