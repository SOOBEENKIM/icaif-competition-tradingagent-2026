"""Causal horizon, diversification and forecast continuity experiments."""
from pathlib import Path
import sys,json
import numpy as np,torch,pandas as pd,joblib
from sklearn.covariance import LedoitWolf
from ensemble_reference import CandidateAgent as Reference
from base_optimizer import SYMBOLS
from features import features
from risk_allocator import allocate
ROOT=Path(__file__).resolve().parent
CONFIGS=json.loads((ROOT/'VARIANT_CONFIGS.json').read_text())

class CandidateAgent:
    def __init__(self,variant):
        self.variant=variant;self.settings=CONFIGS.get(variant)
        self.reference=Reference('runtime_baseline' if variant=='runtime_baseline' else 'runtime_ensemble05_agent')
        self.core=self.reference.core;self.last_signal=None;self.long_signal=None;self.deployment_started=False
        if self.settings:
            if 'residual_gain' in self.settings:self.core.config['forecast_residual_gain']=self.settings['residual_gain']
            if 'prior_blend' in self.settings:self.core.prior_blend=self.settings['prior_blend']
        groups=json.loads((ROOT/'runtime/agent/universe.json').read_text())['sectors']
        self.groups=[np.array([SYMBOLS.index(s) for s in g]) for g in groups.values()]
        if self.settings and (self.settings.get('true_h5') or self.settings.get('long_prior')):self.spec=joblib.load(ROOT/'lightgbm_h35.joblib')
        self.aligned_cache={}
        if self.settings and self.settings.get('aligned_neural'):
            from model import Encoder
            self.aligned_spec=torch.load(ROOT/'aligned_encoder.pt',map_location='cpu',weights_only=False)
            self.aligned_encoder=Encoder();self.aligned_encoder.load_state_dict(self.aligned_spec['state_dict']);self.aligned_encoder.eval()
        self.tail_last=None
        if self.settings and self.settings.get('tail_risk'):self.tail_spec=joblib.load(ROOT/'lightgbm_tail_h7.joblib')
    @torch.inference_mode()
    def aligned_forecast(self,o):
        import hashlib
        x=np.asarray(o['deep_X'],np.float32);m=np.asarray(o['joint_metadata'],np.float32)
        key=hashlib.sha256(x.tobytes()+m.tobytes()).hexdigest()
        if key not in self.aligned_cache:
            _,p=self.aligned_encoder(torch.from_numpy(x)[None],torch.from_numpy(m)[None])
            opinion=p[0,:,0].numpy()*self.aligned_spec['calibration_beta'];opinion-=opinion.mean()
            self.aligned_cache={key:opinion}
        return self.aligned_cache[key].copy()
    @torch.inference_mode()
    def forecast5(self,o):
        core=self.core;model=core.model;px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=o['cash']+q@px;w=q*px/nav
        st=np.column_stack([np.r_[w,o['cash']/nav],np.full(31,o['cash']/nav),np.full(31,1-nav/core.peak),np.full(31,np.log(nav/1e6))]).astype('float32')
        z,p=next(iter(core.cache.values()));f=torch.zeros((1,31,147));f[:,:30,:128]=z;f[:,:30,128:131]=p;f[:,:30,131:141]=torch.tensor(o['joint_metadata']);f[:,:,141:147]=torch.tensor(o['hourly_intraday'])
        with torch.inference_mode():_,_,mu,_=model.heads(f,torch.from_numpy(st)[None],torch.tensor([2]))
        stat=model.statistical_prior.numpy()*5/20
        residual=float(torch.sigmoid(model.reliability[1]))*(p[0,:,1].numpy()-model.encoder.prior.T[1].numpy())*np.sqrt(5)
        gain=core.config['forecast_residual_gain']
        state=core.startup_state
        if state['uncertain'] and o['daily_last_session']==state['initialization_daily_last_session']:gain=core.config['startup_first_window_residual_gain']
        return stat+gain*residual+(mu[0].numpy()-stat-residual)*core.config['forecast_offset_gain']
    def decide(self,o):
        if self.settings and self.settings.get('adaptive_prior'):
            recent=np.asarray(o['recent_prior_log_mean20']);prior=np.log1p(self.core.original_prior)
            vol=np.asarray(o['recent_daily_returns'])[-60:].std(0)*np.sqrt(20)
            z=abs(recent-prior)/np.maximum(vol,.01)
            strength=np.clip((z-self.settings['shift_threshold'])/2,0,1)
            self.core.prior_blend=.25+(self.settings['maximum_blend']-.25)*strength
        answer=self.reference.decide(o)
        if self.settings is None:return answer
        c=self.settings;detail=answer['detail']
        if c.get('entry_gate'):
            px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);current=q*px/nav
            w=None if answer['action']=='HOLD' else np.array([answer['weights'][s] for s in SYMBOLS])
            observed_dd=1-nav/self.core.peak
            adding_new=w is not None and np.any((current<1e-10)&(w>1e-10))
            source_incomplete=detail.get('ensemble_status')=='baseline_fallback'
            block=adding_new and (observed_dd>c.get('entry_drawdown',1.) or (c.get('entry_complete_source') and source_incomplete))
            detail.update(risk_entry_gate=True,risk_entry_observed_drawdown=float(observed_dd),risk_entry_new_position=bool(adding_new),risk_entry_blocked=bool(block),risk_entry_incomplete_source=bool(source_incomplete))
            if block:return dict(action='HOLD',weights=None,cash_weight=None,known_nav=nav,detail=detail)
            return answer
        if c.get('adaptive_prior'):detail['risk_prior_shift_zscore']=z.tolist();detail['risk_prior_adaptation_blend']=np.asarray(self.core.prior_blend).tolist()
        px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);cur=q*px/nav
        planning=not self.deployment_started
        h=c.get('horizon',1) if not c.get('initial_only') or planning else 1
        mu=np.asarray(detail['predicted_returns'])*h
        aligned=self.reference.source.enrich(o)
        if c.get('true_h5') and (not c.get('initial_only') or planning):
            h=5;mu=self.forecast5(o)
            if aligned.get('aligned_status')=='ok':
                p=np.stack([m.predict(features(aligned['aligned_intraday'],o['joint_metadata'],o['deep_X']))*self.spec['target_scale']*self.spec['calibration_beta'] for m in self.spec['models']]);p-=p.mean(1,keepdims=True)
                p=np.expm1(p+np.log1p(mu.mean()));p-=p.mean(1,keepdims=True);tree=p.mean(0);noise=p.std(0)
                alpha=c.get('blend',.05)*abs(tree)/(abs(tree)+noise+.25*self.spec['confidence_scale_2024']+1e-12)
                mu+=alpha*(tree-(mu-mu.mean()));mu+=self.forecast5(o).mean()-mu.mean()
        if c.get('long_prior'):
            opinion=None
            if aligned.get('aligned_status')=='ok':
                p=np.stack([m.predict(features(aligned['aligned_intraday'],o['joint_metadata'],o['deep_X']))*self.spec['target_scale']*self.spec['calibration_beta'] for m in self.spec['models']]);p-=p.mean(1,keepdims=True)
                # Explicit stationary-drift assumption: five-day excess log return
                # converted to a geometric daily prior, not a newly fitted1-day label.
                opinion=np.expm1(p.mean(0)/5)
                self.long_signal=dict(as_of=o['as_of'],day=o['session_date'],opinion=opinion.tolist())
            elif self.long_signal:
                age=(pd.Timestamp(o['as_of'])-pd.Timestamp(self.long_signal['as_of'])).total_seconds()
                if self.long_signal['day']==o['session_date'] and 0<=age<=3900:opinion=np.array(self.long_signal['opinion'])
            if opinion is not None:
                signal=np.maximum(opinion,0) if c.get('positive_prior') else opinion
                mu+=c['long_prior']*signal*h
                detail['risk_long_prior']=signal.tolist();detail['risk_long_prior_stationary_drift_assumption']=True
        if c.get('continuity'):
            if detail.get('ensemble_status')=='ok':
                self.last_signal=dict(as_of=o['as_of'],day=o['session_date'],daily_last_session=o['daily_last_session'],correction=(np.asarray(detail['predicted_returns'])-np.asarray(detail['ensemble_baseline_predictions'])).tolist())
            elif self.last_signal:
                age=(pd.Timestamp(o['as_of'])-pd.Timestamp(self.last_signal['as_of'])).total_seconds()
                if self.last_signal['day']==o['session_date'] and self.last_signal['daily_last_session']==o['daily_last_session'] and 0<=age<=3900:
                    mu+=np.asarray(self.last_signal['correction'])*h;detail['risk_continuity_used']=True;detail['risk_continuity_age_seconds']=age
        r=np.asarray(o['recent_daily_returns'],float);cov=(1-self.core.cov_blend)*self.core.original_covariance/20+self.core.cov_blend*LedoitWolf().fit(r[-126:]).covariance_
        if c.get('covariance')=='recent20':cov=.5*cov+.5*LedoitWolf().fit(r[-20:]).covariance_
        if c.get('covariance')=='downside':
            down=np.minimum(r[-60:],0);tail=down.T@down/len(down);cov=.5*cov+.5*tail
        if c.get('tail_risk'):
            quantile=None
            if aligned.get('aligned_status')=='ok':
                xf=features(aligned['aligned_intraday'],o['joint_metadata'],o['deep_X'])
                quantile=np.mean([m.predict(xf) for m in self.tail_spec['models']],axis=0)
                self.tail_last=dict(day=o['session_date'],as_of=o['as_of'],prediction=quantile.tolist())
            elif self.tail_last:
                age=(pd.Timestamp(o['as_of'])-pd.Timestamp(self.tail_last['as_of'])).total_seconds()
                if self.tail_last['day']==o['session_date'] and 0<=age<=3900:quantile=np.array(self.tail_last['prediction'])
            if quantile is not None:
                tail_scale=np.maximum(-quantile,1e-4)
                factor=tail_scale/np.maximum(np.sqrt(np.diag(cov)),1e-4)
                # Relative risk adjustment only; preserve common risk level.
                factor/=np.exp(np.mean(np.log(factor)))
                factor=np.clip(factor,.5,2.)**c['tail_risk']
                cov=factor[:,None]*cov*factor[None,:]
                detail.update(risk_tail_quantile=quantile.tolist(),risk_tail_relative_covariance_scale=factor.tolist(),risk_tail_training_last_target=self.tail_spec['training_last_target'])
        cov*=h;mu=np.asarray(mu)
        if c.get('aligned_neural'):
            log_opinion=self.aligned_forecast(o)
            expert=np.expm1(log_opinion+np.log1p(mu.mean()/h));expert-=expert.mean()
            alpha=c['aligned_neural']
            mu=(1-alpha)*(mu-mu.mean())+alpha*expert*h+mu.mean()
            detail.update(risk_aligned_neural_blend=alpha,risk_aligned_neural_log_predictions=log_opinion.tolist(),risk_aligned_neural_trained_through=self.aligned_spec['training_last_target'])
        w,allocation=allocate(mu,cov,cur,self.core.config['risk']*c.get('risk_gain',1),detail['actual_stock_budget_limit'],min(c.get('asset_cap',.3),detail['actual_asset_cap']),self.groups,c.get('sector_cap'),margin=detail.get('ensemble_uncertainty_margin',0.)*h)
        if w is not None and w.sum()>1e-10:self.deployment_started=True
        detail.update(allocation,risk_initial_planning_used=planning and c.get('initial_only',False),risk_deployment_started=self.deployment_started,risk_settings=c,risk_forecast_days=h,risk_true_h5=c.get('true_h5',False),risk_scenario_linear_scaling=not c.get('true_h5',False) and h!=1,risk_all_round_reconsideration=True,risk_prediction=mu.tolist(),risk_future_prices_used=False)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
