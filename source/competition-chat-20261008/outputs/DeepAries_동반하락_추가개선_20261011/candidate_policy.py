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
    def __init__(self,variant,source_factory=None,partial_source_factory=None):
        self.variant=variant;self.settings=CONFIGS.get(variant)
        self.reference=Reference('runtime_baseline' if variant=='runtime_baseline' else 'runtime_ensemble05_agent',source_factory=source_factory)
        self.core=self.reference.core;self.last_signal=None;self.long_signal=None;self.deployment_started=False;self.startup_anchor_context=None;self.diversification_anchor_active=False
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
        self.joint_last=None
        if self.settings and self.settings.get('joint_downside'):
            from joint_downside_model import JointDownside
            self.joint_model=JointDownside(ROOT/self.settings.get('joint_model_file','joint_downside_h7.joblib'))
        self.executed_turnover=0.;self.execution_receipts={}
        self.sector_last=None
        if self.settings and self.settings.get('sector_alpha'):self.sector_spec=joblib.load(ROOT/self.settings.get('sector_model_file','sector_alpha_h7.joblib'))
        self.graph_last=None
        if self.settings and self.settings.get('graph_alpha'):
            if self.settings.get('partial_graph'):
                from partial_graph import PartialExpert
                from partial_source import PartialSource
                self.graph_expert=PartialExpert(ROOT/'partial_graph.pt');self.partial_source=(partial_source_factory or PartialSource)()
            else:
                from graph_alpha import GraphExpert
                self.graph_expert=GraphExpert(ROOT/'graph_alpha.pt')
    def observe_fill(self,round_id,executed_at,nav_before,traded_notional):
        if not self.settings or not self.settings.get('turnover_budget'):return
        if nav_before<=0 or traded_notional<0:raise ValueError('Invalid completed execution receipt')
        receipt=dict(executed_at=executed_at,nav_before=float(nav_before),traded_notional=float(traded_notional))
        if round_id in self.execution_receipts:
            if self.execution_receipts[round_id]!=receipt:raise ValueError('Conflicting completed execution receipt')
            return
        self.execution_receipts[round_id]=receipt;self.executed_turnover+=traded_notional/nav_before
    def export_state(self):
        return dict(schema=2,identity=self.artifact_identity(),variant=self.variant,settings=self.settings,core=dict(first=self.core.first,peak=self.core.peak,next_clock=self.core.next_clock,startup_state=self.core.startup_state),last_signal=self.last_signal,long_signal=self.long_signal,tail_last=self.tail_last,joint_last=self.joint_last,sector_last=self.sector_last,graph_last=self.graph_last,deployment_started=self.deployment_started,startup_anchor_context=self.startup_anchor_context,diversification_anchor_active=self.diversification_anchor_active,executed_turnover=self.executed_turnover,execution_receipts=self.execution_receipts)
    def artifact_identity(self):
        import hashlib
        names=['candidate_policy.py','ensemble_reference.py','aligned_source.py','features.py','risk_allocator.py','turnover_budget.py','entry_confirmation.py','joint_downside_model.py','sector_alpha.py','graph_alpha.py','partial_graph.py','partial_source.py','masked_allocation.py','diversified_allocation.py','live_adapter.py','VARIANT_CONFIGS.json','runtime/official_runner.py']
        files=[ROOT/n for n in names if (ROOT/n).exists()]+list(ROOT.glob('*.joblib'))+list(ROOT.glob('*.pt'))+list((ROOT/'runtime/agent').rglob('*.py'))+list((ROOT/'runtime/agent').glob('*.json'))+list((ROOT/'runtime/agent').glob('*.pt'))
        return hashlib.sha256(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)},sort_keys=True).encode()).hexdigest()
    def restore_state(self,state):
        if state.get('schema')!=2 or state.get('identity')!=self.artifact_identity() or state.get('variant')!=self.variant or state.get('settings')!=self.settings:raise ValueError('Checkpoint artifact/variant/config mismatch')
        receipts=state['execution_receipts'];total=sum(r['traded_notional']/r['nav_before'] for r in receipts.values())
        if abs(total-state['executed_turnover'])>1e-10:raise ValueError('Checkpoint turnover ledger mismatch')
        for k,v in state['core'].items():setattr(self.core,k,v)
        for k in ['last_signal','long_signal','tail_last','joint_last','sector_last','graph_last','deployment_started','startup_anchor_context','diversification_anchor_active','executed_turnover','execution_receipts']:setattr(self,k,state[k])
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
        initializing=self.core.startup_state is None
        if self.settings and self.settings.get('adaptive_prior'):
            recent=np.asarray(o['recent_prior_log_mean20']);prior=np.log1p(self.core.original_prior)
            vol=np.asarray(o['recent_daily_returns'])[-60:].std(0)*np.sqrt(20)
            z=abs(recent-prior)/np.maximum(vol,.01)
            strength=np.clip((z-self.settings['shift_threshold'])/2,0,1)
            self.core.prior_blend=.25+(self.settings['maximum_blend']-.25)*strength
        answer=self.reference.decide(o)
        if self.settings is None:return answer
        c=self.settings;detail=answer['detail']
        if c.get('turnover_budget'):
            if any(pd.Timestamp(r['executed_at'])>pd.Timestamp(o['as_of']) for r in self.execution_receipts.values()):raise ValueError('Execution receipt is future relative to decision input')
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
        matrix=None
        if c.get('joint_downside'):
            matrix=None
            if aligned.get('aligned_status')=='ok':
                matrix=self.joint_model.predict(aligned)
                self.joint_last=dict(day=o['session_date'],as_of=o['as_of'],matrix=matrix.tolist())
            elif self.joint_last:
                age=(pd.Timestamp(o['as_of'])-pd.Timestamp(self.joint_last['as_of'])).total_seconds()
                if self.joint_last['day']==o['session_date'] and 0<=age<=3900:matrix=np.asarray(self.joint_last['matrix'])
            if matrix is not None:
                if c.get('joint_mode')=='correlation':
                    s=np.sqrt(np.maximum(np.diag(matrix),1e-10));corr=matrix/(s[:,None]*s[None,:]);vol=np.sqrt(np.diag(cov));target=vol[:,None]*corr*vol[None,:]
                else:target=matrix*np.trace(cov)/max(1e-10,np.trace(matrix))
                blend=c['joint_downside'];cov=(1-blend)*cov+blend*target
                detail.update(risk_joint_mode=c.get('joint_mode','moments'),risk_joint_blend=blend,risk_joint_pair_count=465,risk_joint_training_last_target=self.joint_model.spec['training_last_target'],risk_joint_predicted_moment=matrix.tolist())
        cov*=h;mu=np.asarray(mu)
        if c.get('aligned_neural'):
            log_opinion=self.aligned_forecast(o)
            expert=np.expm1(log_opinion+np.log1p(mu.mean()/h));expert-=expert.mean()
            alpha=c['aligned_neural']
            mu=(1-alpha)*(mu-mu.mean())+alpha*expert*h+mu.mean()
            detail.update(risk_aligned_neural_blend=alpha,risk_aligned_neural_log_predictions=log_opinion.tolist(),risk_aligned_neural_trained_through=self.aligned_spec['training_last_target'])
        if c.get('sector_alpha'):
            opinion=None
            if aligned.get('aligned_status')=='ok':
                from sector_alpha import sector_features
                xf=sector_features(aligned['aligned_intraday'],o['joint_metadata'],o['deep_X'],self.sector_spec['sector_codes'])
                p=np.mean([m.predict(xf) for m in self.sector_spec['models']],axis=0)*self.sector_spec['target_scale']*self.sector_spec['calibration_beta'];p-=p.mean()
                p/=self.sector_spec.get('horizon_sessions',1)
                opinion=np.expm1(p+np.log1p(mu.mean()/h));opinion-=opinion.mean()
                self.sector_last=dict(as_of=o['as_of'],day=o['session_date'],opinion=opinion.tolist())
            elif self.sector_last:
                age=(pd.Timestamp(o['as_of'])-pd.Timestamp(self.sector_last['as_of'])).total_seconds()
                if self.sector_last['day']==o['session_date'] and 0<=age<=3900:opinion=np.array(self.sector_last['opinion'])
            if opinion is not None:
                alpha=c['sector_alpha']
                if c.get('sector_mode')=='additive':mu+=alpha*opinion*h
                else:mu=(1-alpha)*(mu-mu.mean())+alpha*opinion*h+mu.mean()
                detail.update(risk_sector_alpha=alpha,risk_sector_mode=c.get('sector_mode','blend'),risk_sector_predictions=opinion.tolist(),risk_sector_no_individual_identifier=True,risk_sector_stationary_drift_assumption=self.sector_spec.get('horizon_sessions',1)!=1,risk_sector_original_label_sessions=self.sector_spec.get('horizon_sessions',1))
        if c.get('graph_alpha'):
            opinion=None;index=0 if c.get('graph_horizon',1)==1 else 1;horizon=self.graph_expert.spec['horizon_sessions'][index]
            graph_input=self.partial_source.enrich(o) if c.get('partial_graph') else aligned
            graph_available=graph_input.get('partial_status') in ('ok','partial') if c.get('partial_graph') else aligned.get('aligned_status')=='ok'
            if graph_available:
                predictions=self.graph_expert.predict(graph_input,index)/horizon
                self.graph_last=dict(as_of=o['as_of'],day=o['session_date'],predictions=predictions.tolist());opinion=predictions
            elif self.graph_last and not c.get('partial_graph'):
                age=(pd.Timestamp(o['as_of'])-pd.Timestamp(self.graph_last['as_of'])).total_seconds()
                if self.graph_last['day']==o['session_date'] and 0<=age<=3900:opinion=np.array(self.graph_last['predictions'])
            if opinion is not None:
                signal=opinion.mean(0);noise=opinion.std(0);mu_mean=mu.mean()
                expert=np.expm1(signal+np.log1p(mu_mean/h));expert-=expert.mean()
                confidence=self.graph_expert.spec['confidence_scale_2024'][index]/horizon
                alpha=c['graph_alpha']*abs(signal)/(abs(signal)+noise+.25*confidence+1e-12)
                mu+=alpha*(expert*h if c.get('graph_mode')=='additive' else expert*h-(mu-mu_mean));mu+=mu_mean-mu.mean()
                detail.update(risk_graph_blend=alpha.tolist(),risk_graph_relative_daily_log_prediction=signal.tolist(),risk_graph_label_sessions=horizon,risk_graph_stationary_drift_assumption=horizon!=1,risk_graph_no_individual_identifier=True,risk_graph_training_last_target=self.graph_expert.spec['training_last_target'])
        cap=min(c.get('asset_cap',.3),detail['actual_asset_cap'])
        if c.get('partial_graph'):
            valid_nodes=np.asarray(graph_input['partial_valid_mask'],bool)
            # Missing node carries no invented price or model opinion. Held
            # positions may be reduced; no new/additional purchases allowed.
            cap=np.where(valid_nodes,cap,np.minimum(cur,cap))
            detail.update(risk_partial_valid_mask=valid_nodes.tolist(),risk_partial_reasons=graph_input['partial_missing_reasons'],risk_partial_prices_imputed=False)
        if c.get('diversification_mass_floor'):
            from diversified_allocation import allocate_mass
            w,allocation=allocate_mass(mu,cov,cur,self.core.config['risk']*c.get('risk_gain',1),detail['actual_stock_budget_limit'],cap,c['diversification_mass_floor'],detail.get('ensemble_uncertainty_margin',0.)*h)
        elif c.get('confirmed_entry'):
            # Confirmation uses historical model calibration, completed daily
            # momentum and current/past input only, equally for all stocks.
            past=np.asarray(o['joint_metadata'])[:,:3]
            confidence=self.sector_spec['confidence_scale_2024']*c.get('confirmation_sigma',1.)/self.sector_spec.get('horizon_sessions',1)
            confirmed=np.zeros(30,dtype=bool) if opinion is None else (opinion>confidence)&np.all(past>0,axis=1)&(mu>0)
            ordinary=np.zeros(30,dtype=bool) if answer['action']=='HOLD' else np.asarray([answer['weights'][s] for s in SYMBOLS])>1e-10
            allowed=(cur>1e-10)|ordinary|confirmed;cap=np.where(allowed,cap,0.)
            from risk_allocator import allocate_loss_limit
            w,allocation=allocate_loss_limit(mu,cov,cur,self.core.config['risk']*c.get('risk_gain',1),detail['actual_stock_budget_limit'],cap,cov,1e3,0.,detail.get('ensemble_uncertainty_margin',0.)*h)
            detail.update(risk_confirmation_mask=confirmed.tolist(),risk_allowed_new_assets=allowed.tolist(),risk_confirmation_threshold=confidence)
        elif c.get('partial_graph'):
            from masked_allocation import optimize_proximal
            w,allocation=optimize_proximal(mu,cov,cur,self.core.config['risk']*c.get('risk_gain',1),detail['actual_stock_budget_limit'],detail.get('ensemble_uncertainty_margin',0.)*h,cap)
        else:w,allocation=allocate(mu,cov,cur,self.core.config['risk']*c.get('risk_gain',1),detail['actual_stock_budget_limit'],cap,self.groups,c.get('sector_cap'),margin=detail.get('ensemble_uncertainty_margin',0.)*h)
        if c.get('loss_limit') and matrix is not None:
            from risk_allocator import allocate_loss_limit
            proposed_mass=float(w.sum()) if w is not None else float(cur.sum())
            floor=proposed_mass*c.get('loss_mass_ratio',1.)
            if c.get('force_risk_trade') and np.sqrt(max(0,cur@matrix@cur))>c['loss_limit']+1e-7:floor=float(cur.sum())*c.get('loss_mass_ratio',1.)
            w,allocation=allocate_loss_limit(mu,cov,cur,self.core.config['risk']*c.get('risk_gain',1),detail['actual_stock_budget_limit'],cap,matrix,c['loss_limit'],floor,detail.get('ensemble_uncertainty_margin',0.)*h,c.get('force_risk_trade',False))
            detail.update(risk_loss_proposed_mass=proposed_mass,risk_loss_actual_drawdown_not_guaranteed=True)
        elif c.get('loss_limit'):
            # Missing risk inputs must never silently disable an enabled cap.
            w=None;allocation.update(risk_loss_status='missing_joint_risk_input_hold',risk_loss_limit=c['loss_limit'])
        if w is not None and c.get('joint_entry_confirmation'):
            from entry_confirmation import confirm_entry
            block,confirmation=confirm_entry(w,cur,aligned,matrix,c['joint_entry_confirmation'],c.get('entry_same_session',False),o['session_date'])
            detail.update(confirmation)
            if block:w=None
        if w is not None and c.get('graph_entry_complete'):
            new=(cur<1e-10)&(w>1e-10)
            if new.any():
                missing=aligned.get('aligned_status')!='ok' or opinion is None
                disagree=False if missing else bool(np.any(new&(signal<=0)))
                blocked=bool(missing or (c.get('graph_entry_consensus',False) and cur.sum()>1e-10 and disagree))
                detail.update(risk_graph_entry_blocked=blocked,risk_graph_entry_missing_current_features=missing,risk_graph_entry_opinion_disagrees=disagree)
                if blocked:w=None
        baseline_answer=self.reference.last_baseline_answer
        protect_uncertain=bool(c.get('preserve_uncertain_startup') and self.core.startup_state['uncertain'])
        baseline_w=None if baseline_answer['action']=='HOLD' else np.array([baseline_answer['weights'][s] for s in SYMBOLS])
        lost_diversifier=bool(initializing and c.get('startup_diversification_anchor') and baseline_w is not None and w is not None and np.any((baseline_w>1e-9)&(w<1e-9)) and np.all((w<=1e-9)|(baseline_w>1e-9)))
        if lost_diversifier and c.get('anchor_until_new_daily'):self.startup_anchor_context=o['daily_last_session']
        if lost_diversifier and c.get('persistent_diversification_anchor') and baseline_w.sum()>2*detail['actual_asset_cap']:
            self.diversification_anchor_active=True
        retained_context=bool(c.get('anchor_until_new_daily') and self.startup_anchor_context==o['daily_last_session'])
        if protect_uncertain or lost_diversifier or retained_context or self.diversification_anchor_active:
            w=baseline_w;mu=np.asarray(baseline_answer['detail']['predicted_returns']);cov=(1-self.core.cov_blend)*self.core.original_covariance/20+self.core.cov_blend*LedoitWolf().fit(r[-126:]).covariance_;h=1
            allocation=baseline_answer['detail'].copy()
            if w is not None and c.get('partial_graph') and np.any(w>np.asarray(cap)+1e-9):w=None
            detail.update(risk_preserve_uncertain_startup=protect_uncertain,risk_preserve_initial_diversifier=lost_diversifier,risk_baseline_allocation_retained=True,risk_startup_anchor_context=self.startup_anchor_context,risk_startup_anchor_context_retained=retained_context,risk_persistent_diversification_anchor=self.diversification_anchor_active,ensemble_uncertainty_margin=0.)
        if w is not None and c.get('turnover_budget'):
            from turnover_budget import limit_trade,fee_turnover
            remaining=c['turnover_budget']-self.executed_turnover
            w,budget_detail=limit_trade(w,cur,remaining,detail['actual_asset_cap'],detail['actual_stock_budget_limit'],c.get('turnover_quote_reserve',.02))
            if w is not None:
                gross,fee=fee_turnover(w,cur);post=1-fee;gain=post*(1+mu@w-.5*self.core.config['risk']*c.get('risk_gain',1)*w@cov@w)-(1+mu@cur-.5*self.core.config['risk']*c.get('risk_gain',1)*cur@cov@cur)-detail.get('ensemble_uncertainty_margin',0.)*h*gross
                force_ok=bool(c.get('force_risk_trade') and matrix is not None and np.sqrt(max(0,cur@matrix@cur))>c['loss_limit']+1e-7 and np.sqrt(max(0,w@matrix@w))<=c['loss_limit']+1e-7)
                if gain<=1e-9 and not force_ok:w=None;budget_detail['status']='partial_trade_utility_not_positive'
            if w is not None and c.get('loss_limit') and matrix is not None:
                if w.sum()<floor-1e-7 or np.sqrt(max(0,w@matrix@w))>c['loss_limit']+1e-7:
                    w=None;budget_detail['status']='partial_trade_conflicts_with_loss_or_mass_constraint'
            if w is not None and np.any(w>np.asarray(cap)+1e-9):
                w=None;budget_detail['status']='partial_trade_conflicts_with_entry_mask'
            if w is not None and c.get('diversification_mass_floor') and w.sum()<min(c['diversification_mass_floor'],detail['actual_stock_budget_limit'])-1e-7:
                w=None;budget_detail['status']='partial_trade_conflicts_with_stock_mass_floor'
            detail.update(risk_turnover_budget=c['turnover_budget'],risk_turnover_already_executed=self.executed_turnover,risk_turnover_budget_detail=budget_detail)
        if w is not None and w.sum()>1e-10:self.deployment_started=True
        detail.update(allocation,risk_initial_planning_used=planning and c.get('initial_only',False),risk_deployment_started=self.deployment_started,risk_settings=c,risk_forecast_days=h,risk_true_h5=c.get('true_h5',False),risk_scenario_linear_scaling=not c.get('true_h5',False) and h!=1,risk_all_round_reconsideration=True,risk_prediction=mu.tolist(),risk_future_prices_used=False)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
