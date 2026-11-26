"""Preserve the verified DeepAries candidate and compare independent experts."""
from pathlib import Path
import sys,importlib.util
import numpy as np
from sklearn.covariance import LedoitWolf
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'DeepAries_추가개선_20261010'
sys.path.append(str(OLD))
spec=importlib.util.spec_from_file_location('previous_improvement_candidates',OLD/'candidate_policy.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from linear_head import LinearHead
from base_optimizer import optimize,SYMBOLS

class CandidateAgent:
    def __init__(self,variant):
        self.variant=variant;self.core=module.CandidateAgent('unitprior_b25_rolling_cov25_w126_budget95');self.covcache={}
        if variant!='current_verified_candidate':
            parts=variant.split('_');self.diversify=parts[0]=='diversify';self.allocation_risk=float(parts[1][1:]) if self.diversify else .5;self.force_full=self.diversify and parts[-1]=='full';self.blend=int(parts[2][1:])/100;self.matched=parts[-1]=='matched';self.robust=parts[-1]=='robust';self.market=parts[0]=='market';self.horizon_days=5. if parts[0].startswith('horizon') else 1.;self.aligned=parts[0] in ('aligned','alignednet','market','horizontree','horizonnet','horizoncore')
            if parts[0]=='diversifyhorizon':self.diversify=True;self.allocation_risk=float(parts[1][1:]);self.force_full=True;self.horizon_days=5.
            if parts[0].startswith('risk'):self.allocation_risk=4.;self.aligned=parts[0] in ('riskaligned','riskalignednet')
            self.forecast_gate=parts[0] in ('gatedtree','riskgatedtree');self.aligned=self.aligned or self.forecast_gate
            self.entry_mode=parts[0] in ('riskentrytree','riskentrycore');self.risk_matched=parts[0]=='riskmatchedtree';self.risk_full=parts[0]=='riskfulltree';self.aligned=self.aligned or self.risk_matched or self.risk_full or self.entry_mode;self.force_full=self.force_full or self.risk_full or self.entry_mode
            if self.diversify or parts[0] in ('riskcore','riskentrycore'):
                from types import SimpleNamespace
                self.head=SimpleNamespace(predict=lambda o:np.zeros(30),spec=dict(horizon_days=1.,selection={'method':'no new forecast; same exposure diversification control'}))
                if self.entry_mode:
                    from aligned_head import ReplayAlignedSource
                    self.source=ReplayAlignedSource()
            elif self.aligned:
                from aligned_head import AlignedHead,ReplayAlignedSource
                if self.market:
                    from market_head import MarketHead
                    self.head=MarketHead(int(parts[1][1:]))
                elif parts[0] in ('alignednet','horizonnet','riskalignednet'):
                    from aligned_net import AlignedNetHead
                    self.head=AlignedNetHead(int(parts[1][1:]))
                else:self.head=AlignedHead(int(parts[1][1:]))
                self.source=ReplayAlignedSource()
            else:self.head=LinearHead(int(parts[1][1:]))
    def decide(self,o):
        answer=self.core.decide(o)
        if self.variant=='current_verified_candidate':return answer
        if self.aligned:
            o=self.source.enrich(o)
            if o['aligned_status']!='ok' and self.allocation_risk==.5:
                answer['detail'].update(aligned_status=o['aligned_status'],aligned_reason=o['aligned_reason'],candidate=self.variant);return answer
        p=np.zeros(30) if self.aligned and o['aligned_status']!='ok' else self.head.predict(o);mu=np.asarray(answer['detail']['predicted_returns']);alpha=p if self.market else p-p.mean()
        if self.forecast_gate:
            momentum=np.asarray(o['joint_metadata'])[:,:3];sign=np.where(abs(momentum)<=1e-6,0,np.sign(momentum));stable=(sign==sign[:,:1]).all(1)&(sign[:,0]!=0);allowed=stable&(np.sign(alpha)==sign[:,0]);alpha=np.where(allowed,alpha,0.);alpha-=alpha.mean()
        if np.max(abs(alpha*self.blend))<1e-12 and self.horizon_days==1. and not self.diversify and self.allocation_risk==.5:
            answer['detail'].update(candidate=self.variant,forecast_correction_status='zero_calibrated_alpha',independent_alpha_used=False)
            return answer
        if self.aligned:
            if not np.isfinite(mu).all() or (mu<=-1).any():raise ValueError('Invalid base point-return units')
            mu=np.expm1(self.horizon_days*(np.log1p(mu)+self.blend*alpha))
        else:mu=np.expm1(self.horizon_days*np.log1p(mu+self.blend*alpha)) if self.horizon_days!=1. else mu+self.blend*alpha
        day=o['session_date']
        if day not in self.covcache:
            df=self.core.daily[self.core.daily.session_date<day];close=df.pivot(index='session_date',columns='symbol',values='close').sort_index().reindex(columns=SYMBOLS).to_numpy();ret=np.diff(np.log(close),axis=0)[-126:];self.covcache={day:.75*self.core.base.model.statistical_cov.numpy()/20+.25*LedoitWolf().fit(ret).covariance_}
        cov=self.covcache[day]*self.horizon_days;px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);current=q*px/nav
        if self.risk_matched and np.max(abs(alpha*self.blend))<1e-12:
            w,d=optimize(mu,cov,current,self.allocation_risk,.95);d={**answer['detail'],**d};d.update(candidate=self.variant,forecast_correction_status='zero_calibrated_alpha',forecast_fallback_matches_riskcore=True,predicted_returns=mu.tolist(),aligned_status=o.get('aligned_status'),aligned_reason=o.get('aligned_reason'))
            return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=d)
        if self.entry_mode and current.sum()>1e-10:
            w,detail=optimize(mu,cov,current,self.allocation_risk,.95)
        elif self.matched or self.force_full:
            from allocation import fixed_exposure
            if self.risk_matched:
                base_w,_=optimize(np.asarray(answer['detail']['predicted_returns']),cov,current,self.allocation_risk,.95);mass=float(base_w.sum()) if base_w is not None else float(current.sum())
            else:mass=.95 if self.force_full else sum(answer['weights'].values()) if answer['action']=='TRADE' else float(current.sum())
            w,detail=fixed_exposure(mu,cov,current,self.allocation_risk,mass,0.)
        else:
            margin=0.
            if self.robust:
                members=self.head.predict_members(o);margin=self.blend*float(np.sqrt(np.mean(np.var(members,axis=0,ddof=1))))
            w,detail=optimize(mu,cov,current,self.allocation_risk,.95,uncertainty_margin=margin)
        detail={**answer['detail'],**detail};detail.update(predicted_returns=mu.tolist(),linear_alpha=alpha.tolist(),linear_blend=self.blend,linear_horizon_days=self.head.spec['horizon_days'],linear_selection_2024=self.head.spec['selection'],forecast_return_anchor='observed training execution open; not source quote',candidate=self.variant)
        if self.aligned:detail.update(aligned_status=o['aligned_status'],aligned_reason=o.get('aligned_reason'),aligned_source_ends_utc=o.get('aligned_source_ends_utc',[]),historical_price_normalization='provided completed historical daily basis, not unadjusted training account replay')
        if self.aligned:detail['return_composition_units']='expm1(log1p(base point simple return) + blend * centered daily log excess forecast)'
        if self.horizon_days!=1.:detail.update(return_composition_units='expm1(horizon_days * (base daily log return + blend * daily correction))',optimization_horizon_days=self.horizon_days,covariance_scaling='linear horizon scaling, explicit modeling assumption',fixed_holding_rule=False,every_round_decision=True)
        if self.diversify:detail.update(allocation_risk_penalty=self.allocation_risk,stock_exposure_contract='95percent fixed target' if self.force_full else 'same causal base proposal or current exposure',independent_forecast_alpha_used=False,neural_weights_unchanged=True)
        if self.variant.startswith('risk'):detail.update(allocation_risk_penalty=self.allocation_risk,stock_exposure_contract='same95percent budget limit; actual exposure is measured',forecast_fallback='zero correction and same risk4 account decision',base_core_state_kept_current=True)
        if self.forecast_gate:detail.update(forecast_direction_gate=allowed.tolist(),gate_uses_only_completed_momentum=True,raw_forecast_excess=(p-p.mean()).tolist(),gate_recentered_to_zero_mean=True,LLM_independent_alpha_claimed=False)
        if self.risk_matched:detail.update(exposure_reference='risk4 core on same current account; not risk0.5 reference',exposure_reference_mass=mass)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
