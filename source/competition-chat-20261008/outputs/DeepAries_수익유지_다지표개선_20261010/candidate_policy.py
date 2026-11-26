"""Preserve return reference and exposure budget, adjust prediction or allocation."""
from pathlib import Path
import importlib.util,sys
import numpy as np
PRIOR=Path(__file__).resolve().parent.parent/'DeepAries_추가개선_20261010'
sys.path.append(str(PRIOR))
spec=importlib.util.spec_from_file_location('preserved_research_policy',PRIOR/'candidate_policy.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from base_optimizer import SYMBOLS,optimize
class CandidateAgent:
    def __init__(self,variant):
        self.runtime_variant=variant if variant.startswith('runtime_') else None
        if self.runtime_variant:
            sys.path.append(str(Path(__file__).resolve().parent/'runtime'))
            from policy import Agent
            self.core=Agent();self.special=False;self.aligned=False;return
        self.variant=variant;self.budget=.95;self.aligned=variant.startswith('aligned_');self.special=variant.startswith(('feeexact_','rotation_','margin_','neural_'))
        if self.aligned:
            aligned=PRIOR.parent/'DeepAries_정렬개선_20261010';sys.path.append(str(aligned))
            spec2=importlib.util.spec_from_file_location('alignment_research_policy',aligned/'candidate_policy.py');m2=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(m2);self.core=m2.CandidateAgent(variant);return
        if self.special:
            parts=variant.split('_')
            if variant.startswith('neural_'):
                tags={v[0]:v[1:] for v in parts[1:] if v[0] in 'rcwbopu' and v[1:].replace('.','').isdigit()};b=int(tags.get('b',25));c=float(tags.get('c',25));w=int(tags.get('w',126));self.residual_gain=int(tags['r'])/100;self.offset_gain=int(tags['o'])/100;self.budget=float(tags.get('u',95))/100
            else:b=int(parts[1][1:]);c=int(parts[2][1:]);w=int(parts[3][1:])
            self.window=w;self.cb=c/100;self.premium=float(tags.get('p',0))/100000 if variant.startswith('neural_') else int(parts[4][1:])/100000 if len(parts)>4 else 0
            core=f'unitprior_b{b}_rolling_cov{int(c) if c==int(c) else 25}_w{w}_budget95'
        else:core='unitprior_b25_rolling_cov25_w126_budget95' if variant=='current_verified_candidate' else variant
        if variant.endswith('_precision'):core='precisionprior_rolling_cov25_w126_budget95'
        self.core=module.CandidateAgent(core)
    def decide(self,o):
        if self.runtime_variant=='runtime_selected_llm':
            from replay_fixture import signal
            o=dict(o,llm_signal=signal(o))
        a=self.core.decide(o)
        if not self.special:return a
        mu=np.asarray(a['detail']['predicted_returns'])
        if self.variant.startswith('neural_'):
            import torch
            model=self.core.base.model;_,enc=next(iter(self.core.base.cache.values()));residual=float(torch.sigmoid(model.reliability[0]).detach())*(enc[0,:,0].detach().numpy()-model.encoder.prior.T[0].detach().numpy())
            stat=model.statistical_prior.numpy()/20;offset=mu-stat-residual
            mu=stat+self.residual_gain*residual+self.offset_gain*offset
            if self.variant.endswith('_units'):mu=mu-stat+np.expm1(np.log1p(model.statistical_prior.numpy())/20)
        cov=self.core.base.model.statistical_cov.numpy()/20
        cov=(1-self.cb)*cov+self.cb*self.core.covcache[(o['session_date'],self.window)]
        px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);cur=q*px/nav
        if self.variant.endswith('_prox'):
            from proximal_allocation import optimize_proximal
            w,d=optimize_proximal(mu,cov,cur,.5,self.budget,self.premium)
        elif self.variant.endswith('_vmargin'):
            from volatility_buffer import optimize_vector
            vol=np.sqrt(np.maximum(0,np.diag(cov)));margin=self.premium*np.clip(vol/np.median(vol),.5,2)
            w,d=optimize_vector(mu,cov,cur,.5,self.budget,uncertainty_margin=margin);d.update(buffer_scaling='causal daily volatility relative to cross-sectional median, clipped0.5-2',forecast_uncertainty_not_empirically_calibrated=True)
        elif self.variant.endswith('_exposure'):
            from composition_proposal import fixed_exposure
            risk=float(self.variant.split('_')[3][1:]);reference,_=optimize(mu,cov,cur,.5,self.budget);mass=min(self.budget,float(reference.sum()) if reference is not None else float(cur.sum()))
            w,d=fixed_exposure(mu,cov,cur,risk,mass,0.);post=1-d['estimated_fee_fraction'];gain=post*(1+mu@w-.25*(w@cov@w))-(1+mu@cur-.25*(cur@cov@cur))
            d.update(composition_risk=risk,composition_utility_gain=d['net_utility_gain'],net_utility_gain=float(gain),stock_exposure_controller='same0.5risk proposal and final economic gate',matched_mass=mass)
            if gain<=1e-9:w=None
        elif self.variant.endswith('_match'):
            from allocation import fixed_exposure
            risk=float(self.variant.split('_')[3][1:]);reference,_=optimize(mu,cov,cur,.5,self.budget);mass=min(self.budget,float(reference.sum()) if reference is not None else float(cur.sum()))
            w,d=fixed_exposure(mu,cov,cur,risk,mass,0.);d.update(composition_risk=risk,stock_exposure_controller='same0.5risk forecast on same account',matched_mass=mass)
        elif self.variant.startswith('feeexact_') or self.variant.endswith('_exact'):
            from exact_allocation import optimize_exact
            w,d=optimize_exact(mu,cov,cur,.5,self.budget)
        elif self.variant.startswith('rotation_') or self.variant.endswith('_rot'):
            from rotation_allocation import optimize_rotation
            w,d=optimize_rotation(mu,cov,cur,.5,self.premium,budget=self.budget)
        else:w,d=optimize(mu,cov,cur,.5,self.budget,uncertainty_margin=self.premium)
        detail={**a['detail'],**d,'candidate':self.variant,'stock_budget_limit':self.budget,'risk':.5,'actual_fee_per_side':.001,'predicted_returns':mu.tolist(),'covariance_blend':self.cb}
        if self.variant.startswith('neural_'):detail.update(residual_gain=self.residual_gain,offset_gain=self.offset_gain,neural_component_ablation=True)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
