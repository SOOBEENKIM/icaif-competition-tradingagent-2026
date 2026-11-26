"""Isolated one-day expert ensemble; baseline numerical behavior stays untouched."""
from pathlib import Path
import sys,json
import numpy as np,torch,joblib
from sklearn.covariance import LedoitWolf
from policy import Agent as BaseAgent
from startup_allocation import optimize_proximal
from base_optimizer import SYMBOLS
from features import features
from aligned_source import ReplayAlignedSource
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'dependencies'))

class CandidateAgent:
    def __init__(self,variant,source_factory=None):
        self.variant=variant;self.core=BaseAgent();self.source=(source_factory or ReplayAlignedSource)()
        self.enabled=variant!='runtime_baseline'
        if self.enabled:
            self.spec=joblib.load(ROOT/('lightgbm_rank_h7.joblib' if '_rank_' in variant else 'lightgbm_h7.joblib'))
            self.additive='additive' in variant;self.anchor=variant.endswith('_anchor')
            self.alpha=1. if variant=='runtime_tree' else int(variant.split('additive' if self.additive else 'ensemble')[1].split('_')[0])/100
            self.robust=variant.endswith('_agent')
    def decide(self,o):
        base=self.core.decide(o)
        import copy
        self.last_baseline_answer=copy.deepcopy(base)
        if not self.enabled:return base
        o=self.source.enrich(o);detail=base['detail']
        if o.get('aligned_status')!='ok':
            detail.update(ensemble_status='baseline_fallback',ensemble_reason=o.get('aligned_reason'),ensemble_alpha=0.)
            return base
        x=features(o['aligned_intraday'],o['joint_metadata'],o['deep_X'])
        predictions=np.stack([m.predict(x)*self.spec['target_scale']*self.spec['calibration_beta'] for m in self.spec['models']])
        predictions-=predictions.mean(1,keepdims=True)
        mu0=np.array(detail['predicted_returns'])
        predictions=np.expm1(predictions+np.log1p(mu0.mean()))
        predictions-=predictions.mean(1,keepdims=True)
        tree=predictions.mean(0);noise=predictions.std(0);relative0=mu0-mu0.mean()
        alpha=np.full(30,self.alpha)
        if self.robust:
            alpha*=abs(tree)/(abs(tree)+noise+.25*self.spec['confidence_scale_2024']+1e-12)
        mu=mu0+alpha*(tree if self.additive else tree-relative0)
        # A per-asset reliability gate need not sum to zero; restore baseline
        # market component so no directional cash bias is injected by this step.
        mu+=mu0.mean()-mu.mean()
        risk=float(self.core.config['risk']);r=np.asarray(o['recent_daily_returns'],float)[-int(self.core.config['recent_covariance_window']):]
        cov=(1-self.core.cov_blend)*self.core.original_covariance/20+self.core.cov_blend*LedoitWolf().fit(r).covariance_
        px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);current=q*px/nav
        margin=float(np.mean(alpha*noise))*.25 if self.robust else 0.
        w,allocation=optimize_proximal(mu,cov,current,risk,detail['actual_stock_budget_limit'],margin=margin,asset_cap=detail['actual_asset_cap'])
        robust_rejected=False;worst_gain=None
        if self.robust and w is not None:
            post=1-allocation['estimated_fee_fraction']
            experts=mu0[None]+alpha[None]*(predictions if self.additive else predictions-relative0[None]);experts+=mu0.mean()-experts.mean(1,keepdims=True)
            gains=[post*(1+e@w-.5*risk*w@cov@w)-(1+e@current-.5*risk*current@cov@current) for e in experts]
            worst_gain=float(min(gains))
            if worst_gain<=1e-9:w=None;robust_rejected=True
        if self.anchor:
            bw=np.array([base['weights'][s] for s in SYMBOLS]) if base['action']=='TRADE' else current
            def exact_utility(w,e):
                lo,hi=0.,1.
                for _ in range(60):
                    mid=(lo+hi)/2
                    if mid+.001*abs(w*mid-current).sum()>1:hi=mid
                    else:lo=mid
                post=(lo+hi)/2
                return post*(1+e@w-.5*risk*w@cov@w)
            proposed=w if w is not None else current
            # Alternative HOLD has no transaction; don't accidentally rebalance
            # mark-to-market current weights when estimating its utility.
            def value(w,e,trade):return exact_utility(w,e) if trade else 1+e@current-.5*risk*current@cov@current
            dominance=[value(proposed,e,w is not None)-value(bw,e,base['action']=='TRADE') for e in [mu0,mu]]
            if min(dominance)<=1e-9:
                detail.update(ensemble_status='baseline_dominance_fallback',ensemble_alpha=self.alpha,ensemble_anchor_dominance=dominance,ensemble_tree_predictions=tree.tolist(),ensemble_baseline_predictions=mu0.tolist())
                return base
        detail.update(allocation,ensemble_status='ok',ensemble_alpha=float(self.alpha),ensemble_effective_alpha=alpha.tolist(),ensemble_tree_predictions=tree.tolist(),ensemble_baseline_predictions=mu0.tolist(),predicted_returns=mu.tolist(),ensemble_seed_std=noise.tolist(),ensemble_agent_improved=self.robust,ensemble_uncertainty_margin=margin,ensemble_robust_rejected=robust_rejected,ensemble_worst_expert_utility_gain=worst_gain,ensemble_horizon_days=1,ensemble_relative_log_to_simple=True,ensemble_training_last_target=self.spec['training_last_target'],ensemble_future_prices_used=False,ensemble_price_basis='normalized historical labels; raw2026 features and fills',ensemble_input_provenance=o.get('aligned_input_provenance','original mock minute archive'))
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
