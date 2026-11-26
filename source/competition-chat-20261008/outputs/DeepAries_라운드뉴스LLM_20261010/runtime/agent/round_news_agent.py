"""Experimental LLM residual on the preserved DeepAries allocation policy."""
import numpy as np
from policy import Agent as BaselineAgent, SYMBOLS
from startup_allocation import optimize_proximal
from round_llm import adjustment


class Agent(BaselineAgent):
    def __init__(self,strength=.001,trust_l1=None):
        super().__init__();self.strength=float(strength);self.trust_l1=trust_l1
        if self.strength not in (0.,.0005,.001,.002):
            raise ValueError('Strength was not preregistered')
        if trust_l1 not in (None,.025):raise ValueError('Unreviewed active-weight bound')

    def decide(self,o):
        answer=super().decide(o)
        signal=o.get('round_llm_signal',{});data=o.get('round_llm_payload')
        if not data or signal.get('status')!='ok' or self.strength==0:
            return answer
        alpha=adjustment(signal,data,self.strength)
        if not np.any(alpha):
            return dict(answer,detail=dict(answer['detail'],round_llm_status='validated_zero_effect',round_llm_adjustment=alpha.tolist()))
        mu=np.asarray(answer['detail']['predicted_returns'])+alpha
        cov=(1-self.cov_blend)*self.original_covariance/20
        if self.cov_blend:cov=cov+self.cov_blend*next(iter(self.cov_cache.values()))
        px=np.asarray(o['known_prices']);q=np.asarray(o['shares']);nav=float(o['cash']+q@px);cur=q*px/nav
        budget=float(answer['detail']['actual_stock_budget_limit']);cap=float(answer['detail']['actual_asset_cap'])
        w,detail=optimize_proximal(mu,cov,cur,float(self.config['risk']),budget,asset_cap=cap)
        if self.trust_l1 is not None:
            anchor=cur if answer['weights'] is None else np.array([answer['weights'][s] for s in SYMBOLS])
            if w is None:w=cur.copy()
            distance=float(abs(w-anchor).sum());scale=min(1.,self.trust_l1/max(distance,1e-30))
            w=anchor+scale*(w-anchor)
            if w.max()>cap+1e-10 or w.min()<-1e-10 or w.sum()>budget+1e-10:return answer
            lo,hi=0.,1.
            for _ in range(60):
                post=(lo+hi)/2
                if post+.001*abs(w*post-cur).sum()>1:hi=post
                else:lo=post
            post=(lo+hi)/2;gross=float(abs(w*post-cur).sum());risk=float(self.config['risk'])
            gain=post*(1+mu@w-.5*risk*w@cov@w)-(1+mu@cur-.5*risk*cur@cov@cur)
            detail.update(net_utility_gain=float(gain),estimated_fee_fraction=.001*gross,estimated_traded_fraction=gross,
                          round_llm_active_l1=float(abs(w-anchor).sum()),round_llm_active_l1_limit=self.trust_l1)
            # Abstention must not turn a bounded deviation into a wholesale
            # cancellation of the baseline trade. Keep the baseline action.
            if gain<=1e-9:return answer
        detail=dict(answer['detail'],**detail,round_llm_status='validated_actual_api',
                    round_llm_adjustment=alpha.tolist(),round_llm_strength=self.strength,
                    round_llm_input_sha256=signal['input_sha256'],predicted_returns=mu.tolist(),
                    allocation_change_is_uncalibrated_LLM_residual=True)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),
                    cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)
