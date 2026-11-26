"""Agent inference uses only a timestamped observation, never fill/endpoint quotes."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,numpy as np,torch
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
ROOT=Path(__file__).resolve().parent
SYMBOLS='AAPL MSFT NVDA INTC CRM JPM BAC GS V PYPL LLY JNJ UNH PFE TMO AMZN TSLA WMT NKE KO CAT GE BA XOM CVX GOOGL META DIS T NEE'.split()
sys.path.insert(0,str(ROOT/'deeparies_modules'))
from diffolio_policy.risk_policy import risk_target
from diffolio_policy.validation import constrained
from diffolio_policy.exact import VALIDATE as baseline_validate,exact_gop
from diffolio_policy import risk_policy as _rp,original_risk_policy as _orp
_rp.validate=baseline_validate;_orp.validate=baseline_validate;_orp.gop=exact_gop

class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from models.ppo import ADA_PPO
        c=SimpleNamespace(model='iTransformer',seq_len=20,pred_len=1,d_model=64,c_out=1,horizons=[1],output_attention=False,embed='timeF',freq='d',dropout=0.,factor=5,n_heads=4,d_ff=128,e_layers=1,activation='gelu',dec_in=6,use_adappo=True)
        self.core=ADA_PPO('iTransformer',c,'fixed_r1_cash_cap_pilot')
        self.state_project=torch.nn.Sequential(torch.nn.Linear(4,128),torch.nn.Tanh())
        self.forecast_head=torch.nn.Linear(128,3)
    def encode(self,x):
        n=len(x);z=self.core.model(x.reshape(n*31,20,6),None,None,None)
        return self.core.shared_rep(self.core.Temporal(z)).reshape(n,31,128)
    def allocation(self,z,state):
        p=self.core.portfolio_head((z+self.state_project(state)).reshape(len(z)*31,128))
        return self.core.layer_mu(p).reshape(len(z),31)

def cap(scores):
    mass=np.exp(np.tanh(scores)/.25-np.max(np.tanh(scores)/.25));w=np.zeros(31);free=np.ones(31,bool);remaining=1.
    for _ in range(31):
        trial=remaining*mass[free]/mass[free].sum();ix=np.flatnonzero(free);hit=ix[(ix<30)&(trial>.3)]
        if not len(hit):w[free]=trial;break
        w[hit]=.3;remaining-=.3*len(hit);free[hit]=False
    return constrained(w[:30])

def optimize(mu,cov,current,risk,budget=1.):
    cov=(cov+cov.T)/2
    if np.linalg.eigvalsh(cov).min() < -1e-10:raise ValueError('Non-PSD covariance')
    initial=np.clip(current,0,.3)
    if initial.sum()>1:initial/=initial.sum()
    I=np.eye(30);A=np.block([[I,I],[-I,I]]);offset=np.r_[-current,current]
    f=lambda x:float(-mu@x[:30]+.5*risk*(x[:30]@cov@x[:30])+.001*x[30:].sum())
    g=lambda x:np.r_[-mu+risk*cov@x[:30],np.full(30,.001)]
    fit=minimize(f,np.r_[initial,abs(initial-current)],jac=g,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,
        constraints=[dict(type='ineq',fun=lambda x:A@x+offset,jac=lambda x:A),dict(type='ineq',fun=lambda x:budget-x[:30].sum(),jac=lambda x:np.r_[-np.ones(30),np.zeros(30)])],options=dict(maxiter=120,ftol=1e-10))
    if not fit.success:raise RuntimeError('Allocation solver: '+str(fit.message))
    w=constrained(fit.x[:30]);proposed=float(mu@w-.5*risk*(w@cov@w)-.001*abs(w-current).sum());hold=float(mu@current-.5*risk*(current@cov@current))
    gain=proposed-hold
    return w if gain>1e-9 else None,dict(net_utility_gain=gain,solver_iterations=int(fit.nit),HOLD_reason='no_estimated_net_gain' if gain<=1e-9 else None)

def lw_samples(S,history):
    mu=S.mean(0);source=np.cov(S,rowvar=False,ddof=1)
    fit=LedoitWolf(store_precision=False).fit(history);target=fit.covariance_*63/62
    e,v=np.linalg.eigh(source);floor=max(float(e.max())*1e-10,1e-14);inv=(v*(1/np.sqrt(np.maximum(e,floor))))@v.T
    e,v=np.linalg.eigh(target);root=(v*np.sqrt(np.maximum(e,0)))@v.T
    out=(S-mu)@inv@root;return out-out.mean(0)+mu

def reserve_target(S,current,signal,history,nav):
    if not signal['binary_cap']:return np.zeros(30),dict(reason='original_risk_cash')
    active=nav-750000.
    if active<=0:return np.zeros(30),dict(reason='active_capital_exhausted')
    fraction=active/nav;old=current/fraction
    if old.sum()>1+1e-10:return baseline_validate(current*min(1.,fraction/max(current.sum(),1e-15))),dict(reason='reserve_repair')
    calibrated=lw_samples(S,history);w,d=risk_target('DIV',calibrated,old,signal)
    if w is None:return None,d
    eta=1.
    for _ in range(40):eta=1-.001*abs(eta*w-old).sum()
    return baseline_validate(w*(active*eta/(nav-active*(1-eta)))),d

class Agent:
    def __init__(self,name):
        self.name=name;self.peak=1e6;self.cache={};self.first=True
        if name=='diffolio_LW_RISK25':
            from diffolio.runtime.predictor import CorrectedDiffolio
            self.model=CorrectedDiffolio(20261005,stage='final',device='cpu')
        elif name.startswith('deeparies_ppo_'):
            seed=int(name.split('_')[-1]);self.model=Policy();self.model.load_state_dict(torch.load(ROOT/f'ppo_{seed}.pt',map_location='cpu',weights_only=False)['state_dict']);self.model.eval()
        elif name.startswith('deeparies_cost_'):
            seed=int(name.split('_')[-1]);self.model=Policy();self.model.load_state_dict(torch.load(ROOT/f'forecaster_{seed}.pt',map_location='cpu',weights_only=False)['state_dict']);self.model.eval()
            z=np.load(ROOT/f'ridge_{seed}.npz');self.ridge={k:z[k].copy() for k in z.files}
        elif name.startswith('training_prior_risk_'):
            self.risk=float(name.split('_')[3]);self.budget=.95 if name.endswith('budget95') else 1.;p=json.loads((ROOT/'prior.json').read_text());self.mu=np.asarray(p['mean']);self.cov=np.asarray(p['covariance'])
        elif name not in ('cash','equal31_buy_hold'):raise ValueError('Unknown policy')
    @torch.inference_mode()
    def decide(self,obs):
        prices=np.asarray(obs['known_prices'],float);q=np.asarray(obs['shares'],float);cash=float(obs['cash'])
        if prices.shape!=(30,) or q.shape!=(30,) or not np.isfinite(prices).all() or prices.min()<=0 or q.min()<0 or cash<0:raise ValueError('Invalid observation')
        nav=float(cash+q@prices);current=q*prices/nav;self.peak=max(self.peak,nav);day=obs['session_date'];detail={}
        if self.name=='cash':w=None
        elif self.name=='equal31_buy_hold':w=np.full(30,1/31) if self.first else None
        elif self.name=='diffolio_LW_RISK25':
            if obs['round_number']!=1:w=None;detail=dict(reason='preserved_original_R1_policy')
            else:
                prices=np.asarray(obs['diffolio_lastclose']);nav=float(cash+q@prices);current=q*prices/nav
                if day not in self.cache:
                    self.cache[day]=self.model.predict(np.asarray(obs['diffolio_asset'],np.float32)[None],np.asarray(obs['diffolio_macro'],np.float32)[None])
                w,detail=reserve_target(self.cache[day],current,obs['diffolio_signal'],np.asarray(obs['diffolio_asset'])[:,:,0],nav)
        elif self.name.startswith('training_prior'):
            w,detail=optimize(self.mu,self.cov,current,self.risk,self.budget)
        elif self.name.startswith('deeparies_cost_'):
            if day not in self.cache:
                encoded=self.model.encode(torch.from_numpy(np.asarray(obs['deep_X'],np.float32)[None]));forecast=torch.zeros((1,31,3));forecast[:,:30]=self.model.forecast_head(encoded[:,:30]);self.cache[day]=(encoded[0].numpy(),forecast[0].numpy())
            enc,fc=self.cache[day];features=np.column_stack([enc,fc,np.asarray(obs['hourly_intraday']),np.eye(31),np.asarray(obs['daily_context'])])
            ridge=self.ridge;mu=((features[:30]-ridge['mean'])/ridge['scale'])@ridge['coef']+ridge['intercept']
            cov=LedoitWolf().fit(np.asarray(obs['past_log_returns'])).covariance_*5
            w,detail=optimize(mu,cov,current,2.);detail.update(predicted_5day_returns=mu.tolist(),daily_frequency_rule=False,minimum_notional_rule=False)
        else:
            if day not in self.cache:self.cache[day]=self.model.encode(torch.from_numpy(np.asarray(obs['deep_X'],np.float32)[None]))
            state=np.column_stack([np.r_[current,cash/nav],np.full(31,cash/nav),np.full(31,1-nav/self.peak),np.full(31,np.log(nav/1e6))]).astype('float32')
            mu=self.model.allocation(self.cache[day],torch.from_numpy(state[None]))[0].numpy();w=cap(mu)
            detail=dict(reason='PPO_allocation_mean_each_round',daily_frequency_rule=False,minimum_notional_rule=False)
        self.first=False
        if w is not None:w=baseline_validate(w) if self.name=='diffolio_LW_RISK25' else constrained(w)
        return dict(action='HOLD' if w is None else 'TRADE',weights=None if w is None else dict(zip(SYMBOLS,w.tolist())),cash_weight=None if w is None else float(1-w.sum()),known_nav=nav,detail=detail)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--observation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(4);a=Agent(args.policy);obs=json.loads(args.observation.read_text());result=a.decide(obs)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
