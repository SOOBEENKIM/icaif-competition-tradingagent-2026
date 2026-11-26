"""DeepAries-derived frozen features + learned returns + cost-aware allocation.

Designed variant, not PPO/DeepAries paper reproduction. Forecast fits use only
2021-2023 labels. All 2024 results are development. Exact source-grid prices,
not competition-minute fills. No hard trading-frequency or notional filters.
"""
import importlib.util
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/DeepAries_비용고려_배분실험'
s=importlib.util.spec_from_file_location('balanced',ROOT/'work/deeparies_learned_balanced/experiment.py')
parent=importlib.util.module_from_spec(s);s.loader.exec_module(parent)
old=parent.old;old.HERE=HERE;base=old.base
SEEDS=old.SEEDS
RISKS=(2.,6.)
ALPHA=10000.
HORIZON=35


def solve(mu,cov,current,risk):
    """Convex mean/variance/L1-cost optimization, followed by exact account fill.

    Input values use latest completed-bar prices only. The planning fee is the
    first-order .001 buy+sell notional estimate; execution ledger uses the exact
    post-fee fixed point. No execution/future prices are optimizer inputs.
    """
    cov=(cov+cov.T)/2
    assert np.linalg.eigvalsh(cov).min()>-1e-10
    # Long-only capped targets. Drifted current holdings can exceed target caps.
    initial=current.copy()
    initial=np.clip(initial,0,.3)
    if initial.sum()>1:initial/=initial.sum()
    x0=np.r_[initial,np.abs(initial-current)]
    # Auxiliary t represent absolute bought+sold value relative to current NAV.
    identity=np.eye(30)
    A=np.block([[identity,identity],[-identity,identity]])
    offset=np.r_[-current,current]
    def objective(x):
        w=x[:30]
        return -mu@w+.5*risk*(w@cov@w)+.001*x[30:].sum()
    def gradient(x):return np.r_[-mu+risk*cov@x[:30],np.full(30,.001)]
    constraints=[dict(type='ineq',fun=lambda x: A@x+offset,jac=lambda x:A),
                 dict(type='ineq',fun=lambda x:1-x[:30].sum(),jac=lambda x:np.r_[-np.ones(30),np.zeros(30)])]
    result=minimize(objective,x0,jac=gradient,method='SLSQP',bounds=[(0,.3)]*30+[(0,1)]*30,
                    constraints=constraints,options=dict(maxiter=120,ftol=1e-10))
    assert result.success,(result.status,result.message)
    w=np.maximum(0,np.minimum(.3,result.x[:30]))
    if w.sum()>1:w/=w.sum()
    # A normalized floating-point vector can still sum to 1+2e-16.
    if w.sum()>1:w[w.argmax()]-=w.sum()-1+1e-15
    proposed=float(mu@w-.5*risk*(w@cov@w)-.001*np.abs(w-current).sum())
    hold=float(mu@current-.5*risk*(current@cov@current))
    # Numerical tolerance is on objective precision, not on trade notional.
    trade=proposed-hold>1e-9
    return w,trade,proposed-hold,int(result.nit)


def covariances(data):
    close=data['daily']['close']
    daily=np.diff(np.log(close),axis=0)
    matrices={}
    for t in np.unique(data['day_index'][data['val']]):
        history=daily[max(0,t-61):t-1]
        assert len(history)>=2
        # 35 observed source periods approximately five regular sessions.
        matrices[t]=LedoitWolf().fit(history).covariance_*5
    return matrices


def fit_forecast(features,data,seed):
    indices=data['train']
    valid=data['valid'][indices]&data['valid'][indices+HORIZON]
    indices=indices[valid]
    assert (data['times'][indices+HORIZON]<pd.Timestamp('2024-01-01')).all()
    x=features[indices,:30].numpy().reshape(-1,features.shape[-1]).astype('float64')
    y=(data['open'][indices+HORIZON]/data['open'][indices]-1).reshape(-1)
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-8]=1
    ridge=Ridge(alpha=ALPHA,solver='cholesky').fit((x-mean)/scale,y)
    allx=features[:,:30].numpy().astype('float64')
    prediction=((allx-mean)/scale)@ridge.coef_+ridge.intercept_
    assert np.isfinite(prediction).all()
    path=HERE/'forecasts'/f'seed_{seed}';path.mkdir(parents=True,exist_ok=False)
    np.savez(path/'forecast.npz',mean=mean,scale=scale,coef=ridge.coef_,intercept=ridge.intercept_)
    config=dict(seed=seed,alpha=ALPHA,target='35 source-period simple return',
        train_examples=len(y),training_latest_endpoint=str(data['times'][indices[-1]+HORIZON]),
        source_sha256=base.sha(__file__),frozen_feature_source_sha256=base.sha(parent.__file__),
        validation_prices_used_for_fit=False,feature_dim=features.shape[-1])
    base.dump(path/'config.json',config)
    return prediction,config


def replay(prediction,data,covs,risk):
    cash=1e6;q=np.zeros(30);rows=[]
    started=time.time()
    for j,i in enumerate(data['val']):
        known=data['known'][i];known_nav=float(cash+q@known)
        current=q*known/known_nav
        w,trade,gain,nit=solve(prediction[i],covs[data['day_index'][i]],current,risk)
        pre=float(cash+q@data['open'][i]);gross=fee=0.
        executed=trade and bool(data['valid'][i])
        if executed:cash,q,gross,fee=base.rebalance(cash,q,data['open'][i],w)
        endpoint=data['session_closes'][data['day_index'][i]] if j==len(data['val'])-1 else data['open'][i+1]
        rows.append(dict(time=str(data['times'][i]),day=str(data['daily']['dates'][data['day_index'][i]]),
            pre_nav=pre,end_nav=float(cash+q@endpoint),period_return=float((cash+q@endpoint)/pre-1),
            gross=gross,fee=fee,cash=cash,shares=q.tolist(),target_stocks=w.tolist(),policy_trade=int(trade),
            executed=executed,source_execution_valid=bool(data['valid'][i]),estimated_net_utility_gain=gain,
            solver_iterations=nit,stock_exposure=float(q@data['open'][i]/(cash+q@data['open'][i]))))
    return rows,time.time()-started


def audit(data,rows):
    cash=1e6;q=np.zeros(30);error=0.
    for j,(i,r) in enumerate(zip(data['val'],rows)):
        px=data['open'][i];newq=np.asarray(r['shares']);w=np.asarray(r['target_stocks'])
        gross=float(np.abs((newq-q)*px).sum());pre=float(cash+q@px)
        error=max(error,abs(pre-r['pre_nav']),abs(gross-r['gross']),abs(.001*gross-r['fee']),abs(pre-r['fee']-r['cash']-newq@px))
        assert np.isfinite(w).all() and w.min()>=0 and w.max()<=.3+1e-12 and w.sum()<=1+1e-12
        if not r['executed']:assert np.array_equal(q,newq) and cash==r['cash'] and gross==0
        cash,q=r['cash'],newq
    assert error<1e-6
    return dict(periods=len(rows),maximum_account_error=error,HOLD_preserves_quantities=True)


def main():
    torch.set_num_threads(4)
    data=old.prepare();controls=old.controls(data);covs=covariances(data)
    plan=dict(source_sha256=base.sha(__file__),seeds=list(SEEDS),risk_penalties=list(RISKS),ridge_alpha=ALPHA,
        selection='All four configurations reported; no best-epoch selection; 2024 is reused development',
        input_cutoff=data['manifest']['complete_bar_rule'],learned_return_horizon=HORIZON,
        optimization='Convex predicted return minus risk and .001 actual buy/sell notional planning cost',
        fixed_daily_frequency=False,fixed_notional_gate=False,original_DeepAries_reproduction=False,
        exact_competition_replay=False,available_at_verified=False,API_calls=0,submissions=0)
    base.dump(HERE/'plan.json',plan);records=[];checks=[]
    for seed in SEEDS:
        f=torch.load(ROOT/'work/deeparies_learned_trading/forecasters'/f'seed_{seed}'/'features.pt',weights_only=True)
        features=parent.extend_features(f,data)
        prediction,config=fit_forecast(features,data,seed)
        for risk in RISKS:
            rows,seconds=replay(prediction,data,covs,risk)
            name=f'cost_optimizer_risk_{risk}_seed_{seed}'
            m=old.summarize(data,rows,name);m.update(seed=seed,risk_penalty=risk,replay_seconds=seconds)
            m['cohort_ranks']=old.rank_cohort([controls[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')]+[m])
            checks.append(dict(candidate=name,**audit(data,rows)))
            base.dump(HERE/'ledgers'/f'{name}.json',rows)
            records.append(m);base.dump(HERE/'progress.json',records)
            print(json.dumps(m,ensure_ascii=False),flush=True)
    summary=[]
    for risk in RISKS:
        group=[r for r in records if r['risk_penalty']==risk]
        keys=('cumulative_return','source_period_sharpe','source_grid_maximum_drawdown','mean_source_period_turnover','mean_daily_turnover','average_stock_exposure','mean_trade_rounds_per_day')
        summary.append(dict(risk_penalty=risk,seeds=2,**{k:float(np.mean([r[k] for r in group])) for k in keys},
            return_range=[min(r['cumulative_return'] for r in group),max(r['cumulative_return'] for r in group)],
            both_invested=all(r['average_stock_exposure']>0 for r in group),
            both_above_fixed_filter=all(r['cumulative_return']>controls[f"fixed_filter_seed_{r['seed']}"]['metrics']['cumulative_return'] for r in group),
            mean_metric_rank=float(np.mean([next(x['mean_metric_rank'] for x in r['cohort_ranks'] if x['candidate']==r['candidate']) for r in group]))))
    base.dump(OUT/'결과.json',dict(plan=plan,records=records,summary=summary,controls={k:v['metrics'] for k,v in controls.items()},
        original_paper_reproduction=False,live_submission_adapter_verified=False,unbiased_holdout=False))
    base.dump(OUT/'검증.json',dict(checks=checks,training_labels_before_2024=True,API_calls=0,submissions=0))
    pd.DataFrame(summary).to_csv(OUT/'설정별_비교.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in records]).to_csv(OUT/'seed별_비교.csv',index=False)
    shutil.copyfile(__file__,OUT/'experiment.py');shutil.copytree(HERE/'forecasts',OUT/'forecasts',dirs_exist_ok=True)
    base.dump(OUT/'artifact_seal.json',{str(p.relative_to(OUT)):base.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True,summary=summary),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
