"""Fourth recorded development attempt: expected advantage regression,
asset identities and causal momentum/volatility context. No fixed trading rules.
All prospective returns used by auxiliary objectives are before 2024. No 2025
or 2026 evaluation. Prior failed learned-policy attempts are preserved.
"""
import importlib.util
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical,Normal

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/DeepAries_거래빈도학습_기대이익'
s=importlib.util.spec_from_file_location('first_learned',ROOT/'work/deeparies_learned_trading/experiment.py')
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
old.HERE=HERE
base=old.base
SEEDS=old.SEEDS
MODES=(('expected_gain_net',0.),('expected_gain_downside',.02))
EPOCHS=256
HORIZONS=(1,7,35)


class BalancedTradingPolicy(old.TradingPolicy):
    def __init__(self,feature_dim):
        super().__init__(feature_dim)
        torch.nn.init.zeros_(self.gate[-1].bias)

    def forward(self,features,state):
        local=self.local(torch.cat([features,state],dim=-1))
        mu=self.mu(local).squeeze(-1)
        std=.015+.085*torch.sigmoid(self.sd(local).squeeze(-1))
        proposal=torch.softmax(torch.tanh(mu)/.25,dim=1)
        stock_turn=(proposal[:,:30]-state[:,:30,0]).abs().sum(1)
        # Appended identity/context fields must not shift the original intraday
        # return field used in the global gate/value context.
        global_state=torch.stack([state[:,30,0],state[:,0,2],state[:,0,3],stock_turn*10,
            state[:,:30,0].std(1,unbiased=False)*10,features[:,:30,131].mean(1)],dim=1)
        pooled=torch.cat([local.mean(1),global_state],dim=1)
        return mu,std,self.gate(pooled.detach()),self.value(pooled).squeeze(-1)


def extend_features(features,data):
    """Static identity and price history ending at previous session, no labels."""
    prices=data['daily']['close']
    count=int(data['day_index'].max())+1
    context=np.zeros((count,31,8),dtype='float32')
    logret=np.diff(np.log(prices),axis=0,prepend=np.log(prices[:1]))
    for t in range(1,count):
        for k,h in enumerate((5,20,60)):
            momentum=np.log(prices[t-1]/prices[max(0,t-1-h)])
            context[t,:30,k]=np.clip(momentum,-1,1)
            context[t,:30,k+3]=np.clip(momentum-momentum.mean(),-1,1)
        context[t,:30,6]=np.std(logret[max(0,t-20):t],axis=0)*np.sqrt(20)
        peak=prices[max(0,t-60):t].max(axis=0)
        context[t,:30,7]=prices[t-1]/peak-1
    identity=torch.eye(31)[None].expand(len(features),-1,-1)
    causal=torch.from_numpy(context[data['day_index']])
    return torch.cat([features,identity,causal],dim=-1)


def torch_weights(mu):
    """Differentiable equivalent of the exact tanh/softmax .30 stock cap map."""
    z=torch.tanh(mu)/.25;mass=torch.exp(z-z.max(1,keepdim=True).values)
    free=torch.ones_like(mu,dtype=torch.bool);w=torch.zeros_like(mu)
    remaining=torch.ones(len(mu),dtype=mu.dtype,device=mu.device)
    is_stock=torch.arange(31,device=mu.device)<30
    for _ in range(31):
        active=mass*free
        proposal=remaining[:,None]*active/active.sum(1,keepdim=True)
        hit=free&is_stock[None]&(proposal>.30)
        if not hit.any():
            w=w+proposal;break
        w=w+hit.to(mu.dtype)*.30
        remaining=1-w.sum(1)
        free=free&~hit
    return w[:,:30]


def auxiliary(mu,logits,actual_weights,future_ratios,downside):
    w=torch_weights(mu)
    post=torch.ones(len(w),dtype=w.dtype)
    for _ in range(8):
        post=1-.001*(w*post[:,None]-actual_weights).abs().sum(1)
    nav_trade=post[:,None]*(1+((future_ratios-1)*w[:,None,:]).sum(2))
    nav_hold=1+((future_ratios-1)*actual_weights[:,None,:]).sum(2)
    scale=torch.sqrt(torch.tensor(HORIZONS,dtype=w.dtype))[None]
    u_trade=100*torch.log(nav_trade.clamp(min=.01))/scale
    u_hold=100*torch.log(nav_hold.clamp(min=.01))/scale
    u_trade=u_trade-downside*torch.relu(-u_trade)
    u_hold=u_hold-downside*torch.relu(-u_hold)
    allocation_loss=-u_trade.mean()
    # Outcomes are training targets only. The actor cannot access ratios or
    # current execution-price weights through its inference inputs.
    advantage=(u_trade-u_hold).mean(1).detach()
    gate_target=advantage.clamp(-2,2)
    gate_loss=torch.nn.functional.mse_loss(logits[:,1]-logits[:,0],gate_target)
    return allocation_loss,gate_loss,advantage


def training_targets(data,episode):
    indices=episode['indices'];q=np.zeros(30);current=[]
    for i,row in zip(indices,episode['rows']):
        current.append(q*data['open'][i]/row['pre_nav'])
        q=np.asarray(row['shares'])
    ratios=np.stack([data['open'][indices+h]/data['open'][indices] for h in HORIZONS],axis=1)
    for h in HORIZONS:assert (data['times'][indices+h]<pd.Timestamp('2024-01-01')).all()
    return torch.from_numpy(np.asarray(current,dtype='float32')),torch.from_numpy(ratios.astype('float32'))


def train(features,data,mode,downside,seed):
    torch.manual_seed(seed+200);np.random.seed(seed+200)
    rng=np.random.default_rng(seed+200)
    policy=BalancedTradingPolicy(features.shape[-1]);optimizer=torch.optim.Adam(policy.parameters(),lr=3e-4)
    path=HERE/'fits'/f'{mode}_seed_{seed}';path.mkdir(parents=True,exist_ok=False)
    config=dict(mode=mode,seed=seed,epochs=EPOCHS,downside_penalty=downside,
        source_sha256=base.sha(__file__),parent_source_sha256=base.sha(old.__file__),
        learned_trade_HOLD=True,once_per_day_constraint=False,minimum_notional_rule=False,
        auxiliary_horizons_source_periods=list(HORIZONS),allocation_auxiliary_coefficient=.50,
        factual_gate_auxiliary_coefficient=2.,cash_gate_auxiliary_coefficient=2.,gate_target_units="Expected net utility difference (100 log NAV / sqrt horizon); signed magnitude, not probability of winning",
        gate_objective="Mean squared expected advantage, clipped at +/-2 utility units for training stability",
        gate_PPO=False, allocation_PPO=True,
        feature_extension='31 static identities; previous-close 5/20/60-session momentum and market-relative momentum; 20-session volatility and 60-session drawdown',
        cash_training_augmentation='Each training market state also evaluated from an all-cash account; targets use training-only future prices',
        learning_rate=3e-4,actual_buy_sell_fee_rate=.001,ppo_update_epochs=4,batch_size=128,
        gamma=.995,gae_lambda=.95,ppo_clip=.2,gate_entropy=0.,allocation_entropy=.0001,
        forecaster='Frozen same-seed 24-epoch training-only supervised checkpoint from previous attempt',
        policy='Fresh initialization; conditional allocation PPO with stored latent; separate gate trained by expected counterfactual utility regression',
        action_selection='Learned categorical argmax and allocation mean; no manual overrides',
        target_cutoff='Every auxiliary endpoint <2024-01-01; future returns never inference features',
        selection='Predetermined final 256 epochs; bad attempts retained',
        exact_competition_timestamps=False,submissions=0)
    base.dump(path/'config.json',config);history=[];started=time.time()
    for epoch in range(EPOCHS):
        episodes=[old.rollout(policy,features,data,idx,True,downside) for idx in old.select_episodes(data,rng)]
        collected=[]
        for r in episodes:
            v=r['values'].numpy();a=np.zeros(len(v),dtype='float32');carry=0.
            for t in reversed(range(len(v))):
                delta=r['rewards'][t]+.995*(v[t+1] if t+1<len(v) else 0.)-v[t]
                carry=delta+.995*.95*carry;a[t]=carry
            weights,ratios=training_targets(data,r)
            collected.append((r,a,a+v,weights,ratios))
        indices=np.concatenate([r['indices'] for r,_,_,_,_ in collected]);X=features[indices]
        valid_aux=data['valid'][indices].copy()
        for h in HORIZONS:valid_aux&=data['valid'][indices+h]
        valid_aux=torch.from_numpy(valid_aux)
        states=torch.cat([r['states'] for r,_,_,_,_ in collected]);latent=torch.cat([r['latents'] for r,_,_,_,_ in collected])
        trade=torch.cat([r['trades'] for r,_,_,_,_ in collected]);old_lp=torch.cat([r['old_logp'] for r,_,_,_,_ in collected])
        actual=torch.cat([w for _,_,_,w,_ in collected]);future=torch.cat([f for _,_,_,_,f in collected])
        a=np.concatenate([a for _,a,_,_,_ in collected]);adv=torch.from_numpy((a-a.mean())/(a.std()+1e-8))
        target=torch.from_numpy(np.concatenate([y for _,_,y,_,_ in collected]))
        # Gate has a supervised expected-value objective. Allocation PPO uses
        # stored Gaussian actions, conditional on the collected trade action.
        with torch.no_grad():
            _,_,collection_logits,_=policy(X,states)
            old_allocation_lp=old_lp-Categorical(logits=collection_logits).log_prob(trade)
        losses=[];gate_losses=[];allocation_losses=[];clips=[]
        policy.train()
        for _ in range(4):
            for batch in torch.randperm(len(indices)).split(128):
                mu,std,logits,value=policy(X[batch],states[batch])
                lp=trade[batch].float()*Normal(mu,std).log_prob(latent[batch]).sum(1)
                ratio=(lp-old_allocation_lp[batch]).clamp(-10,10).exp()
                pl=-(trade[batch].float()*torch.minimum(ratio*adv[batch],ratio.clamp(.8,1.2)*adv[batch])).mean()
                vl=torch.nn.functional.smooth_l1_loss(value,target[batch])
                good=valid_aux[batch]
                if good.any():
                    al,gl,_=auxiliary(mu[good],logits[good],actual[batch][good],future[batch][good],downside)
                    cash_state=torch.zeros_like(states[batch][good])
                    cash_state[:,30,0]=1
                    cash_state[:,:,1]=1
                    cash_mu,_,cash_logits,_=policy(X[batch][good],cash_state)
                    cash_al,cash_gl,_=auxiliary(cash_mu,cash_logits,torch.zeros_like(actual[batch][good]),future[batch][good],downside)
                else:
                    al=gl=cash_al=cash_gl=mu.sum()*0
                cat=Categorical(logits=logits)
                ge=cat.entropy().mean();ae=(cat.probs[:,1].detach()*Normal(mu,std).entropy().mean(1)).mean()
                loss=pl+.5*vl+.50*(al+cash_al)/2+2.*gl+2.*cash_gl-.0001*ae
                assert torch.isfinite(loss)
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),.5);optimizer.step()
                losses.append(float(loss.detach()));gate_losses.append(float(gl.detach()));allocation_losses.append(float(al.detach()))
                clips.append(float(((ratio<.8)|(ratio>1.2)).float().mean()))
        rows=[x for r in episodes for x in r['rows']]
        record=dict(mode=mode,seed=seed,epoch=epoch+1,loss=float(np.mean(losses)),gate_loss=float(np.mean(gate_losses)),
            allocation_loss=float(np.mean(allocation_losses)),ppo_clip_fraction=float(np.mean(clips)),
            stochastic_trade_fraction=float(np.mean([r['executed'] for r in rows])),
            stochastic_turnover=float(np.mean([r['gross']/r['pre_nav'] for r in rows])),
            stochastic_episode_return_mean=float(np.mean([r['rows'][-1]['end_nav']/1e6-1 for r in episodes])),
            elapsed_seconds=time.time()-started)
        history.append(record)
        if epoch%8==0 or epoch==EPOCHS-1:
            base.dump(path/'history.json',history);print(json.dumps(record),flush=True)
    torch.save(dict(state_dict=policy.state_dict(),config=config),path/'checkpoint.pt')
    base.dump(path/'seal.json',dict(checkpoint_sha256=base.sha(path/'checkpoint.pt'),config_sha256=base.sha(path/'config.json')))
    return policy,path


def main():
    torch.set_num_threads(4);data=old.prepare();controls=old.controls(data)
    plan=dict(created_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),source_sha256=base.sha(__file__),
        modes=list(MODES),seeds=list(SEEDS),epochs=EPOCHS,policy_fits=4,auxiliary_horizons=list(HORIZONS),
        change='Replace win-probability gate target with expected net utility advantage; detach gate representation and remove gate PPO conflict; allocation still conditional PPO',
        prior_attempts_preserved='All three previous learned-gate designs retained including cash failures',
        no_fixed_frequency=True,no_notional_threshold=True,training_before_2024=True,
        validation='2024 development repeatedly used; no fresh holdout claim',
        comparison='Both seeds against prior fixed-filter candidate on identical observed source grid',
        official_replay=False,API_calls=0,submissions=0)
    if (HERE/'plan.json').exists():assert json.loads((HERE/'plan.json').read_text())['source_sha256']==base.sha(__file__)
    else:base.dump(HERE/'plan.json',plan)
    records=[]
    for seed in SEEDS:
        features=torch.load(ROOT/'work/deeparies_learned_trading/forecasters'/f'seed_{seed}'/'features.pt',weights_only=True)
        features=extend_features(features,data)
        for mode,downside in MODES:
            path=HERE/'fits'/f'{mode}_seed_{seed}'
            if (path/'checkpoint.pt').exists():
                checkpoint=torch.load(path/'checkpoint.pt',weights_only=True);assert checkpoint['config']['source_sha256']==base.sha(__file__)
                policy=BalancedTradingPolicy(features.shape[-1]);policy.load_state_dict(checkpoint['state_dict'])
            else:policy,path=train(features,data,mode,downside,seed)
            r=old.rollout(policy,features,data,data['val'],False)
            metrics=old.summarize(data,r['rows'],f'{mode}_seed_{seed}')
            metrics.update(mode=mode,seed=seed)
            metrics['cohort_ranks']=old.rank_cohort([controls[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')]+[metrics])
            metrics['paired_fixed_filter']=old.rank_cohort([controls[f'fixed_filter_seed_{seed}']['metrics'],metrics])
            base.dump(path/'validation_ledger.json',r['rows']);base.dump(path/'validation_metrics.json',metrics)
            records.append(metrics);base.dump(HERE/'progress.json',records)
            print(json.dumps(dict(evaluation=metrics),ensure_ascii=False),flush=True)
    summary=[]
    for mode,_ in MODES:
        group=[r for r in records if r['mode']==mode]
        fields=['cumulative_return','daily_sharpe','source_period_sharpe','source_grid_maximum_drawdown',
                'mean_daily_turnover','mean_source_period_turnover','average_stock_exposure','mean_trade_rounds_per_day']
        summary.append(dict(mode=mode,seeds=len(group),**{k:float(np.mean([r[k] for r in group])) for k in fields},
            return_range=[min(r['cumulative_return'] for r in group),max(r['cumulative_return'] for r in group)]))
    result=dict(plan=plan,records=records,summary=summary,controls={k:v['metrics'] for k,v in controls.items()},
        learned_frequency=True,fixed_hold_filter=False,original_paper_reproduction=False,
        exact_competition_replay=False,unbiased_holdout=False)
    base.dump(OUT/'결과.json',result);pd.DataFrame(summary).to_csv(OUT/'설정별_비교.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in records]).to_csv(OUT/'seed별_비교.csv',index=False)
    shutil.copyfile(__file__,OUT/'experiment.py')
    for seed in SEEDS:
        for mode,_ in MODES:
            path=HERE/'fits'/f'{mode}_seed_{seed}';dest=OUT/'checkpoints'/path.name;dest.mkdir(parents=True,exist_ok=True)
            for f in ('checkpoint.pt','config.json','seal.json','validation_metrics.json'):shutil.copyfile(path/f,dest/f)
    base.dump(OUT/'artifact_seal.json',{str(p.relative_to(OUT)):base.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True,summary=summary),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
