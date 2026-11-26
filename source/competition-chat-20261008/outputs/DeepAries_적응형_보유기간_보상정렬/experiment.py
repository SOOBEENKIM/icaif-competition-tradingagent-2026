"""Learn holding intervals around the previously trained joint allocation model.
Frozen state_aux allocation model, fresh semi-Markov PPO timing policy.
No daily trading rule / minimum-notional gate. All training before 2024.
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
from torch.distributions import Categorical

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=ROOT/'outputs/DeepAries_적응형_보유기간_보상정렬'
s=importlib.util.spec_from_file_location('observed',ROOT/'work/deeparies_learned_trading/experiment.py')
old=importlib.util.module_from_spec(s);s.loader.exec_module(old);old.HERE=HERE
dev=old.dev;base=old.base
INTERVALS=np.array([1,7,35,70,140])
EPOCHS=1024
GAMMA=.999


class Timer(torch.nn.Module):
    def __init__(self):
        super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(138,64),torch.nn.Tanh(),torch.nn.Linear(64,64),torch.nn.Tanh())
        self.policy=torch.nn.Linear(64,len(INTERVALS));self.value=torch.nn.Linear(64,1)
        torch.nn.init.zeros_(self.policy.bias);torch.nn.init.normal_(self.policy.weight,std=.01)
    def forward(self,x):
        z=self.net(x);return self.policy(z),self.value(z).squeeze(-1)


def inputs(allocation,encoded,data,i,cash,q,peak):
    known=data['known'][i];nav=float(cash+q@known);peak=max(peak,nav)
    st=torch.from_numpy(dev.known_state(cash,q,known,peak)[None])
    with torch.no_grad():mu,_,_,pred=allocation.heads(encoded[data['day_index'][i]:data['day_index'][i]+1],st)
    weights=base.capped_weights(mu[0].numpy())
    estimated_cost=.001*np.abs(weights-q*known/nav).sum()
    summary=encoded[data['day_index'][i]].mean(0)
    context=torch.tensor([cash/nav,1-nav/peak,math.log(nav/1e6),estimated_cost*100,
        float(data['intraday'][i,:30,0].mean()),float(data['intraday'][i,0,4]),float(data['intraday'][i,0,5]),
        *pred[0].mean(0).tolist()],dtype=torch.float32)
    return torch.cat([summary,context]),weights,peak


def rollout(timer,allocation,encoded,data,indices,stochastic):
    cash=1e6;q=np.zeros(30);peak=1e6;rows=[];decisions=[];position=0
    with torch.no_grad():
        while position<len(indices):
            i=indices[position];x,w,peak=inputs(allocation,encoded,data,i,cash,q,peak)
            logits,value=timer(x[None]);dist=Categorical(logits=logits)
            action=dist.sample() if stochastic else logits.argmax(1)
            length=min(int(INTERVALS[int(action[0])]),len(indices)-position)
            start=float(cash+q@data['open'][i]);discounted_reward=0.
            for k in range(length):
                j=position+k;n=indices[j];pre=float(cash+q@data['open'][n]);gross=fee=0.
                executed=k==0 and bool(data['valid'][n])
                if executed:cash,q,gross,fee=base.rebalance(cash,q,data['open'][n],w)
                final=j==len(indices)-1
                endpx=data['session_closes'][data['day_index'][n]] if final and not stochastic else data['open'][n+1]
                end=float(cash+q@endpx)
                discounted_reward+=(GAMMA**k)*100*math.log(end/pre)
                rows.append(dict(time=str(data['times'][n]),day=str(data['daily']['dates'][data['day_index'][n]]),
                    pre_nav=pre,end_nav=end,period_return=end/pre-1,gross=gross,fee=fee,cash=cash,shares=q.tolist(),
                    executed=executed,policy_trade=int(k==0),source_execution_valid=bool(data['valid'][n]),target_stocks=w.tolist(),
                    selected_interval=int(INTERVALS[int(action[0])]),
                    stock_exposure=float(q@data['open'][n]/(cash+q@data['open'][n]))))
            decisions.append(dict(x=x,action=action[0],logp=dist.log_prob(action)[0],value=value[0],
                length=length,reward=discounted_reward))
            position+=length
    return decisions,rows


def train(timer,allocation,encoded,data,seed):
    rng=np.random.default_rng(seed+700);opt=torch.optim.Adam(timer.parameters(),lr=3e-4)
    history=[];started=time.time()
    for epoch in range(EPOCHS):
        episodes=[rollout(timer,allocation,encoded,data,idx,True)[0] for idx in old.select_episodes(data,rng)]
        samples=[]
        for episode in episodes:
            carry=0.
            for j in reversed(range(len(episode))):
                d=episode[j];v=float(d['value']);next_v=float(episode[j+1]['value']) if j+1<len(episode) else 0.
                gamma=GAMMA**d['length'];delta=d['reward']+gamma*next_v-v
                carry=delta+gamma*(.95**d['length'])*carry
                samples.append((d,carry,carry+v))
        X=torch.stack([d['x'] for d,_,_ in samples]);actions=torch.stack([d['action'] for d,_,_ in samples]);lp=torch.stack([d['logp'] for d,_,_ in samples])
        a=torch.tensor([a for _,a,_ in samples]);a=(a-a.mean())/(a.std(unbiased=False)+1e-8)
        y=torch.tensor([y for _,_,y in samples]);losses=[]
        for _ in range(4):
            for batch in torch.randperm(len(samples)).split(128):
                logits,value=timer(X[batch]);dist=Categorical(logits=logits);ratio=(dist.log_prob(actions[batch])-lp[batch]).exp()
                policy_loss=-torch.minimum(ratio*a[batch],ratio.clamp(.8,1.2)*a[batch]).mean()
                loss=policy_loss+.5*torch.nn.functional.smooth_l1_loss(value,y[batch])-.005*dist.entropy().mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(timer.parameters(),.5);opt.step();losses.append(float(loss.detach()))
        record=dict(seed=seed,epoch=epoch+1,decisions=len(samples),loss=float(np.mean(losses)),
            mean_interval=float(np.mean([d['length'] for d,_,_ in samples])),elapsed_seconds=time.time()-started)
        history.append(record)
        if epoch%8==0 or epoch==EPOCHS-1:print(json.dumps(record),flush=True)
    return history


def main():
    torch.set_num_threads(4);data=old.prepare();controls=old.controls(data);records=[]
    plan=dict(source_sha256=base.sha(__file__),seeds=list(old.SEEDS),epochs=EPOCHS,interval_choices=INTERVALS.tolist(),
        temporal_unit='Observed source-grid events, not exact competition rounds',
        prior_attempt='128/512 epoch lumped-reward timing attempts retained; corrected discounted per-period rewards, fresh 1024-epoch fit',
        reward='Sum gamma**k * 100 log(end_NAV/pre_NAV) within the chosen interval; duration discount on bootstrap',
        allocation='Previously trained state_aux joint encoder/allocation checkpoint, frozen; 3% gate removed',
        timing='Fresh semi-Markov PPO categorical holding period; discount and GAE depend on elapsed periods',
        no_daily_trade_constraint=True,no_notional_threshold=True,
        limitations='Finite learned interval menu; trade is attempted on interval expiry; not unrestricted optimal control',
        training='2021-2023 only; no 2024 action/return used for fit',validation='2024 reused development',
        original_paper_reproduction=False,exact_competition_replay=False,API_calls=0,submissions=0)
    base.dump(HERE/'plan.json',plan)
    for seed in old.SEEDS:
        allocation=dev.Policy();path=ROOT/'work/deeparies_r1_development/fits'/f'state_aux_seed_{seed}'/'checkpoint.pt'
        checkpoint=torch.load(path,weights_only=True);allocation.load_state_dict(checkpoint['state_dict']);allocation.eval()
        with torch.no_grad():
            X=data['daily']['X'][:int(data['day_index'].max())+1]
            encoded=torch.cat([allocation.encode(torch.from_numpy(X[j:j+32])) for j in range(0,len(X),32)])
        torch.manual_seed(seed+700);timer=Timer();history=train(timer,allocation,encoded,data,seed)
        decisions,rows=rollout(timer,allocation,encoded,data,data['val'],False)
        metric=old.summarize(data,rows,f'adaptive_interval_seed_{seed}');metric['seed']=seed
        metric['chosen_interval_histogram']={str(h):sum(int(INTERVALS[int(d['action'])])==int(h) for d in decisions) for h in INTERVALS}
        metric['cohort_ranks']=old.rank_cohort([controls[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')]+[metric])
        records.append(metric);base.dump(HERE/'progress.json',records)
        p=HERE/'fits'/f'seed_{seed}';base.dump(p/'history.json',history);base.dump(p/'ledger.json',rows)
        p.mkdir(parents=True,exist_ok=True);torch.save(dict(state_dict=timer.state_dict(),plan=plan,allocation_checkpoint_sha256=base.sha(path)),p/'checkpoint.pt')
        print(json.dumps(metric,ensure_ascii=False),flush=True)
    fields=('cumulative_return','source_period_sharpe','source_grid_maximum_drawdown','mean_source_period_turnover','mean_daily_turnover','average_stock_exposure','mean_trade_rounds_per_day')
    summary={k:float(np.mean([r[k] for r in records])) for k in fields}
    summary['both_above_fixed_filter']=all(r['cumulative_return']>controls[f"fixed_filter_seed_{r['seed']}"]['metrics']['cumulative_return'] for r in records)
    summary['mean_metric_rank']=float(np.mean([next(x['mean_metric_rank'] for x in r['cohort_ranks'] if x['candidate']==r['candidate']) for r in records]))
    base.dump(OUT/'결과.json',dict(plan=plan,records=records,summary=summary,controls={k:v['metrics'] for k,v in controls.items()}))
    shutil.copyfile(__file__,OUT/'experiment.py');shutil.copytree(HERE/'fits',OUT/'fits',dirs_exist_ok=True)
    base.dump(OUT/'artifact_seal.json',{str(p.relative_to(OUT)):base.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True,summary=summary)),flush=True)


if __name__=='__main__':main()
