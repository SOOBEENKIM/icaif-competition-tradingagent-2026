"""Check stored categorical likelihood, discounted interval rewards and accounts."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('timing',HERE/'experiment.py')
e=importlib.util.module_from_spec(s);s.loader.exec_module(e)
torch.set_num_threads(4)
timer=e.Timer();x=torch.randn(6,138)
logits,_=timer(x);d=Categorical(logits=logits);a=d.sample();lp=d.log_prob(a).detach()
new,_=timer(x);assert torch.allclose((Categorical(logits=new).log_prob(a)-lp).exp(),torch.ones(6))

class DummyAllocation:
    def heads(self,encoded,state):
        return torch.zeros(1,31),torch.ones(1,31),torch.zeros(1),torch.zeros(1,30,3)

class FixedTimer:
    def __call__(self,x):
        logits=torch.full((len(x),5),-100.);logits[:,2]=100.
        return logits,torch.zeros(len(x))

days=np.array(['2023-01-03','2023-01-04'])
prices=np.tile(np.linspace(100,101,15)[:,None],(1,30))
data=dict(known=prices,open=prices,valid=np.ones(15,dtype=bool),
    day_index=np.r_[np.zeros(7,dtype=int),np.ones(8,dtype=int)],
    intraday=np.zeros((15,31,6),dtype='float32'),daily=dict(dates=days),
    times=np.array([f'fixture {i}' for i in range(15)]),session_closes=np.tile([100,101],(30,1)).T)
decisions,rows=e.rollout(FixedTimer(),DummyAllocation(),torch.zeros(2,31,128),data,np.arange(14),True)
expected=sum(e.GAMMA**k*100*np.log(r['end_nav']/r['pre_nav']) for k,r in enumerate(rows))
assert len(decisions)==1 and abs(decisions[0]['reward']-expected)<1e-10
assert rows[0]['fee']>0
assert all(r['gross']==0 and r['fee']==0 and r['shares']==rows[0]['shares'] and r['cash']==rows[0]['cash'] for r in rows[1:])
assert sum(r['policy_trade'] for r in rows)==1

result=dict(stored_action_PPO_ratio_identity=True,discounted_interval_reward_exact=True,
    interval_HOLD_preserves_quantities=True,initial_purchase_fee=True,
    source_sha256=e.base.sha(HERE/'experiment.py'),API_calls=0,submissions=0)
e.base.dump(HERE/'verification_pre.json',result)
print(json.dumps(result))
