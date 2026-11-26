"""Independent projection, differentiable cost and target-cutoff checks."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('counterfactual_experiment',HERE/'experiment.py')
exp=importlib.util.module_from_spec(s);s.loader.exec_module(exp)
torch.set_num_threads(4)
rng=np.random.default_rng(20261008)
scores=rng.normal(size=(100,31))
scores[0,:]=0;scores[1,:]=np.r_[np.full(3,100),np.full(28,-100)]
w=exp.torch_weights(torch.tensor(scores,dtype=torch.float64)).numpy()
expected=np.stack([exp.base.capped_weights(x) for x in scores])
projection_error=float(np.max(np.abs(w-expected)))
assert projection_error<1e-12
maximum_fee_error=0.
for target in w[:20]:
    previous=exp.base.capped_weights(rng.normal(size=31))
    prices=rng.uniform(30,200,30);q=previous*1e6/prices;cash=1e6*(1-previous.sum())
    c,newq,gross,fee=exp.base.rebalance(cash,q,prices,target)
    post=1.
    for _ in range(8):post=1-.001*np.abs(target*post-previous).sum()
    error=abs(post-(c+newq@prices)/1e6)
    maximum_fee_error=max(maximum_fee_error,error);assert error<1e-12

mu=torch.tensor(rng.normal(0,.1,size=(2,31)),dtype=torch.float64,requires_grad=True)
logits=torch.zeros((2,2),dtype=torch.float64)
actual=torch.tensor(np.stack([exp.base.capped_weights(rng.normal(size=31)) for _ in range(2)]),dtype=torch.float64)
future=torch.tensor(np.exp(rng.normal(0,.02,(2,3,30))),dtype=torch.float64)
assert torch.autograd.gradcheck(lambda x:exp.auxiliary(x,logits,actual,future,0.)[0],(mu,),eps=1e-6,atol=1e-4,rtol=1e-3)

data=exp.old.prepare()
torch.manual_seed(20261008)
features=torch.randn(len(data['times']),31,137)*.03
extended=exp.extend_features(features,data)
mutated=dict(data)
mutated['daily']=dict(data['daily'])
mutated['daily']['close']=data['daily']['close'].copy()
future_days=data['daily']['dates']>='2024-01-01'
mutated['daily']['close'][future_days]*=3
changed=exp.extend_features(features,mutated)
assert torch.equal(extended[data['train']],changed[data['train']])
first=data['val'][0]
assert torch.equal(extended[first],changed[first])
assert not torch.equal(extended[data['val']],changed[data['val']])
assert extended.shape[-1]==176
features=extended
policy=exp.BalancedTradingPolicy(features.shape[-1])
indices=data['train'][-20:]
episode=exp.old.rollout(policy,features,data,indices,True)
weights,ratios=exp.training_targets(data,episode)
for h in exp.HORIZONS:assert (data['times'][indices+h]<pd.Timestamp('2024-01-01')).all()
assert torch.isfinite(weights).all() and torch.isfinite(ratios).all()
result=dict(tests_passed=5,projection_cases=100,maximum_projection_error=projection_error,
    independent_exact_fee_cases=20,maximum_normalized_postfee_NAV_error=maximum_fee_error,
    allocation_auxiliary_gradient_check=True,
    latest_auxiliary_price_endpoint=str(data['times'][data['train'][-1]+max(exp.HORIZONS)]),
    source_sha256=exp.base.sha(HERE/'experiment.py'),parent_probability_contract='First learned policy pre-fit checks passed',
    validation_returns_used_for_training=False,API_calls=0,submissions=0)
# A lower-than-half winning frequency can have positive expected utility.
# Check that the gate follows payoff magnitude, rather than binary win counts.
fixture_mu=torch.zeros((1,31),requires_grad=True)
fixture_logits=torch.zeros((1,2),requires_grad=True)
fixture_future=torch.tensor([[[.999]*30,[.999]*30,[1.04]*30]])
_,gate_loss,advantage=exp.auxiliary(fixture_mu,fixture_logits,torch.zeros((1,30)),fixture_future,0.)
assert advantage.item()>0
assert torch.autograd.grad(gate_loss,fixture_logits)[0][0,1]<0
policy=exp.BalancedTradingPolicy(176)
f=torch.randn(2,31,176);st=torch.zeros(2,31,4);st[:,30,0]=1;st[:,:,1]=1
_,_,l,_=policy(f,st)
(l[:,1]-l[:,0]).sum().backward()
assert all(p.grad is None or torch.count_nonzero(p.grad)==0 for p in policy.local.parameters())
result['expected_payoff_magnitude_fixture_passed']=True
result['gate_loss_does_not_move_actor_representation']=True
result['tests_passed']=7
result['future_price_mutation_feature_extension_causality']=True
exp.base.dump(HERE/'verification.json',result)
print(json.dumps(result,ensure_ascii=False,indent=2))
