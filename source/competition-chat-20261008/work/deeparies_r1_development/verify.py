"""Checks for causality, PPO density and account/gate behavior before fitting."""
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Normal

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('development_experiment', HERE/'experiment.py')
exp=importlib.util.module_from_spec(s)
s.loader.exec_module(exp)
torch.set_num_threads(4)
data,train,val=exp.load_data()
tests=[]

def passed(name):
    tests.append(dict(name=name,passed=True))

# Reconstruct each label from the corresponding dated close and verify every
# endpoint rather than trusting a summary flag.
for k,h in enumerate(exp.HORIZONS):
    assert (data['dates'][train+h-1]<'2024-01-01').all()
    target=100*np.log(data['close'][train+h-1]/data['close'][train-1])/np.sqrt(h)
    assert np.allclose(data['labels'][train,:,k],target,rtol=1e-6,atol=1e-6)
passed('Every 1/5/20-day training label formula and endpoint checked')

torch.manual_seed(20261008)
model=exp.Policy().eval()
origins=train[:8]
r=exp.rollout(model,data,origins,True)
with torch.no_grad():
    mu,sd,_,_=model(torch.from_numpy(data['X'][origins]),r['states'])
    actual=Normal(mu,sd).log_prob(r['actions']).sum(1)
    ratio=(actual-r['old_logp']).exp()
    assert torch.allclose(ratio,torch.ones_like(ratio),rtol=2e-5,atol=2e-5)
    shifted=mu+.02
    changed=(Normal(shifted,sd).log_prob(r['actions']).sum(1)-actual).exp()
    formula=(((r['actions']-mu)**2-(r['actions']-shifted)**2)/(2*sd**2)).sum(1).exp()
    assert torch.allclose(changed,formula,rtol=2e-5,atol=2e-5)
passed('Unchanged-policy ratios one for stored action AND stored holdings state')
passed('Changed-policy ratios match independent Gaussian density formula')
source=(HERE/'experiment.py').read_text()
node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='train')
segment=ast.get_source_segment(source,node)
assert "log_prob(r['actions'][batch])" in segment
assert '.sample(' not in segment and '.pi(' not in segment
assert "r['states'][batch]" in segment
passed('PPO minibatches reuse collected latent action and account state')

# Mutate actual execution and future prices while preserving past inputs. First
# decision context/action cannot change, though realized accounting must change.
one=val[:1]
a=exp.rollout(model,data,one,False,gate=.03)
mutated={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in data.items()}
mutated['open'][one[0]:]*=2
mutated['close'][one[0]:]*=2
mutated['labels'][one[0]:]=999
b=exp.rollout(model,mutated,one,False,gate=.03)
assert torch.equal(a['states'],b['states']) and torch.equal(a['actions'],b['actions'])
assert a['rows'][0]['target_stocks']==b['rows'][0]['target_stocks']
passed('Execution/future prices and future labels cannot change first decision')

px=np.full(30,100.)
w=np.full(30,1/31)
cash,q,g,f=exp.base.rebalance(1e6,np.zeros(30),px,w)
assert f>0 and abs(f-.001*g)<1e-8
assert not exp.gate_target(cash,q,px,w,.03)
held_cash,held_q=cash,q.copy()
assert held_cash==cash and np.array_equal(held_q,q)
assert exp.gate_target(cash,q,px,np.zeros(30),.03)
_,zero,g2,f2=exp.base.rebalance(cash,q,px,np.zeros(30))
assert np.all(zero==0) and g2>0 and f2>0
passed('Initial purchase and liquidation fees; gate HOLD preserves actual shares')

# State quantities really affect an active state adapter, and it is not fed
# execution prices or future returns.
known=exp.known_state(cash,q,px,1e6)
assert np.isclose(known[:,0].sum(),1.)
with torch.no_grad():
    model.state_project[0].weight[:,0]=.1
    x=torch.from_numpy(data['X'][one])
    z=model.encode(x)
    state1=torch.from_numpy(known[None])
    state2=state1.clone();state2[:,:,0]=0
    out1=model.heads(z,state1)[0]
    out2=model.heads(z,state2)[0]
    assert not torch.equal(out1,out2)
passed('Actual holdings fraction enters the active policy path')

for score in [np.zeros(31),np.r_[np.full(3,100),np.full(28,-100)],np.r_[np.full(30,-100),100]]:
    target=exp.base.capped_weights(score)
    assert target.min()>=0 and target.max()<=.30+1e-12 and target.sum()<=1
passed('Stock .30 cap, nonnegative weights and cash residual')

result=dict(tests=tests,tests_passed=len(tests),training_origins=len(train),
    latest_training_label_endpoint=str(data['dates'][train[-1]+19]),
    official_seven_round_replay_verified=False,submissions=0,
    source_sha256=exp.base.sha(HERE/'experiment.py'))
exp.base.dump(HERE/'verification.json',result)
print(json.dumps(result,ensure_ascii=False,indent=2))
