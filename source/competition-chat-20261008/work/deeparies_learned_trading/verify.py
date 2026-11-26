"""Pre-fit checks of hierarchical action likelihood, causal inputs and HOLD."""
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical,Normal

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('learned_experiment',HERE/'experiment.py')
exp=importlib.util.module_from_spec(s);s.loader.exec_module(exp)
torch.set_num_threads(4)
data=exp.prepare();tests=[]

def passed(name):tests.append(dict(name=name,passed=True))

assert (data['bar_ends'][data['latest_complete']]<=data['cutoffs']).all()
assert (data['cutoffs']<data['times']).all()
assert str(data['times'][data['train'][-1]+1])<'2024-01-01'
passed('Every selected input bar completed before cutoff and every training reward endpoint before 2024')
assert exp.GRID==('09:30','10:00','11:00','12:00','13:00','14:00','15:00')
passed('Actual source timestamps preserved; not relabeled as competition fills')

torch.manual_seed(20261008)
features=torch.randn(len(data['times']),31,137)*.05
policy=exp.TradingPolicy(features.shape[-1]).eval()
indices=data['train'][:14]
r=exp.rollout(policy,features,data,indices,True)
with torch.no_grad():
    mu,std,logits,value=policy(features[indices],r['states'])
    lp=exp.joint_log_prob(mu,std,logits,r['trades'],r['latents'])
    ratio=(lp-r['old_logp']).exp()
    assert torch.allclose(ratio,torch.ones_like(ratio),rtol=3e-5,atol=3e-5)
    expected=Categorical(logits=logits).log_prob(r['trades'])+r['trades']*Normal(mu,std).log_prob(r['latents']).sum(1)
    assert torch.equal(lp,expected)
    zero=torch.zeros(len(indices),dtype=torch.long)
    hold_a=exp.joint_log_prob(mu,std,logits,zero,r['latents'])
    hold_b=exp.joint_log_prob(mu,std,logits,zero,r['latents']+999)
    assert torch.equal(hold_a,hold_b)
passed('Stored categorical trade and conditional allocation actions give unchanged-policy PPO ratio one')
passed('HOLD probability independent of unused allocation latent')

# Force gate choices for fixtures only, to test action semantics without adding
# a production override or hard rule to the agent.
def gate_fixture(model,trade):
    with torch.no_grad():
        model.gate[-1].weight.zero_()
        model.gate[-1].bias.copy_(torch.tensor([-20.,20.]) if trade else torch.tensor([20.,-20.]))

gate_fixture(policy,False)
held=exp.rollout(policy,features,data,indices,False)
assert all(row['gross']==0 and row['fee']==0 and row['cash']==1e6 and np.all(np.asarray(row['shares'])==0) for row in held['rows'])
passed('Learned HOLD choice preserves initial account and has zero transaction costs')
gate_fixture(policy,True)
traded=exp.rollout(policy,features,data,indices,False)
assert sum(row['executed'] for row in traded['rows'][:7])==7
assert traded['rows'][0]['fee']>0
passed('Policy can choose seven trades in one session: no once-per-day restriction')

maximum_error=0.;cash=1e6;q=np.zeros(30)
for i,row in zip(indices,traded['rows']):
    prices=data['open'][i];new_q=np.asarray(row['shares'])
    pre=cash+q@prices;gross=np.abs((new_q-q)*prices).sum()
    post=row['cash']+new_q@prices
    error=max(abs(pre-row['pre_nav']),abs(gross-row['gross']),abs(.001*gross-row['fee']),abs(pre-row['fee']-post))
    maximum_error=max(maximum_error,error);assert error<1e-6
    cash,q=row['cash'],new_q
passed('Both-side actual-notional fees and self-financing account reconciliation')

one=data['val'][:1]
original=exp.rollout(policy,features,data,one,False)
changed={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in data.items()}
changed['open'][one[0]:]*=3
new=exp.rollout(policy,features,changed,one,False)
assert torch.equal(original['states'],new['states'])
assert torch.equal(original['trades'],new['trades'])
assert torch.equal(original['latents'],new['latents'])
passed('Future execution price cannot enter first trade/HOLD choice or target')

text=(HERE/'experiment.py').read_text()
node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='train_policy')
segment=ast.get_source_segment(text,node)
assert 'joint_log_prob(mu,std,logits,trades[batch],latents[batch])' in segment
assert '.sample(' not in segment
assert 'states[batch]' in segment
passed('PPO updater never resamples and reuses collected account state')

# Older daily controls can be replayed on the source grid without changing their
# annual returns. This does not promote their proxies to official scores.
controls=exp.controls(data)
old=json.loads((exp.ROOT/'outputs/DeepAries_R1_개선실험/결과.json').read_text())
for seed in exp.SEEDS:
    reference=next(x for x in old['candidates'] if x['mode']=='state_aux' and x['gate']==.03 and x['seed']==seed)
    assert abs(controls[f'fixed_filter_seed_{seed}']['metrics']['cumulative_return']-reference['cumulative_return'])<1e-12
passed('Fixed-filter comparator annual returns unchanged on common observed source grid')

result=dict(tests=tests,tests_passed=len(tests),maximum_fixture_account_error=maximum_error,
    source_sha256=exp.base.sha(HERE/'experiment.py'),data_manifest=data['manifest'],
    gate_override_used='Fixtures only; no production gate override',API_calls=0,submissions=0,
    exact_competition_replay=False)
exp.base.dump(HERE/'verification.json',result)
print(json.dumps(result,ensure_ascii=False,indent=2))
