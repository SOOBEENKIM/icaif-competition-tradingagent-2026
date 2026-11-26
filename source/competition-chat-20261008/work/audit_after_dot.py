"""Audit the preserved pilot; no policy fits, server calls or submissions."""
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Normal

from common_replay_contract import ReplayContractError, check_execution_quote, check_snapshot, check_target

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT/'work/deeparies_r1_pilot/pilot.py'
spec = importlib.util.spec_from_file_location('preserved_pilot', PILOT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

tests = []
def rejected(name, function):
    try:
        function()
    except ReplayContractError:
        tests.append({'name': name, 'passed': True, 'expected': 'reject'})
    else:
        raise AssertionError(name)

execution='2026-10-08T10:30:00-04:00'
quote={'price': 100., 'event_time':execution,'source_event_time':execution,
       'kind':'minute_open','bar_seconds':60,'source':'test fixture','synthetic':False}
assert check_execution_quote(quote, execution) == 100.
tests.append({'name':'Exact one-minute timestamp accepted', 'passed':True})
rejected('10:00 original renamed 10:30',lambda:check_execution_quote(
    dict(quote,source_event_time='2026-10-08T10:00:00-04:00'),execution))
rejected('Hourly price relabeled as exact mode',lambda:check_execution_quote(dict(quote,bar_seconds=3600),execution))
rejected('Interpolated price',lambda:check_execution_quote(dict(quote,synthetic=True),execution))
rejected('Timestamp without timezone',lambda:check_execution_quote(dict(quote,event_time='2026-10-08T10:30:00'),execution))
snapshot={'decision_time':'2026-10-08T10:24:59-04:00', 'features':[{
    'bar_end':'2026-10-08T10:20:00-04:00','available_at':'2026-10-08T10:20:01-04:00','source':'fixture'}]}
opened='2026-10-08T09:40:00-04:00'
deadline='2026-10-08T10:25:00-04:00'
check_snapshot(snapshot,opened,deadline)
tests.append({'name':'Completed input available before decision accepted','passed':True})
rejected('Decision exactly at exclusive deadline',lambda:check_snapshot(dict(snapshot,decision_time=deadline),opened,deadline))
rejected('Bar not complete at decision',lambda:check_snapshot(dict(snapshot,features=[
    dict(snapshot['features'][0],bar_end='2026-10-08T11:00:00-04:00',available_at='2026-10-08T11:00:01-04:00')]),opened,deadline))
rejected('Previously ended bar published after decision',lambda:check_snapshot(dict(snapshot,features=[
    dict(snapshot['features'][0],available_at='2026-10-08T10:26:00-04:00')]),opened,deadline))
assert check_target(None,pilot.SYMBOLS) is None
assert check_target(dict.fromkeys(pilot.SYMBOLS,0.),pilot.SYMBOLS)==[0.]*30
rejected('Missing stock key',lambda:check_target({'AAPL':.1},pilot.SYMBOLS))
rejected('Stock cap violation',lambda:check_target(dict(dict.fromkeys(pilot.SYMBOLS,0.),AAPL=.31),pilot.SYMBOLS))

# PPO has to evaluate the SAME collected latent action under old/new policies.
torch.manual_seed(20261008)
model=pilot.Policy().eval()
with torch.no_grad():
    mu,sd,value=model(torch.zeros(3,31,20,6))
    latent=Normal(mu,sd).sample()
    old_lp=Normal(mu,sd).log_prob(latent).sum(1)
    same_lp=Normal(mu,sd).log_prob(latent).sum(1)
    ratio=(same_lp-old_lp).exp()
    assert torch.equal(ratio,torch.ones_like(ratio))
    changed_mu=mu+.02
    observed=(Normal(changed_mu,sd).log_prob(latent).sum(1)-old_lp).exp()
    expected=(((latent-mu)**2-(latent-changed_mu)**2)/(2*sd**2)).sum(1).exp()
    assert torch.allclose(observed,expected,rtol=1e-5,atol=1e-5)
tree=ast.parse(PILOT.read_text())
train_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='train')
train_text=ast.get_source_segment(PILOT.read_text(),train_node)
assert 'dist.log_prob(latent[batch])' in train_text
assert 'dist.sample(' not in train_text and '.pi(' not in train_text
tests.append({'name':'Pilot update evaluates stored actions; unchanged-policy ratio exactly one','passed':True})
tests.append({'name':'Changed-policy ratio agrees with independent Normal density formula','passed':True})

px=np.full(30,100.)
w=np.full(30,1/31)
cash,q,gross,fee=pilot.rebalance(1e6,np.zeros(30),px,w)
assert fee>0 and abs(fee-.001*gross)<1e-9
changed=px.copy();changed[0]*=1.2
_,_,drift_gross,drift_fee=pilot.rebalance(cash,q,changed,w)
assert drift_gross>0 and drift_fee>0
_,q0,exit_gross,exit_fee=pilot.rebalance(cash,q,px,np.zeros(30))
assert np.all(q0==0) and exit_gross>0 and exit_fee>0
tests.append({'name':'Initial buy, drift rebalance, and liquidation use actual holdings and both-side fees','passed':True})

raw=pd.read_parquet(pilot.SOURCE,columns=['timestamp_et','trading_date','ticker'])
time=pd.to_datetime(raw.timestamp_et)
day=pd.to_datetime(raw.trading_date)
table=pd.crosstab(day,time.dt.strftime('%H:%M')).reindex(columns=['09:30','10:30','11:30','12:30','13:30','14:30','15:30'],fill_value=0)
availability={k:{'days_with_any_source_bar':int((table[k]>0).sum()),
                 'days_with_30_stock_source_bars':int((table[k]==30).sum())} for k in table.columns}

out=ROOT/'outputs/DeepAries_R1_첫실험'
result={
 'audit':'Reconciliation with Dot findings',
 'upstream_commit':'634f559cf4603eeb2ba7509e31319d076b21c16c',
 'pilot_source_sha256':pilot.sha(PILOT), 'tests':tests,
 'pilot_preserved_without_retraining':True,'new_policy_fits':0,'uploads':0,
 'upstream_ppo_update_reused':False,'upstream_trading_environment_reused':False,
 'original_deeparies_auxiliary_prediction_loss_in_pilot':False,
 'adaptive_interval_learning_in_pilot':False,
 'correct_name':'DeepAries-module-derived, fixed-R1, pure-PPO diagnostic prototype',
 'historical_timestamp_availability':availability,
 'historical_dataset_exact_seven_round_compatible':False,
 'backend_execution_equivalence_verified':False,
 'ledger_target_convention':'Weights target post-fee NAV, solved by bisection; actual backend reconciliation remains pending',
 'decision':'Do not interpret this pilot as paper reproduction or official competition improvement. Fix common replay specification before eight policy fits.'
}
pilot.dump(out/'Dot_조사_반영_검증.json',result)
pilot.dump(ROOT/'work/replay_contract_audit.json',result)
print(json.dumps(result,ensure_ascii=False,indent=2))
