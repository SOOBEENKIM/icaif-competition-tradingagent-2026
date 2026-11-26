"""Post-fit checkpoint, fee, accounting and paired-ablation reconciliation."""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('development_experiment',HERE/'experiment.py')
exp=importlib.util.module_from_spec(spec);spec.loader.exec_module(exp)
torch.set_num_threads(4)
data,train,val=exp.load_data()
checks=[]
maximum_account_error=0.
total_days=0
maximum_reload_action_error=0.
for name,aux,cost in exp.MODES:
    for seed in exp.SEEDS:
        path=HERE/'fits'/f'{name}_seed_{seed}'
        seal=json.loads((path/'seal.json').read_text())
        assert exp.base.sha(path/'checkpoint.pt')==seal['checkpoint_sha256']
        assert exp.base.sha(path/'config.json')==seal['config_sha256']
        assert exp.base.sha(path/'history.json')==seal['history_sha256']
        loaded=torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=True)
        assert loaded['config']['source_sha256']==exp.base.sha(HERE/'experiment.py')
        model=exp.Policy();model.load_state_dict(loaded['state_dict'])
        for gate in exp.GATES:
            rows=json.loads((path/f'gate_{gate:.2f}_daily_ledger.json').read_text())
            one=exp.rollout(model,data,val[:1],False,gate=gate)['rows'][0]
            action_error=float(np.max(np.abs(np.asarray(one['target_stocks'])-np.asarray(rows[0]['target_stocks']))))
            maximum_reload_action_error=max(maximum_reload_action_error,action_error)
            # Batch-size-dependent CPU GEMM rounding can perturb ~1e-8 weights.
            assert action_error<1e-7
            previous_cash=1e6;previous_q=np.zeros(30)
            for j,(i,row) in enumerate(zip(val,rows)):
                prices=data['open'][i]
                shares=np.asarray(row['shares'])
                pre=previous_cash+previous_q@prices
                gross=np.abs((shares-previous_q)*prices).sum()
                post=row['cash']+shares@prices
                error=max(abs(pre-row['pre_nav']),abs(gross-row['gross']),
                          abs(.001*gross-row['fee']),abs(pre-row['fee']-post))
                maximum_account_error=max(maximum_account_error,error)
                assert error<1e-6
                assert row['cash']>=0 and (shares>=0).all()
                w=np.asarray(row['target_stocks'])
                assert w.min()>=0 and w.max()<=.30+1e-12 and w.sum()<=1.
                if row['held_by_gate']:
                    assert np.array_equal(shares,previous_q) and row['cash']==previous_cash
                    assert row['fee']==0 and row['gross']==0
                endpoint=data['close'][i] if j==len(val)-1 else data['open'][i+1]
                assert abs(row['cash']+shares@endpoint-row['end_nav'])<1e-6
                previous_cash,previous_q=row['cash'],shares
                total_days+=1
            checks.append(dict(mode=name,seed=seed,gate=gate,checkpoint_reload_first_action_matches=True,
                account_path_reconciled=True,hold_preserves_quantities=True))

result=json.loads((exp.OUT/'结果.json').read_text())
lookup={(r['mode'],r['seed'],r['gate']):r for r in result['candidates']}
paired=[]
for seed in exp.SEEDS:
    for gate in exp.GATES:
        for baseline,variant in [('state_only','state_aux'),('state_cost','state_aux_cost'),
                                 ('state_only','state_cost'),('state_aux','state_aux_cost')]:
            a,b=lookup[(baseline,seed,gate)],lookup[(variant,seed,gate)]
            paired.append(dict(seed=seed,gate=gate,baseline=baseline,variant=variant,
                return_delta_pp=100*(b['cumulative_return']-a['cumulative_return']),
                daily_sharpe_delta=b['daily_sharpe']-a['daily_sharpe'],
                MDD_delta_pp=100*(b['observed_hourly_maximum_drawdown']-a['observed_hourly_maximum_drawdown']),
                daily_turnover_delta_pp=100*(b['mean_daily_buy_plus_sell_turnover']-a['mean_daily_buy_plus_sell_turnover']),
                proxy_mean_rank_delta=b['proxy_mean_metric_rank']-a['proxy_mean_metric_rank']))
verification=dict(pre_fit=json.loads((HERE/'verification.json').read_text()),
    post_fit_checks=checks,account_days_reconciled=total_days,
    maximum_absolute_account_error=maximum_account_error,
    maximum_reload_first_target_weight_error=maximum_reload_action_error,
    checkpoint_count=8,source_sha256=exp.base.sha(HERE/'experiment.py'),
    official_execution_equivalence_verified=False,submissions=0)
exp.base.dump(exp.OUT/'검증.json',verification)
exp.base.dump(exp.OUT/'변경별_효과.json',paired)
shutil.copyfile(HERE/'verify.py',exp.OUT/'verify.py')
shutil.copyfile(__file__,exp.OUT/'finish_checks.py')
shutil.copyfile(exp.OUT/'结果.json',exp.OUT/'결과.json')
exp.base.dump(exp.OUT/'artifact_seal.json',{str(p.relative_to(exp.OUT)):exp.base.sha(p)
    for p in sorted(exp.OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
print(json.dumps(dict(account_days_reconciled=total_days,maximum_account_error=maximum_account_error,
    checks=len(checks),preferred=result['development_preferred_setting'],controls=result['controls'],
    grouped=result['grouped_summary']),ensure_ascii=False,indent=2))
