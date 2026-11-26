"""Audit completed learned-policy paths and preserve all development attempts."""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('balanced_experiment',HERE/'experiment.py')
exp=importlib.util.module_from_spec(s);s.loader.exec_module(exp)
torch.set_num_threads(4)
data=exp.old.prepare();checks=[];max_account_error=0.;total_periods=0
for seed in exp.SEEDS:
    original=torch.load(exp.ROOT/'work/deeparies_learned_trading/forecasters'/f'seed_{seed}'/'features.pt',weights_only=True)
    features=exp.extend_features(original,data)
    for mode,_ in exp.MODES:
        path=HERE/'fits'/f'{mode}_seed_{seed}'
        seal=json.loads((path/'seal.json').read_text())
        assert exp.base.sha(path/'checkpoint.pt')==seal['checkpoint_sha256']
        assert exp.base.sha(path/'config.json')==seal['config_sha256']
        checkpoint=torch.load(path/'checkpoint.pt',weights_only=True)
        assert checkpoint['config']['source_sha256']==exp.base.sha(HERE/'experiment.py')
        policy=exp.BalancedTradingPolicy(features.shape[-1]);policy.load_state_dict(checkpoint['state_dict'])
        rows=json.loads((path/'validation_ledger.json').read_text())
        first=exp.old.rollout(policy,features,data,data['val'][:1],False)['rows'][0]
        assert first['policy_trade']==rows[0]['policy_trade']
        assert np.allclose(first['target_stocks'],rows[0]['target_stocks'],atol=1e-10,rtol=0)
        cash=1e6;q=np.zeros(30)
        for j,(i,row) in enumerate(zip(data['val'],rows)):
            px=data['open'][i];newq=np.asarray(row['shares'])
            pre=float(cash+q@px);gross=float(np.abs((newq-q)*px).sum());post=row['cash']+newq@px
            error=max(abs(pre-row['pre_nav']),abs(gross-row['gross']),abs(.001*gross-row['fee']),abs(pre-row['fee']-post))
            max_account_error=max(max_account_error,error);assert error<1e-6
            w=np.asarray(row['target_stocks'])
            assert np.isfinite(w).all() and w.min()>=0 and w.max()<=.3+1e-12 and w.sum()<=1.
            assert 0<=row['trade_probability']<=1
            if row['policy_trade']==0 or not row['source_execution_valid']:
                assert row['cash']==cash and np.array_equal(newq,q) and gross==0 and row['fee']==0
            endpoint=data['session_closes'][data['day_index'][i]] if j==len(rows)-1 else data['open'][i+1]
            assert abs(row['cash']+newq@endpoint-row['end_nav'])<1e-6
            cash,q=row['cash'],newq;total_periods+=1
        checks.append(dict(mode=mode,seed=seed,reloaded_first_action_matches=True,account_path_reconciled=True,
            no_fixed_frequency=True,no_notional_threshold=True,first_trade=next((r['time'] for r in rows if r['gross']>1e-6),None)))

result=json.loads((exp.OUT/'결과.json').read_text())
attempts=[]
for folder in ('DeepAries_거래빈도학습','DeepAries_거래빈도학습_보완','DeepAries_거래빈도학습_현금상태보완','DeepAries_거래빈도학습_기대이익'):
    old=json.loads((exp.ROOT/'outputs'/folder/'결과.json').read_text())
    attempts.append(dict(folder=folder,summary=old['summary']))
result['all_attempts']=attempts
result['selection_note']='All 2024 comparisons are development, not a fresh holdout. A cash-only seed is reported as failure, never silently discarded.'
for summary in result['summary']:
    subset=[r for r in result['records'] if r['mode']==summary['mode']]
    summary['both_seeds_positive_investment']=all(r['average_stock_exposure']>0 for r in subset)
    summary['both_seeds_return_above_fixed_filter']=all(r['cumulative_return']>result['controls'][f"fixed_filter_seed_{r['seed']}"]['cumulative_return'] for r in subset)
    summary['mean_cohort_metric_rank']=float(np.mean([next(x['mean_metric_rank'] for x in r['cohort_ranks'] if x['candidate']==r['candidate']) for r in subset]))
    summary['mean_fixed_filter_cohort_metric_rank']=float(np.mean([next(x['mean_metric_rank'] for x in exp.old.rank_cohort([result['controls'][k] for k in ('cash','equal_buy_hold','LW_RISK25')]+[result['controls'][f"fixed_filter_seed_{r['seed']}"]]) if x['candidate']==f"fixed_filter_seed_{r['seed']}") for r in subset]))
preferred=sorted(result['summary'],key=lambda r:(not r['both_seeds_positive_investment'],r['mean_cohort_metric_rank'],-r['cumulative_return'], -r['source_period_sharpe'],r['source_grid_maximum_drawdown'],r['mean_source_period_turnover']))[0]
result['development_preferred_setting']=preferred
result['promotable_over_fixed_filter']=preferred['both_seeds_positive_investment'] and preferred['both_seeds_return_above_fixed_filter']
result['live_submission_adapter_verified']=False
result['HOLD_execution_note']='Offline HOLD preserves quantities. Competition decision schema has weights only; adapter must document how learned HOLD maps to the authorized no-rebalance behavior before live use.'
exp.base.dump(exp.OUT/'결과.json',result)
verification=dict(pre_fit=json.loads((HERE/'verification.json').read_text()),post_fit=checks,
    checked_account_periods=total_periods,maximum_absolute_account_error=max_account_error,
    checkpoints=4,policy_epochs_each=exp.EPOCHS,source_sha256=exp.base.sha(HERE/'experiment.py'),
    no_manual_weights=True,no_hard_trade_gate=True,API_calls=0,submissions=0,
    exact_competition_replay=False,live_submission_adapter_verified=False)
exp.base.dump(exp.OUT/'검증.json',verification)
exp.base.dump(exp.OUT/'전체_시도.json',attempts)
for source in (HERE/'verify.py',Path(__file__)):
    shutil.copyfile(source,exp.OUT/source.name)
exp.base.dump(exp.OUT/'artifact_seal.json',{str(p.relative_to(exp.OUT)):exp.base.sha(p) for p in sorted(exp.OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
print(json.dumps(dict(verified_periods=total_periods,max_account_error=max_account_error,
    preferred=preferred,summary=result['summary'],records=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in result['records']]),ensure_ascii=False,indent=2))
