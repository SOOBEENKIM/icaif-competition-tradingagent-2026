"""Predeclared 8-config forecast shrinkage / risk comparison, all reported.
DeepAries feature-derived cost-aware agent variant, not paper reproduction.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/DeepAries_비용고려_안정화실험'
s=importlib.util.spec_from_file_location('optimizer',ROOT/'work/deeparies_cost_aware_optimizer/experiment.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
ALPHAS=(100000.,1000000.)
RISKS=(6.,20.)


def main():
    torch.set_num_threads(4);m.old.HERE=HERE
    data=m.old.prepare();covs=m.covariances(data);controls=m.old.controls(data)
    plan=dict(source_sha256=m.base.sha(__file__),parent_sha256=m.base.sha(m.__file__),
        alphas=list(ALPHAS),risk_penalties=list(RISKS),seeds=list(m.SEEDS),policy_evaluations=8,
        motivation='Prior forecast-based agent traded too much and had seed-dependent returns; stronger forecast regularization and risk penalties',
        selection='All eight settings reported; labels before 2024; 2024 is reused development',
        exact_competition_replay=False,live_submission_adapter_verified=False,API_calls=0,submissions=0)
    m.base.dump(HERE/'plan.json',plan);records=[];checks=[]
    for alpha in ALPHAS:
        m.ALPHA=alpha;m.HERE=HERE/f'alpha_{alpha}'
        for seed in m.SEEDS:
            f=torch.load(ROOT/'work/deeparies_learned_trading/forecasters'/f'seed_{seed}'/'features.pt',weights_only=True)
            features=m.parent.extend_features(f,data)
            prediction,config=m.fit_forecast(features,data,seed)
            for risk in RISKS:
                rows,seconds=m.replay(prediction,data,covs,risk)
                name=f'alpha_{alpha}_risk_{risk}_seed_{seed}'
                metric=m.old.summarize(data,rows,name);metric.update(seed=seed,alpha=alpha,risk_penalty=risk,replay_seconds=seconds)
                metric['cohort_ranks']=m.old.rank_cohort([controls[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')]+[metric])
                checks.append(dict(candidate=name,**m.audit(data,rows)))
                m.base.dump(HERE/'ledgers'/f'{name}.json',rows)
                records.append(metric);m.base.dump(HERE/'progress.json',records)
                print(json.dumps(metric,ensure_ascii=False),flush=True)
    summary=[]
    for alpha in ALPHAS:
        for risk in RISKS:
            group=[r for r in records if r['alpha']==alpha and r['risk_penalty']==risk]
            keys=('cumulative_return','source_period_sharpe','source_grid_maximum_drawdown','mean_source_period_turnover','mean_daily_turnover','average_stock_exposure','mean_trade_rounds_per_day')
            summary.append(dict(alpha=alpha,risk_penalty=risk,seeds=2,**{k:float(np.mean([r[k] for r in group])) for k in keys},
                return_range=[min(r['cumulative_return'] for r in group),max(r['cumulative_return'] for r in group)],
                both_invested=all(r['average_stock_exposure']>0 for r in group),
                both_above_fixed_filter=all(r['cumulative_return']>controls[f"fixed_filter_seed_{r['seed']}"]['metrics']['cumulative_return'] for r in group),
                mean_metric_rank=float(np.mean([next(x['mean_metric_rank'] for x in r['cohort_ranks'] if x['candidate']==r['candidate']) for r in group]))))
    preferred=sorted(summary,key=lambda r:(not r['both_invested'],r['mean_metric_rank'],-r['cumulative_return']))[0]
    m.base.dump(OUT/'결과.json',dict(plan=plan,records=records,summary=summary,preferred=preferred,
        controls={k:v['metrics'] for k,v in controls.items()},original_paper_reproduction=False,
        fresh_holdout=False,exact_competition_replay=False,live_submission_adapter_verified=False))
    m.base.dump(OUT/'검증.json',dict(checks=checks,training_labels_before_2024=True,API_calls=0,submissions=0))
    pd.DataFrame(summary).to_csv(OUT/'설정별_비교.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in records]).to_csv(OUT/'seed별_비교.csv',index=False)
    shutil.copyfile(__file__,OUT/'experiment.py');shutil.copyfile(m.__file__,OUT/'optimizer.py')
    for alpha in ALPHAS:shutil.copytree(HERE/f'alpha_{alpha}'/'forecasts',OUT/f'alpha_{alpha}'/'forecasts',dirs_exist_ok=True)
    m.base.dump(OUT/'artifact_seal.json',{str(p.relative_to(OUT)):m.base.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True,summary=summary,preferred=preferred),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
