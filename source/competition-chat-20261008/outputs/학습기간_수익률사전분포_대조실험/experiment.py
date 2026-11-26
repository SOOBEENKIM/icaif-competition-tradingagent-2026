"""Training-only prior ablation: isolate unstable alpha from allocation/cost.
No 2025 test. This is a statistical learned prior, not a DeepAries reproduction.
Same known-price optimization and exact source-grid ledger as previous agents.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OUT=ROOT/'outputs/학습기간_수익률사전분포_대조실험'
s=importlib.util.spec_from_file_location('opt',ROOT/'work/deeparies_cost_aware_optimizer/experiment.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.old.HERE=HERE
RISKS=(1.,3.,6.)


def main():
    m.torch.set_num_threads(4);data=m.old.prepare();controls=m.old.controls(data)
    idx=data['train_days'];close=data['daily']['close']
    returns=np.log(close[idx]/close[idx-1])
    # Both parameters fitted exclusively on training sessions; 20-day horizon.
    mean=np.expm1(returns.mean(0)*20)
    covariance=LedoitWolf().fit(returns).covariance_*20
    rolling=m.covariances(data);rolling={k:v*4 for k,v in rolling.items()}
    frozen={k:covariance for k in rolling}
    plan=dict(source_sha256=m.base.sha(__file__),risks=list(RISKS),covariance_modes=['frozen_training','causal_rolling'],
        train_first=str(data['daily']['dates'][idx[0]]),train_last=str(data['daily']['dates'][idx[-1]]),
        training_prior='20 * training mean daily log return, converted to simple return; training Ledoit covariance',
        learned_dynamic_alpha=False,purpose='Determine whether learned market alpha or the portfolio/cost module causes unstable outcomes',
        no_daily_trade_constraint=True,no_notional_gate=True,validation='2024 reused development',
        test_2025_executed=False,exact_competition_replay=False,API_calls=0,submissions=0)
    m.base.dump(HERE/'plan.json',plan);m.base.dump(HERE/'prior.json',dict(symbols=m.base.SYMBOLS,mean=mean.tolist(),covariance=covariance.tolist()))
    prediction=np.tile(mean,(len(data['times']),1));records=[];checks=[]
    for mode,covs in [('frozen_training',frozen),('causal_rolling',rolling)]:
        for risk in RISKS:
            rows,seconds=m.replay(prediction,data,covs,risk)
            name=f'{mode}_risk_{risk}'
            r=m.old.summarize(data,rows,name);r.update(covariance_mode=mode,risk_penalty=risk,replay_seconds=seconds)
            r['cohort_ranks']=m.old.rank_cohort([controls[k]['metrics'] for k in ('cash','equal_buy_hold','LW_RISK25')]+[r])
            checks.append(dict(candidate=name,**m.audit(data,rows)))
            m.base.dump(HERE/'ledgers'/f'{name}.json',rows)
            records.append(r);m.base.dump(HERE/'progress.json',records)
            print(json.dumps(r,ensure_ascii=False),flush=True)
    m.base.dump(OUT/'결과.json',dict(plan=plan,records=records,controls={k:v['metrics'] for k,v in controls.items()},
        note='One deterministic estimate, not independent seed evidence; prior-only ablation must be compared with dynamic-alpha versions'))
    m.base.dump(OUT/'검증.json',dict(checks=checks,training_estimates_before_2024=True))
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in records]).to_csv(OUT/'설정별_비교.csv',index=False)
    shutil.copyfile(__file__,OUT/'experiment.py');shutil.copyfile(HERE/'prior.json',OUT/'prior.json')
    m.base.dump(OUT/'artifact_seal.json',{str(p.relative_to(OUT)):m.base.sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_seal.json'})
    print(json.dumps(dict(completed=True)),flush=True)


if __name__=='__main__':main()
