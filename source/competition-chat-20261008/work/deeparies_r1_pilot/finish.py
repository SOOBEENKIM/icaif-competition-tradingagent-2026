"""Compile first-experiment evidence and an allocation-only diagnostic control."""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pilot',here/'pilot.py')
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
fit=here/'fits/seed_20261008'
seal=json.loads((fit/'seal.json').read_text())
assert pilot.sha(fit/'checkpoint.pt')==seal['checkpoint_sha256']
config=json.loads((fit/'config.json').read_text())
assert pilot.sha(here/'pilot.py')==config['source_pilot_sha256']
with np.load(here/'inputs.npz',allow_pickle=True) as f:
    data={k:f[k].copy() for k in ('X','dates','open','close','valid_open')}
    idx=f['val_idx'].copy()
cash=1e6
q=np.zeros(30)
rows=[]
for j,i in enumerate(idx):
    pre=float(cash+q @ data['open'][i])
    cash,q,gross,fee=pilot.rebalance(cash,q,data['open'][i],np.full(30,1/31))
    ep=data['close'][i] if j==len(idx)-1 else data['open'][i+1]
    end=float(cash+q @ ep)
    rows.append(dict(day=str(data['dates'][i]),pre_nav=pre,end_nav=end,daily_return=end/pre-1,
        cash=cash,shares=q.tolist(),gross=gross,fee=fee,
        stock_exposure=float(q @ data['open'][i]/(cash+q @ data['open'][i]))))
diagnostic=dict(candidate='equal_stocks_and_cash_daily_R1_rebalance_diagnostic',
    **pilot.summaries(rows,pilot.hourly_marks(data,rows)))
comparison=json.loads((fit/'development_comparison.json').read_text())
candidate=next(x for x in comparison if x['candidate']=='DeepAries_derived_R1')
control=next(x for x in comparison if x['candidate']=='equal_stocks_and_cash_buy_hold')
report={
    'experiment':'DeepAries-derived fixed-R1 development pilot',
    'status':'Completed; predictive or competition-ranking improvement NOT established',
    'selection':'One seed, fixed final epoch; implementation correction kept as a separate preserved attempt',
    'configuration':config,
    'data_manifest':json.loads((here/'data_manifest.json').read_text()),
    'independent_verification':json.loads((here/'independent_verification.json').read_text()),
    'development_comparison':comparison,
    'diagnostic_control_not_an_additional_mock_contest_participant':diagnostic,
    'differences':{
        'candidate_minus_buy_hold_return_percentage_points':100*(candidate['cumulative_return']-control['cumulative_return']),
        'candidate_minus_daily_equal_rebalance_return_percentage_points':100*(candidate['cumulative_return']-diagnostic['cumulative_return']),
    },
    'limitations':[
        '2024 is development validation; it has already been used in the existing-model research. It is not a fresh holdout.',
        'Historical hourly bars do not cover all exact official execution/valuation timestamps; reported Sharpe and turnover are DAILY development proxies.',
        'The adaptive interval head is disabled. This isolates the fixed-R1 policy and is not a reproduction of the complete DeepAries paper.',
        'Uses the author ADA_PPO/iTransformer modules with a smaller architecture, explicit cash, cap projection, causal OHLCV features and a replacement PPO/accounting loop.',
        'The [3] reference is the existing seed-20261005 trained checkpoint replay, not a newly retrained competitor.',
        'A single seed and twelve epochs do not establish convergence or robust performance.',
        'HOLD and stale marks on the incomplete 2022-03-08 training session are a disclosed historical-data approximation.',
    ],
    'preserved_attempts':{
        'warmup_input_failure':'Zero optimizer updates, no validation read; nullable-array conversion corrected.',
        'clamped_exploration_v0':'Completed diagnostic preserved; smooth standard-deviation bounds repair zero gradients at the hard cap.',
    },
    'training_history':json.loads((fit/'history.json').read_text()),
    'checkpoint_sha256':seal['checkpoint_sha256'],
    'official_submissions':0,
    'sources':['https://github.com/dmis-lab/DeepAries','https://arxiv.org/abs/2510.14985'],
}
out=here.parents[1]/'outputs/DeepAries_R1_첫실험'
out.mkdir(parents=True,exist_ok=True)
pilot.dump(out/'결과.json',report)
pd.DataFrame(comparison+[diagnostic]).to_csv(out/'개발검증_비교.csv',index=False)
shutil.copy2(fit/'checkpoint.pt',out/'checkpoint.pt')
shutil.copy2(fit/'config.json',out/'config.json')
shutil.copy2(here/'pilot.py',out/'source_snapshot.py')
shutil.copy2(here/'verify.py',out/'verification_snapshot.py')
pilot.dump(out/'seal.json',{p.name:pilot.sha(p) for p in out.iterdir() if p.is_file() and p.name!='seal.json'})
print(json.dumps({'output':str(out),'comparison':comparison,'diagnostic':diagnostic,'differences':report['differences']},ensure_ascii=False,indent=2))
