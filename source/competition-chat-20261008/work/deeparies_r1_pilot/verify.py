"""Independent accounting reconciliation and future-mutation input check."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

here=Path(__file__).resolve().parent
pilot=module('audited_pilot',here/'pilot.py')
ledger=module('preserved_reference_ledger','/Users/soobeenkim/Projects/ICAIF2026/experiments/model_comparison_v1_20261003/ledger.py')
rng=np.random.default_rng(20261008)
cash=1e6
q=np.zeros(30)
maximum_error=0.
prices=rng.uniform(30,250,30)
for j in range(20):
    prices*=np.exp(rng.normal(0,.03,30))
    w=pilot.capped_weights(rng.normal(size=31)) if j<19 else np.zeros(30)
    c1,q1,g1,f1=pilot.rebalance(cash,q,prices,w)
    c2,q2,delta,g2,f2=ledger.rebalance(cash,q,prices,w,.001)
    error=max(abs(c1-c2),float(np.max(np.abs(q1-q2))),abs(g1-g2),abs(f1-f2))
    maximum_error=max(maximum_error,error)
    assert error<1e-6
    cash,q=c1,q1

# Disable output in this separate process so verification cannot overwrite an
# ongoing experiment's frozen inputs, manifests or training files.
pilot.dump=lambda *args,**kwargs: None
pilot.np.savez_compressed=lambda *args,**kwargs: None
original_reader=pd.read_parquet
raw=original_reader(pilot.SOURCE)
pilot.pd.read_parquet=lambda *args,**kwargs: raw.copy()
base,train,val=pilot.prepare()
changed=raw.copy()
future=pd.to_datetime(changed.trading_date)>='2024-01-01'
for name in ('open','high','low','close','adj_close'):
    changed.loc[future,name]*=3.
changed.loc[future,'volume']*=10
pilot.pd.read_parquet=lambda *args,**kwargs: changed.copy()
mutated,other_train,other_val=pilot.prepare()
assert np.array_equal(train,other_train)
assert np.array_equal(base['X'][train],mutated['X'][train])
assert np.array_equal(base['open'][train+1],mutated['open'][train+1])
assert np.array_equal(base['X'][val[0]],mutated['X'][val[0]])
assert not np.array_equal(base['X'][val],mutated['X'][val])
result={'ledger_reconciliation_cases':20,'maximum_absolute_difference':maximum_error,
    'future_price_and_volume_mutation':'2024 onward prices x3, volumes x10',
    'training_features_identical':True,'training_return_endpoints_identical':True,
    'first_validation_decision_features_identical':True,'mutation_changed_later_validation_features':True,
    'training_last_return_endpoint':str(base['dates'][train[-1]+1]),
    'official_seven_round_replay_verified':False,'uploads':0}
(here/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
