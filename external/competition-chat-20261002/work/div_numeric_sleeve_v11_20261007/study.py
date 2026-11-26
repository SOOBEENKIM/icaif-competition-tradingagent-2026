"""Mechanistic follow-up: keep each seed's v6 decisions; separate risk/execution."""
from pathlib import Path
import sys,time,fcntl
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'div_operational_v1_20261007'))
import common,replay
KINDS=('FIXED','SLEEVE')
def check():
    p=common.read(HERE/'plan.json')
    assert time.time()-p['started_epoch']<3600
    for f,h in p['protected'].items():
        s=Path(f).stat();assert [s.st_size,s.st_mtime_ns]==p['stats'][f],f
def reserve(identity):
    check()
    with (HERE/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);p=HERE/'execution.json';v=common.read(p)
        assert identity not in v['started'] and v['accounts']<common.read(HERE/'plan.json')['limits']['accounts']
        v['accounts']+=1;v['started'].append(identity);common.dump(p,v)
def register():
    p=common.read(HERE.parent/'div_rank_alignment_v9_20261007/plan.json')['protected']
    common.dump(HERE/'plan.json',{'started_epoch':time.time(),'limits':{'accounts':150,'fits':0,'neural_calls':0,'llm_calls':0,'uploads':0},
       'variants':KINDS,'hypothesis':'Verified solver iteration-limit HOLDs and non-idempotent weight quantization. Fix numerical fee optimization separately, then reserve 50% of initial cash as a capital sleeve while preserving active-book v6 forecast/decision.',
       'parameters':'FIXED: exact L1 epigraph cost + idempotent 12-decimal validation; original partial25%, binary risk and diversification intact. SLEEVE: same fixed active-book policy with USD500000 initial reserve. Known prior-close book wealth maps active target to total target including decision-price exact fees; actual fills use raw opens and actual cash feeds next decision. Reserve breach triggers explicit proportional risk repair, never silently borrows reserve.',
       'no_global_new_profit_gate':True,'no_parameter_grid':True,'no_new_model_training':True,
       'evaluation':'2024 core first; freeze SLEEVE if rank improves ORIGINAL seed05 and both-seed mean. If eligible, evaluate 2025/2026 same policy and 44 full blocks. Include FIXED ablation. Never select seed from evaluation. All years are repeatedly seen diagnostic data.',
       'sources':['https://web.stanford.edu/~boyd/papers/pdf/stock_bond_gold_portfolios.pdf','https://arxiv.org/html/2605.01176v1'],
       'protected':p,'stats':{f:[Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f in p}})
    common.dump(HERE/'execution.json',{'accounts':0,'fits':0,'new_forecasts':0,'new_llm_calls':0,'uploads':0,'started':[]})
if __name__=='__main__':register()
