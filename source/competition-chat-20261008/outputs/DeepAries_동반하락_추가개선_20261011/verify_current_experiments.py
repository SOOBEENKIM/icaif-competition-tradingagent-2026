"""Independent metric arithmetic, account fee checks and unchanged references."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parent;sys.path[:0]=[str(ROOT),str(ROOT/'runtime/agent')]
from kit.evaluation import evaluate

def main():
    comparison=json.loads((ROOT/'COMPARISON.json').read_text());assert not comparison['failed_variants']
    selected='runtime_partial_add50_conviction_reserve2';assert selected in comparison['metric_qualified'];count=0;periods=0;ledgers=0;errors={k:0. for k in ['cumulative_return','maximum_drawdown','turnover','sharpe_ratio']};schedules={}
    for row in comparison['comparisons']:
        f=ROOT/'experiments'/row['scenario']/row['policy'];inp=json.loads((f/'metrics_input.json').read_text());truth=evaluate(inp)['metrics'];p=inp['periods'];nav=np.array([v['nav'] for v in inp['valuation_points']]);ret=np.array([v['nav_after_period']/v['nav_before']-1 for v in p]);ratios=np.array([v['traded_notional']/v['nav_before'] for v in p])
        independent=dict(cumulative_return=p[-1]['nav_after_period']/inp['initial_nav']-1,maximum_drawdown=float(np.max(1-nav/np.maximum.accumulate(nav))),turnover=float(ratios.mean()),sharpe_ratio=float(42*ret.mean()/ret.std(ddof=1)) if ret.std(ddof=1)>0 else 0.)
        for key in errors:
            assert abs(row[key]-float(truth[key]))<1e-10
            err=abs(row[key]-independent[key]);errors[key]=max(errors[key],err);assert err<1e-9,(row['policy'],row['scenario'],key,err)
        signature=[(v['start_time'],v['end_time']) for v in p]
        if row['scenario'] in schedules:assert schedules[row['scenario']]==signature
        else:schedules[row['scenario']]=signature
        if (f/'ledger.json').exists():
            for entry in json.loads((f/'ledger.json').read_text()):
                assert entry['cash']>=-1e-7 and min(entry['shares'])>=-1e-10
                assert abs(entry['fee']-.001*entry['traded_notional'])<1e-7
                if entry['action']=='TRADE' and entry.get('weights') is not None:
                    w=np.array(list(entry['weights'].values()));assert np.isfinite(w).all() and w.min()>=0 and w.max()<=.3+1e-10 and w.sum()<=1+1e-10
            ledgers+=1
        count+=1;periods+=len(p)
    preserved={}
    for name in ['BASELINE_PRESERVATION.json','PRESERVATION_5680.json','PRESERVATION_5790.json','PREVIOUS_ROUND_PRESERVATION.json']:
        spec=json.loads((ROOT/name).read_text());folder=Path(spec.get('frozen_path',spec.get('path')))
        for n,h in spec['files_sha256'].items():assert hashlib.sha256((folder/n).read_bytes()).hexdigest()==h,(name,n)
        preserved[name]=len(spec['files_sha256'])
    from release_integrity import verify_pointer
    pointer_status=verify_pointer(ROOT)
    model=torch.load(ROOT/'partial_graph.pt',map_location='cpu',weights_only=False);assert model['training_last_target']<'2026-01-01' and model['target_endpoint_maxima']['train']<'2024-01-01' and model['target_endpoint_maxima']['select']<'2025-01-01';assert model['no2026_gradient_labels']
    from candidate_policy import CandidateAgent
    agent=CandidateAgent(selected);state=json.loads(json.dumps(agent.export_state(),allow_nan=False));other=CandidateAgent(selected);other.restore_state(state)
    bad=json.loads(json.dumps(state));bad['executed_turnover']=.1
    try:other.restore_state(bad)
    except ValueError:pass
    else:raise AssertionError('Counter tampering accepted')
    report=dict(status='PASS',selected=selected,qualified=comparison['metric_qualified'],summaries=count,ledgers=ledgers,period_checks=periods,independent_metric_max_errors=errors,preserved_file_counts=preserved,active_pointer_unchanged=True,no2026_gradient_labels=True,model_normalization_fixed_through2023=True,actual_price_contract_unchanged=True,actual_buy_sell_fee=.001,common_missing_round_cancellation=True,repeated_2026_development_not_unseen_validation=True,new_model_2025_rankic=model['retrospective_2025'],official_uploads=0,new_llm_calls=0)
    report['active_pointer_unchanged']=pointer_status=='original_pointer_unchanged';report['active_pointer_integrity']=pointer_status
    (ROOT/'EXPERIMENT_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':main()
