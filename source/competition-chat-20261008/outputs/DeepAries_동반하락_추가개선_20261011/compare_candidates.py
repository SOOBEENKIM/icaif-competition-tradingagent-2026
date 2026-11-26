"""Uniform replay and immutable return/drawdown acceptance gates."""
from pathlib import Path
import sys,json,subprocess,csv,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
SCENARIOS=['15_sessions_one_round_cancelled','complete_11_sessions','carried_account_11_sessions','actual_validation_dates_replay']
KEYS=['cumulative_return','sharpe_ratio','maximum_drawdown','turnover']

def main():
    variants=list(json.loads((ROOT/'VARIANT_CONFIGS.json').read_text()));contract=json.loads((ROOT/'EXPERIMENT_CONTRACT.json').read_text());failed={}
    for v in variants:
        for script,scenario in [('evaluate_candidates.py',SCENARIOS[0]),('evaluate_validation.py',SCENARIOS[3])]:
            if (ROOT/'experiments'/scenario/v/'summary.json').exists():continue
            process=subprocess.run([sys.executable,str(ROOT/script),'--variant',v],capture_output=True,text=True)
            if process.returncode:
                failed[v]=dict(script=script,error=process.stderr[-2000:]);print(json.dumps(dict(event='REPLAY_FAILED',variant=v,**failed[v])),flush=True);break
            print(process.stdout,flush=True)
    sys.path.insert(0,str(ROOT/'runtime/agent'));from kit.evaluation import evaluate
    rows=[];qualified=[];primary_qualified=[]
    for v in variants:
        if v in failed:continue
        folder=ROOT/'experiments'/SCENARIOS[0]/v;inp=json.loads((folder/'metrics_input.json').read_text());ledger=json.loads((folder/'ledger.json').read_text())
        periods=[x for x in inp['periods'] if x['start_time'][:10]>='2026-09-23'];start=periods[0]['start_time'];initial=periods[0]['nav_before'];points=[dict(as_of=start,nav=initial)]+[x for x in inp['valuation_points'] if x['as_of']>start]
        carried=dict(periods=periods,valuation_points=points,initial_nav=initial,completed_periods=len(periods),scheduled_periods=len(periods),provisional=False);m=evaluate(carried)
        selected=[x for x in ledger if x['start_time']>=start]
        summary=dict(policy=v,scenario=SCENARIOS[2],**{k:float(val) for k,val in m['metrics'].items()},total_fees=sum(x['fee'] for x in selected),trade_rounds=sum(x['action']=='TRADE' for x in selected),average_stock_exposure=float(np.mean([1-x['cash']/(x['nav_before']-x['fee']) for x in selected])),completed_periods=len(periods),uploads=0)
        f=ROOT/'experiments'/SCENARIOS[2]/v;f.mkdir(parents=True,exist_ok=True);(f/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');(f/'metrics_input.json').write_text(json.dumps(carried,indent=2)+'\n')
    old=ROOT.parent/'DeepAries_LightGBM_앙상블_20261010'
    for v in variants:
        if v in failed:continue
        checks=[]
        for scenario in SCENARIOS:
            d=json.loads((ROOT/'experiments'/scenario/v/'summary.json').read_text());baseline=json.loads((old/'experiments'/scenario/'runtime_baseline/summary.json').read_text());ref=json.loads((old/'experiments'/scenario/'runtime_ensemble05_agent/summary.json').read_text())
            thresholds=baseline.copy()
            if scenario==SCENARIOS[0]:thresholds.update(cumulative_return=contract['primary_return_floor'],sharpe_ratio=contract['primary_sharpe_floor'],maximum_drawdown=contract['maximum_drawdown_ceiling'],turnover=contract['primary_turnover_ceiling'])
            passes={k:(d[k]>=thresholds[k]-1e-10 if k in KEYS[:2] else d[k]<=thresholds[k]+1e-10) for k in KEYS}
            strict={k:(d[k]>=max(baseline[k],ref[k])-1e-10 if k in KEYS[:2] else d[k]<=min(baseline[k],ref[k])+1e-10) for k in KEYS}
            d.update(metric_gates=passes,all_four_non_worsening=all(passes.values()),strict_best_of_both_gates=strict,all_strict_best_of_both=all(strict.values()),delta_to_official_baseline={k:d[k]-baseline[k] for k in KEYS},delta_to_5680_reference={k:d[k]-ref[k] for k in KEYS})
            rows.append(d);checks.append(d)
        if v not in ['runtime_baseline','runtime_reference5680','runtime_tail100_sector0']:
            if checks[0]['all_four_non_worsening']:primary_qualified.append(v)
            if all(x['all_four_non_worsening'] for x in checks):qualified.append(v)
    parity={}
    for current,original in [('runtime_baseline','runtime_baseline'),('runtime_reference5680','runtime_ensemble05_agent')]:
        parity[current]={}
        for s in SCENARIOS:
            a=json.loads((ROOT/'experiments'/s/current/'summary.json').read_text());b=json.loads((old/'experiments'/s/original/'summary.json').read_text());parity[current][s]={k:a[k]-b[k] for k in KEYS}
    assert all(abs(x)<1e-10 for ss in parity.values() for kk in ss.values() for x in kk.values())
    preservation=json.loads((ROOT/'PRESERVATION_5680.json').read_text());p=Path(preservation['path'])
    assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in preservation['files_sha256'].items())
    from release_integrity import verify_pointer
    pointer_status=verify_pointer(ROOT)
    saved=json.loads((ROOT/'PRESERVATION_5790.json').read_text());p=Path(saved['frozen_path'])
    assert all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in saved['files_sha256'].items())
    parity['runtime_tail100_sector0']={}
    for s in SCENARIOS:
        a=json.loads((ROOT/'experiments'/s/'runtime_tail100_sector0/summary.json').read_text());b=json.loads((p/'experiments'/s/'runtime_tail100_sector0/summary.json').read_text())
        parity['runtime_tail100_sector0'][s]={k:a[k]-b[k] for k in KEYS}
        assert all(abs(x)<1e-10 for x in parity['runtime_tail100_sector0'][s].values())
    for d in rows:
        ref=json.loads((p/'experiments'/d['scenario']/'runtime_tail100_sector0/summary.json').read_text())
        d['delta_to_5790_reference']={k:d[k]-ref[k] for k in KEYS}
    result=dict(comparisons=rows,primary_qualified=primary_qualified,metric_qualified=qualified,strict_best_of_both_qualified=[v for v in qualified if all(x['all_strict_best_of_both'] for x in rows if x['policy']==v)],failed_variants=failed,baseline_parity=parity,preserved_sources_unchanged=True,active_pointer_unchanged=True,official_uploads=0,new_llm_calls=0,retrospective_reused_development=True)
    result['active_pointer_unchanged']=pointer_status=='original_pointer_unchanged';result['active_pointer_integrity']=pointer_status
    (ROOT/'COMPARISON.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['scenario','policy']+KEYS+['average_stock_exposure','total_fees','trade_rounds','all_four_non_worsening','all_strict_best_of_both']
    with (ROOT/'COMPARISON.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k not in ['comparisons','baseline_parity']}),flush=True)

if __name__=='__main__':main()
