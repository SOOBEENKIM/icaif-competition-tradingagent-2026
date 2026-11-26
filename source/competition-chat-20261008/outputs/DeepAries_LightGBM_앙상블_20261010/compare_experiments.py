"""Fixed comparisons; never qualify on a favorable subset of metrics/periods."""
import argparse,csv,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
VARIANTS=['runtime_baseline', 'runtime_tree', 'runtime_ensemble05', 'runtime_ensemble10', 'runtime_ensemble25', 'runtime_ensemble05_agent', 'runtime_ensemble10_agent', 'runtime_ensemble25_agent', 'runtime_additive25', 'runtime_additive50', 'runtime_additive100', 'runtime_additive25_agent', 'runtime_additive50_agent', 'runtime_additive100_agent', 'runtime_ensemble05_anchor', 'runtime_ensemble10_anchor', 'runtime_rank_ensemble05', 'runtime_rank_ensemble10', 'runtime_rank_ensemble05_agent', 'runtime_rank_ensemble10_agent', 'runtime_rank_additive50_agent', 'runtime_rank_ensemble05_anchor']
SCENARIOS=['complete_11_sessions','15_sessions_one_round_cancelled','actual_validation_dates_replay','carried_account_11_sessions']
KEYS=['cumulative_return','sharpe_ratio','maximum_drawdown','turnover']


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['pilot','all'],default='all');p.add_argument('--refresh',action='store_true');args=p.parse_args()
    scripts=['evaluate_validation.py'] if args.stage=='pilot' else ['evaluate_candidates.py','evaluate_validation.py']
    runs=[(script,v) for v in VARIANTS for script in scripts]
    for script,v in runs:
        existing=ROOT/'experiments'/('actual_validation_dates_replay' if script=='evaluate_validation.py' else '15_sessions_one_round_cancelled')/v/'summary.json'
        if existing.exists() and '--refresh' not in sys.argv:continue
        process=subprocess.run([sys.executable,str(ROOT/script),'--variant',v],capture_output=True,text=True)
        if process.returncode:print(process.stderr[-1800:]);raise SystemExit('Replay failed: '+v)
        print(process.stdout,flush=True)
    if args.stage=='all':
        sys.path.insert(0,str(ROOT/'runtime/agent'));from kit.evaluation import evaluate
        for v in VARIANTS:
            source=ROOT/'experiments/15_sessions_one_round_cancelled'/v
            original=json.loads((source/'metrics_input.json').read_text())
            periods=[x for x in original['periods'] if x['start_time'][:10]>='2026-09-23']
            start=periods[0]['start_time'];initial=periods[0]['nav_before']
            points=[dict(as_of=start,nav=initial)]+[x for x in original['valuation_points'] if x['as_of']>start]
            inp=dict(periods=periods,valuation_points=points,initial_nav=initial,completed_periods=len(periods),scheduled_periods=len(periods),provisional=False)
            metrics=evaluate(inp)
            ledger=[x for x in json.loads((source/'ledger.json').read_text()) if x['start_time']>=start]
            d=dict(policy=v,scenario='carried_account_11_sessions',**{k:float(x) for k,x in metrics['metrics'].items()},total_fees=sum(x['fee'] for x in ledger),trade_rounds=sum(x['action']=='TRADE' for x in ledger),completed_periods=len(periods),initial_nav=initial,initialization='carry full 15-day account; no cash reset',uploads=0)
            folder=ROOT/'experiments/carried_account_11_sessions'/v;folder.mkdir(parents=True,exist_ok=True)
            (folder/'summary.json').write_text(json.dumps(d,indent=2)+'\n');(folder/'metrics_input.json').write_text(json.dumps(inp,indent=2)+'\n')
    scenarios=['actual_validation_dates_replay'] if args.stage=='pilot' else SCENARIOS
    rows=[];qualified=[]
    for v in VARIANTS:
        checks=[]
        for scenario in scenarios:
            d=json.loads((ROOT/'experiments'/scenario/v/'summary.json').read_text())
            b=json.loads((ROOT/'experiments'/scenario/'runtime_baseline/summary.json').read_text())
            differences={k:d[k]-b[k] for k in KEYS}
            passes={k:(differences[k]>=-1e-10 if k in KEYS[:2] else differences[k]<=1e-10) for k in KEYS}
            d.update(delta_to_baseline=differences,metric_gates=passes,all_four_non_worsening=all(passes.values()))
            rows.append(d);checks.append(d)
        if v!='runtime_baseline' and all(x['all_four_non_worsening'] for x in checks) and any(abs(x['delta_to_baseline'][k])>1e-10 for x in checks for k in KEYS):qualified.append(v)
    actual=[json.loads(p.read_text()) for p in (ROOT/'actual_llm_outputs').glob('*.json')]
    if args.stage=='pilot':actual=[x for x in actual if x.get('round_key','').startswith('validation-')]
    result=dict(stage=args.stage,comparisons=rows,metric_qualified_candidates=qualified,
                actual_successful_LLM_responses=0,
                actual_fallback_responses=sum(x.get('status')!='ok' for x in actual),
                historical_input_receipt_versions_verified=False,eligible_for_official=False,
                primary_return_floor=.0499595103109567,
                limitation='Reused2026 development, adjusted historical labels and reconstructed validation minute feeds cannot certify future outperformance',
                official_uploads=0,baseline_active=True)
    by_mode={}
    for mode in ('price_only','news'):
        subset=[x for x in actual if x.get('round_key','').endswith('_'+mode)]
        active=lambda x:sum(r.get('score',0)!=0 and r.get('confidence',0)>0 and r.get('novelty',0)>0 and r.get('priced_in',1)<1 for r in x.get('assets',[]))
        by_mode[mode]=dict(responses=len(subset),format_accepted=sum(x.get('status')=='ok' for x in subset),
            fallbacks=sum(x.get('status')!='ok' for x in subset),responses_with_active_adjustment=sum(active(x)>0 for x in subset),
            active_asset_opinions=sum(active(x) for x in subset),neutralized_unsupported_assets=sum(len(x.get('rejected_asset_opinions',[])) for x in subset))
    result['LLM_coverage_by_mode']=by_mode
    (ROOT/('COMPARISON_'+args.stage.upper()+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    fields=['scenario','policy']+KEYS+['total_fees','trade_rounds','all_four_non_worsening']
    with (ROOT/('COMPARISON_'+args.stage.upper()+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='comparisons'},ensure_ascii=False),flush=True)
    preservation=json.loads((ROOT/'BASELINE_PRESERVATION.json').read_text());old=Path(preservation['path'])
    parity={}
    if args.stage=='all':
        for scenario in SCENARIOS[:3]:
            original=json.loads((old/'experiments'/scenario/'capped_strong_90_25/summary.json').read_text())
            current=json.loads((ROOT/'experiments'/scenario/'runtime_baseline/summary.json').read_text())
            parity[scenario]={k:current[k]-original[k] for k in KEYS}
        if any(abs(d)>1e-10 for row in parity.values() for d in row.values()):raise ValueError('Baseline accounting replay did not match preserved results')
        (ROOT/'BASELINE_METRIC_PARITY.json').write_text(json.dumps(parity,indent=2)+'\n')
    mismatches=[name for name,digest in preservation['files_sha256'].items() if hashlib.sha256((old/name).read_bytes()).hexdigest()!=digest]
    active=hashlib.sha256((ROOT.parents[1]/'outputs/ACTIVE_CANDIDATE.json').read_bytes()).hexdigest()
    if mismatches or active!=preservation['active_candidate_sha256']:raise ValueError('Preserved baseline or active candidate was changed')
    (ROOT/'BASELINE_HASH_AUDIT.json').write_text(json.dumps(dict(baseline_hash_mismatches=mismatches,active_candidate_unchanged=True),indent=2)+'\n')


if __name__=='__main__':main()
