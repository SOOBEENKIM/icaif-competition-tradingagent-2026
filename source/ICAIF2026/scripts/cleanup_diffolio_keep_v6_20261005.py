"""User-authorized cleanup: preserve v6 and its runnable dependencies first."""
from pathlib import Path
import json, hashlib, shutil, datetime, os
import pandas as pd

R = Path('/Users/soobeenkim/Projects/ICAIF2026')
E = R / 'experiments'
V6 = E / 'diffolio_risk_attribution_v6_20261005'
V3 = E / 'diffolio_development_v3_20261005'
V4 = E / 'diffolio_bias_v4_20261005'
V5 = E / 'diffolio_risk_v5_20261005'
BUNDLE = R / 'models/diffolio_v6_DIV'
BASE = R / 'benchmarks/preserved_controls_20261005'
AUDIT = R / 'reports/cleanup_keep_v6_20261005'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def inventory(root):
    return {str(p.relative_to(root)): {'bytes':p.stat().st_size,'sha256':sha(p)}
            for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink()}

def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    AUDIT.mkdir(parents=True,exist_ok=True)
    if (AUDIT/'completed.json').exists():
        print('ALREADY_COMPLETE',flush=True);return
    assert not BUNDLE.exists() and not BASE.exists(), 'Inspect partial preservation before retry'
    protected=inventory(V6)
    raw=R/'data/raw/hourly_market_data_2021_2026.parquet'
    raw_before=sha(raw)
    write(AUDIT/'v6_before.json',protected)
    copies=[]
    def preserve(src,dst):
        if src.is_dir():
            for p in sorted(src.rglob('*')):
                if p.is_file():preserve(p,dst/p.relative_to(src))
            return
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,dst)
        hh=sha(src);assert sha(dst)==hh
        copies.append({'source':str(src),'destination':str(dst),'sha256':hh,'bytes':src.stat().st_size})
    for stage in ['development','final']:
        for seed in [20261004,20261005]:
            preserve(V3/'fits'/f'{stage}_{seed}',BUNDLE/'fits'/f'{stage}_{seed}')
            for name in ['head.npz','completed.json']:
                preserve(V4/'mean_heads'/f'{stage}_{seed}'/name,BUNDLE/'mean_heads'/f'{stage}_{seed}'/name)
    for seed in [20261004,20261005]:
        preserve(V4/'calibration'/f'{seed}.json',BUNDLE/'calibration'/f'{seed}.json')
        for year in [2024,2025]:
            preserve(V4/'forecasts'/f'SHRINK_{seed}_{year}',BUNDLE/'forecasts'/f'SHRINK_{seed}_{year}')
    preserve(V3/'labels.npz',BUNDLE/'labels.npz')
    for parent in [V3,V4]:
        for p in parent.glob('*.py'):preserve(p,BUNDLE/'historical_sources'/parent.name/p.name)
    for name in ['freeze.json','input_audit.json']:
        preserve(V3/name,BUNDLE/'training_provenance'/name)
    for name in ['diffolio.py','paper_core.py']:
        preserve(V3/name,BUNDLE/'runtime'/name)
    preserve(V4/'predictor.py',BUNDLE/'runtime/predictor.py')
    (BUNDLE/'runtime/common.py').write_text('from pathlib import Path\nimport hashlib\nH=Path(__file__).resolve().parent.parent\nPARENT=H\ndef sha(p):\n return hashlib.sha256(Path(p).read_bytes()).hexdigest()\n')
    (BUNDLE/'runtime/mean_head.py').write_text('import numpy as np\ndef recenter(samples, log_mean):\n ell=np.log1p(samples)\n out=np.expm1(ell-ell.mean(axis=0)+log_mean)\n assert np.isfinite(out).all() and (out>-1).all()\n return out\n')
    # Retain saved benchmark accounts and their original code, with relocated catalog.
    table=pd.read_csv(V5/'comparison.csv',dtype={'window':str})
    keep={'B0','B1','B2','STOCK_ONLY','EW31_HOLD','EW31_DAILY','TREND1','MATCHED'}
    controls=table[table.candidate.isin(keep)].copy()
    paths={}
    for source in controls.source_dir.unique():
        src=Path(source);dst=BASE/'accounts'/src.name
        preserve(src,dst);paths[source]=str(dst)
    controls['original_source_dir']=controls.source_dir
    controls['source_dir']=controls.source_dir.map(paths)
    controls.to_csv(BASE/'comparison.csv',index=False)
    for p in V5.glob('*.py'):preserve(p,BASE/'historical_sources'/p.name)
    preserve(V5/'evaluation_windows.json',BASE/'evaluation_windows.json')
    for name in ['short_rank_means_fixed12.csv','short_ranks_fixed12.csv']:
        preserve(E/'diffolio_value_audit_v10_20261005'/name,BUNDLE/'selection_evidence'/name)
    write(BUNDLE/'paths.json',{'frozen_v6':str(V6),'quotes':str(V6/'quotes.npz'),'features':str(V6/'features.npz'),'raw_data':str(raw),'fee_ledger':str(E/'model_comparison_v1_20261003/ledger.py'),'preserved_benchmarks':str(BASE),'runtime':str(BUNDLE/'runtime')})
    write(BUNDLE/'preservation_manifest.json',copies)
    assert inventory(V6)==protected and sha(raw)==raw_before
    targets=[E/n for n in ['diffolio_development_v2_20261005','diffolio_development_v3_20261005','diffolio_bias_v4_20261005','diffolio_risk_v5_20261005','diffolio_seed05_diagnosis_v7_20261005','diffolio_walkforward_head_v8_20261005','diffolio_stationary_head_v9_20261005','diffolio_value_audit_v10_20261005']]
    # Original paired study: remove only obsolete Diffolio/ensemble account records.
    targets += [p for p in (E/'research_diffolio_stable_v1_20261005/accounts').iterdir() if p.name.startswith(('D_','E_','OPS_D_','OPS_E_'))]
    targets += [R/'docs'/n for n in ['ICAIF2026_Diffolio_v3_20261005.txt','ICAIF2026_Diffolio_bias_v4_20261005.txt','ICAIF2026_Diffolio_risk_v5_20261005.txt','ICAIF2026_Diffolio_seed05_diagnosis_v7_20261005.txt','ICAIF2026_Diffolio_walkforward_head_v8_20261005.txt','ICAIF2026_Diffolio_stationary_head_v9_20261005.txt','ICAIF2026_Diffolio_value_audit_v10_20261005.txt']]
    targets=[p for p in targets if p.exists()]
    trash=Path('/Users/soobeenkim/.Trash')/('ICAIF2026_old_diffolio_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    trash.mkdir()
    plan=[{'source':str(p),'trash':str(trash/p.relative_to(R)),'inventory':inventory(p) if p.is_dir() else {p.name:{'bytes':p.stat().st_size,'sha256':sha(p)}}} for p in targets]
    write(AUDIT/'move_plan.json',plan)
    moved=[]
    try:
        for entry in plan:
            src,dst=Path(entry['source']),Path(entry['trash']);dst.parent.mkdir(parents=True,exist_ok=True)
            os.rename(src,dst);moved.append(entry)
        assert inventory(V6)==protected and sha(raw)==raw_before
        for c in copies:assert sha(Path(c['destination']))==c['sha256']
    except BaseException:
        for entry in reversed(moved):os.rename(entry['trash'],entry['source'])
        raise
    result={'passed':True,'trash':str(trash),'moved_items':len(plan),'moved_bytes':sum(v['bytes'] for e in plan for v in e['inventory'].values()),'v6_files_unchanged':len(protected),'raw_unchanged':True,'preserved_copies':len(copies),'baseline_accounts':len(paths),'bundle':str(BUNDLE),'baseline_catalog':str(BASE/'comparison.csv'),'historical_v6_scripts_reference_old_paths':'frozen originals intentionally unchanged; use relocated runtime and new verification wrapper'}
    write(AUDIT/'completed.json',result)
    (BUNDLE/'README.md').write_text('# Preserved Diffolio v6 DIV\n\nFrozen v6 results are unchanged. Runtime code, four selected checkpoints, their mean heads, calibration and SHRINK forecasts are preserved here with original hashes. No new Diffolio fit.\n\n`runtime/predictor.py` takes (1,63,30,11) asset and (1,63,8) market arrays. Its `common.py` points to this bundle; only paths changed. `historical_sources` records original source, including old paths; those archived scripts are not the current launcher. See `preservation_manifest.json` for the exact source/destination map.\n\nPrevious revisions are in the system Trash, not permanently erased. Full cash, equal stock weight, equal cash/stock weight, trend, stock-only and matched exposure comparison accounts are in the preserved benchmark catalog.\n')
    print(json.dumps({k:v for k,v in result.items() if k!='historical_v6_scripts_reference_old_paths'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
