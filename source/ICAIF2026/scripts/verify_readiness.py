"""Read-only dataset/notebook + synthetic starter-kit contract audit. No backtest."""
import argparse, hashlib, json, os, platform, subprocess, sys, tempfile
from importlib.metadata import distributions
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import nbformat
from nbclient import NotebookClient

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, default=str)+'\n')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True,help='New directory; refuse overwrite')
    args=parser.parse_args(); root=args.root.resolve(); out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    data=root/'data/raw/hourly_market_data_2021_2026.parquet'; kit=root/'vendor/starter-kit'
    protected=[p for d in ('data','vendor','notebooks','docs') for p in (root/d).rglob('*') if p.is_file() and not p.is_relative_to(out)]
    before={str(p.relative_to(root)):digest(p) for p in protected}
    dump(out/'source_hashes_before.json',before)
    original_nb=root/'notebooks/01_inspect_market_data.ipynb'
    nb=nbformat.read(original_nb,as_version=4)
    # Custom kernel spec held in this output only, no user Jupyter config edits.
    kernel_dir=out/'jupyter/kernels/icaif-audit'; kernel_dir.mkdir(parents=True)
    dump(kernel_dir/'kernel.json',{'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'ICAIF audit','language':'python'})
    os.environ['JUPYTER_PATH']=str(out/'jupyter')
    os.environ['IPYTHONDIR']=str(out/'ipython')
    os.environ['JUPYTER_RUNTIME_DIR']=str(out/'jupyter-runtime')
    os.environ['MPLCONFIGDIR']=str(out/'mplconfig')
    client=NotebookClient(nb,timeout=120,kernel_name='icaif-audit',resources={'metadata':{'path':str(root)}},allow_errors=False)
    client.execute(); nbformat.write(nb,out/'01_inspect_market_data.executed.ipynb')
    notebook_errors=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[]) if o.output_type=='error']
    df=pd.read_parquet(data); schema=pq.read_schema(data); ts=df.timestamp_et
    per_time=df.groupby('timestamp_et').ticker.nunique(); prices=['open','high','low','close','adj_close']
    ohlc=((df.low>df[['open','close']].min(axis=1))|(df.high<df[['open','close']].max(axis=1))|(df.high<df.low))
    universe=json.loads((kit/'universe.json').read_text())['sectors']; syms=sorted(s for v in universe.values() for s in v)
    day_ts=df.groupby('trading_date').timestamp_et.nunique()
    sector_map={s:k for k,v in universe.items() for s in v}
    audit={'observed_at_utc':datetime.now(timezone.utc).isoformat(),'rows':len(df),'columns':list(df.columns),'schema':str(schema),'dtypes':{k:str(v) for k,v in df.dtypes.items()},'parquet_schema_metadata':{k.decode():v.decode() for k,v in (schema.metadata or {}).items()},'file_bytes':data.stat().st_size,'parquet_sha256':digest(data),'timestamp_min':str(ts.min()),'timestamp_max':str(ts.max()),'timestamp_timezone_metadata':str(ts.dt.tz),'trading_date_min':str(df.trading_date.min()),'trading_date_max':str(df.trading_date.max()),'trading_days':int(df.trading_date.nunique()),'tickers':sorted(df.ticker.unique()),'kit_universe_matches':syms==sorted(df.ticker.unique()),'sector_groups':sorted(df.sector_group.unique()),'sector_mapping_mismatch_rows':int((df.sector_group!=df.ticker.map(sector_map)).sum()),'timestamp_date_mismatch_rows':int((ts.dt.date!=pd.to_datetime(df.trading_date).dt.date).sum()),'bar_time_labels':{k:int(v) for k,v in ts.dt.strftime('%H:%M').value_counts().sort_index().items()},'unique_timestamps':int(ts.nunique()),'ticker_rows':{k:int(v) for k,v in df.groupby('ticker').size().items()},'nulls_by_column':{k:int(v) for k,v in df.isna().sum().items()},'duplicate_ticker_timestamp_rows':int(df.duplicated(['ticker','timestamp_et']).sum()),'duplicate_full_rows':int(df.duplicated().sum()),'timestamps_missing_some_tickers':int((per_time<30).sum()),'missing_cells_vs_observed_timestamp_ticker_grid':int((30-per_time).sum()),'nonpositive_price_rows':int((df[prices]<=0).any(axis=1).sum()),'nonfinite_price_rows':int((~np.isfinite(df[prices])).any(axis=1).sum()),'ohlc_inconsistent_rows':int(ohlc.sum()),'close_equals_adj_close_rows':int((df.close==df.adj_close).sum()),'adj_close_close_ratio_summary':(df.adj_close/df.close).describe().to_dict(),'negative_volume_rows':int((df.volume<0).sum()),'zero_volume_rows':int((df.volume==0).sum()),'nonfinite_volume_rows':int((~np.isfinite(df.volume)).sum()),'unique_bar_count_per_day_distribution':{str(k):int(v) for k,v in day_ts.value_counts().sort_index().items()},'notebook_code_cells_executed':sum(c.cell_type=='code' for c in nb.cells),'notebook_errors':len(notebook_errors)}
    previous=json.loads((root/'docs/ICAIF2026_data_audit.json').read_text())
    mapping={'null_values':sum(audit['nulls_by_column'].values()),'missing_cells_vs_full_timestamp_ticker_grid':audit['missing_cells_vs_observed_timestamp_ticker_grid']}
    checked={k:(mapping[k] if k in mapping else audit[k])==v for k,v in previous.items() if k in audit or k in mapping}
    # Original ISO formatting differs from str(timestamp); compare actual time values.
    for k in ('timestamp_min','timestamp_max'): checked[k]=pd.Timestamp(audit[k])==pd.Timestamp(previous[k])
    checked['timestamp_timezone_metadata']=previous['timestamp_timezone_metadata'] is None and ts.dt.tz is None
    audit['previous_audit_comparison']=checked
    dump(out/'data_audit.json',audit)
    df.groupby([ts.dt.year.rename('year'),df.ticker]).size().unstack().to_csv(out/'rows_by_year_ticker.csv')
    incomplete=per_time[per_time<30].rename('observed_ticker_count').to_frame()
    incomplete['missing_tickers']=[','.join(sorted(set(syms)-set(df.loc[ts==t,'ticker']))) for t in incomplete.index]
    incomplete.to_csv(out/'incomplete_timestamps.csv')
    unusual=df[ts.dt.strftime('%H:%M').isin(['14:30','15:30'])]
    unusual.groupby(['trading_date','timestamp_et']).agg(rows=('ticker','size'),tickers=('ticker',lambda s:','.join(sorted(s)))).to_csv(out/'unusual_bar_times.csv')
    checks=[]
    clean_env={k:v for k,v in os.environ.items() if k not in ('TEAM_ID','TEAM_TOKEN','CODABENCH_TOKEN','ICAIF_PROFILE')}; clean_env['PYTHONDONTWRITEBYTECODE']='1'
    def run(name,cmd,expected=0):
        p=subprocess.run([sys.executable]+cmd,cwd=kit,env=clean_env,text=True,capture_output=True)
        checks.append({'name':name,'command':[sys.executable]+cmd,'cwd':str(kit),'returncode':p.returncode,'expected_returncode':expected,'passed':p.returncode==expected,'stdout':p.stdout,'stderr':p.stderr})
        return p
    # Keep placeholder credential-bearing decision temporary, never in report or logs.
    with tempfile.TemporaryDirectory(prefix='icaif-kit-') as tmp:
        decision=Path(tmp)/'decision.json'
        cmd=['agents/rule_based_agent.py','--data','examples/synthetic_prices.json','--as-of','2026-10-08T09:00:00-04:00','--phase','validation','--round-id','validation-2026-10-08-r1','--output',str(decision),'--demo']
        run('synthetic decision creation',cmd)
        payload=json.loads(decision.read_text()); w=payload['weights']
        dump(out/'synthetic_decision_structure.json',{'top_level_fields':sorted(payload),'weights_count':len(w),'weights_sum':sum(w.values()),'max_weight':max(w.values()),'positive_weight_tickers':sorted(k for k,v in w.items() if v),'synthetic_only':True,'credentials_removed':True})
        run('decision format and in-window', ['tools/validate_submission.py',str(decision),'--allow-placeholders','--submitted-at','2026-10-08T09:00:00-04:00'])
        run('exclusive deadline rejected',['tools/validate_submission.py',str(decision),'--allow-placeholders','--submitted-at','2026-10-08T09:10:00-04:00'],1)
        run('placeholders rejected by normal validator',['tools/validate_submission.py',str(decision)],1)
        run('output overwrite rejected',cmd,1)
    result=run('synthetic evaluation',['tools/evaluate.py','examples/evaluation.json'])
    dump(out/'synthetic_evaluation.json',json.loads(result.stdout))
    # Input time/availability rejection checks, independent of any market strategy run.
    sys.path.insert(0,str(kit/'agents'))
    import rule_based_agent as agent
    source=json.loads((kit/'examples/synthetic_prices.json').read_text()); cutoff=agent.parse_timestamp('2026-10-08T09:00:00-04:00')
    modified=json.loads(json.dumps(source)); modified['observations']['AAPL'][-1]['available_at']='2026-10-09T00:00:00+00:00'
    weights=agent.momentum_weights(modified,syms,cutoff)
    checks.append({'name':'future available_at excluded','passed':weights['AAPL']==0})
    for name,edit in [('duplicate timestamp',lambda x:x['observations']['AAPL'].append(x['observations']['AAPL'][0].copy())),('naive timestamp',lambda x:x['observations']['AAPL'][0].update(timestamp='2026-10-07T14:30:00'))]:
        x=json.loads(json.dumps(source));edit(x)
        try:agent.momentum_weights(x,syms,cutoff);passed=False
        except ValueError:passed=True
        checks.append({'name':name+' rejected','passed':passed})
    run('automatic CLI import/help only',['tools/auto_submit.py','--help'])
    dump(out/'starter_checks.json',checks)
    dump(out/'environment.json',{'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'machine':platform.machine(),'pandas':pd.__version__,'pyarrow':pa.__version__,'kit_version':json.loads((kit/'competition.json').read_text())['kit_version'],'manifest_claimed_commit':json.loads((root/'manifest.json').read_text())['starter_commit'],'git_metadata_present':(root/'.git').exists() or (kit/'.git').exists(),'code_identity':'source_hashes_before.json pins local kit bytes; manifest commit not independently authenticated','kernel':str(kernel_dir),'checks_all_passed':all(c['passed'] for c in checks)})
    locked=sorted({d.metadata['Name'].lower()+'=='+d.version for d in distributions()})
    (out/'requirements.lock.txt').write_text('\n'.join(locked)+'\n')
    after={str(p.relative_to(root)):digest(p) for p in protected}
    preservation={'data_sha256_before':before[str(data.relative_to(root))],'data_sha256_after':digest(data),'manifest_hash_matches':digest(data)==json.loads((root/'manifest.json').read_text())['parquet_sha256'],'all_protected_bytes_unchanged':before==after,'modified_protected_files':[k for k in before if before[k]!=after[k]],'protected_file_count':len(before)}
    dump(out/'preservation.json',preservation)
    assert before==after and preservation['manifest_hash_matches']
    assert not notebook_errors and all(c['passed'] for c in checks)
    print(json.dumps({'rows':len(df),'days':audit['trading_days'],'notebook_cells':audit['notebook_code_cells_executed'],'checks':len(checks),'all_passed':True,'original_bytes_unchanged':True,'output':str(out)},ensure_ascii=False))
if __name__=='__main__':main()
