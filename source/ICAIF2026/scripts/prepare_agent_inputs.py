"""Policy-free panel sorting/flags and fail-closed agent input quality checks.
No time conversion of raw labels, imputation, strategy, training, or submission.
"""
from __future__ import annotations
import argparse, hashlib, json, math, platform, sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from importlib.metadata import distributions

POLICIES = ('bar_completion','timezone','price_convention','availability_revision','session_calendar')

class InputError(ValueError):
    pass

def strict_json(text):
    def pairs(items):
        result={}
        for k,v in items:
            if k in result: raise InputError('DUPLICATE_JSON_KEY')
            result[k]=v
        return result
    def bad(_): raise InputError('NONFINITE_JSON_LITERAL')
    try: return json.loads(text,object_pairs_hook=pairs,parse_constant=bad)
    except (json.JSONDecodeError,RecursionError) as e: raise InputError('INVALID_JSON') from e

def instant(value):
    if not isinstance(value,str): raise InputError('INVALID_TIMESTAMP')
    try:
        d=datetime.fromisoformat(value.replace('Z','+00:00'))
    except (ValueError,OverflowError) as e: raise InputError('INVALID_TIMESTAMP') from e
    if d.tzinfo is None or d.utcoffset() is None: raise InputError('TIMEZONE_REQUIRED')
    return d.astimezone(timezone.utc)

def finite_number(value):
    try: return type(value) in (int,float) and math.isfinite(value)
    except OverflowError: return False

def positive_number(value):
    return finite_number(value) and value>0

def validate_agent_input(payload,symbols,cutoff,policy=None,expected_grid=None,max_age_seconds=None):
    """Stricter preflight than kit: all universe histories, explicit grid/freshness.
    Confirmed policy metadata is a caller declaration, not independent evidence.
    No weights are computed. Rejection returns no usable observations.
    """
    errors=[]; summaries={}; selected={}
    def issue(code,symbol=None): errors.append({'code':code,**({'ticker':symbol} if symbol else {})})
    policy=policy if isinstance(policy,dict) else {}
    for key in POLICIES:
        p=policy.get(key)
        if not isinstance(p,dict) or p.get('confirmed') is not True or not isinstance(p.get('value'),str) or not p['value'].strip() or not isinstance(p.get('evidence'),str) or not p['evidence'].strip():issue('UNCONFIRMED_'+key.upper())
    try: asof=instant(cutoff)
    except InputError as e: return {'status':'BLOCKED','errors':[{'code':str(e)}],'action':'DO_NOT_CALL_AGENT','eligible_observations':None,'by_ticker':{}}
    grid=[]
    if not isinstance(expected_grid,list) or len(expected_grid)<6:issue('EXPECTED_COMPLETED_GRID_REQUIRED')
    else:
        try:
            grid=[instant(t) for t in expected_grid]
            if len(set(grid))!=len(grid) or grid!=sorted(grid) or any(t>asof for t in grid):issue('INVALID_EXPECTED_GRID');grid=[]
        except InputError:issue('INVALID_EXPECTED_GRID');grid=[]
    age_valid=type(max_age_seconds) in (int,float) and math.isfinite(max_age_seconds) and max_age_seconds>=0
    if not age_valid:issue('EXPLICIT_FRESHNESS_THRESHOLD_REQUIRED')
    if not isinstance(payload,dict) or set(payload)!={'observations'} or not isinstance(payload.get('observations'),dict):
        issue('INVALID_INPUT_ENVELOPE');records={}
    else: records=payload['observations']
    if any(not isinstance(s,str) or s not in symbols for s in records):issue('UNKNOWN_SYMBOL')
    for symbol in symbols:
        rows=records.get(symbol)
        if rows is None:issue('MISSING_SYMBOL',symbol);rows=[]
        if not isinstance(rows,list):issue('INVALID_RECORD_LIST',symbol);rows=[]
        seen=set();eligible=[];future=0;malformed=0
        for row in rows:
            if not isinstance(row,dict) or set(row)!={'timestamp','available_at','close'}:
                issue('INVALID_OBSERVATION_FIELDS',symbol);malformed+=1;continue
            try:
                t,a=instant(row['timestamp']),instant(row['available_at'])
            except InputError as e:issue(str(e),symbol);malformed+=1;continue
            if t in seen:issue('DUPLICATE_MARKET_TIMESTAMP',symbol)
            seen.add(t)
            if a<t:issue('AVAILABILITY_BEFORE_COMPLETION',symbol);malformed+=1;continue
            if not positive_number(row['close']):issue('INVALID_CLOSE',symbol);malformed+=1;continue
            if t<=asof and a<=asof: eligible.append((t,a,row['close']))
            else:future+=1
        eligible.sort(key=lambda x:x[0]);recent=eligible[-6:]
        if len(recent)<6:issue('INSUFFICIENT_HISTORY',symbol)
        if grid and [x[0] for x in recent]!=grid[-6:]:issue('EXPECTED_HISTORY_GAP_OR_MISMATCH',symbol)
        age=(asof-recent[-1][0]).total_seconds() if recent else None
        if age_valid and age is not None and age>max_age_seconds:issue('STALE_HISTORY',symbol)
        summaries[symbol]={'supplied_count':len(rows),'eligible_count':len(eligible),'future_or_delayed_excluded':future,'malformed_count':malformed,'latest_completed_time':recent[-1][0].isoformat() if recent else None,'age_seconds':age}
        selected[symbol]=[{'timestamp':t.isoformat(),'available_at':a.isoformat(),'close':c} for t,a,c in recent]
    return {'status':'BLOCKED' if errors else 'READY_FOR_DECLARED_INPUT_CONTRACT','action':'DO_NOT_CALL_AGENT' if errors else 'VALIDATION_ONLY_NO_DECISION_CREATED','errors':errors,'by_ticker':summaries,'eligible_observations':None if errors else {'observations':selected},'policy_evidence_verified_by_program':False,'execution_or_tradability_verified':False}

def validate_weights(weights,symbols):
    """Output contract checker only, never computes or repairs a decision."""
    if not isinstance(weights,dict) or set(weights)!=set(symbols):return ['WEIGHT_UNIVERSE_MISMATCH']
    if any(not finite_number(v) or not 0<=v<=.30 for v in weights.values()):return ['INVALID_WEIGHT']
    if sum((Decimal(str(v)) for v in weights.values()),Decimal(0))>1:return ['TOTAL_WEIGHT_EXCEEDS_ONE']
    return []

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,data): p.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str)+'\n')

def preprocess(root,out):
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    out.mkdir(parents=True,exist_ok=False)
    # Snapshot immutable project sources; do not read credentials or env files.
    files=[p for d in ('data/raw','vendor/starter-kit','notebooks') for p in (root/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [root/'docs/ICAIF2026_review_conclusion_20261002.md',root/'docs/market_structure_review_20261002/market_structure_audit.json',root/'manifest.json']
    before={str(p.relative_to(root)):sha(p) for p in files};dump(out/'source_hashes_before.json',before)
    previous=strict_json((root/'docs/market_structure_review_20261002/market_structure_audit.json').read_text())
    raw=root/'data/raw/hourly_market_data_2021_2026.parquet'
    universe=strict_json((root/'vendor/starter-kit/universe.json').read_text())['sectors'];symbols=sorted(s for v in universe.values() for s in v)
    df=pq.ParquetFile(raw).read(use_threads=False).to_pandas(use_threads=False)
    original_columns=list(df.columns);df['source_row_index']=np.arange(len(df),dtype='int64')
    label=df.timestamp_et.dt.strftime('%H:%M');day=df.trading_date.dt.strftime('%Y-%m-%d')
    early=day.isin(previous['irregular_dates']);core=label.isin(previous['core_labels'])
    df['flag_noncore_observed_label']=~core
    df['flag_known_early_close_date']=early
    df['flag_label_after_known_1300_close']=early & (label>'13:00')
    df['flag_label_at_known_1300_boundary']=early & (label=='13:00')
    df['flag_duplicate_ticker_label']=df.duplicated(['ticker','timestamp_et'],keep=False)
    df['flag_invalid_price']=(~np.isfinite(df[['open','high','low','close','adj_close']])).any(axis=1)|(df[['open','high','low','close','adj_close']]<=0).any(axis=1)
    df['flag_ohlc_order']=((df.low>df[['open','close']].min(axis=1))|(df.high<df[['open','close']].max(axis=1))|(df.high<df.low))
    df['flag_date_mismatch']=df.timestamp_et.dt.date!=df.trading_date.dt.date
    df['flag_sector_mismatch']=df.sector_group!=df.ticker.map({s:g for g,ss in universe.items() for s in ss})
    df['flag_timestamp_policy_unconfirmed']=True;df['flag_adjustment_policy_unconfirmed']=True;df['flag_availability_absent']='available_at' not in original_columns
    sorted_df=df.sort_values(['ticker','timestamp_et','source_row_index'],kind='stable').reset_index(drop=True)
    # Diagnostic file preserves source labels and values, with no localization or shift.
    sorted_df.to_parquet(out/'sorted_flagged_observations.parquet',index=False)
    observed=pd.MultiIndex.from_frame(df[['timestamp_et','ticker']])
    times=sorted(df.timestamp_et.unique());dates=sorted(df.trading_date.unique())
    core_times=[pd.Timestamp(d)+pd.Timedelta(x+':00') for d in dates for x in previous['core_labels']]
    def presence(grid):
        table=grid.to_frame(index=False);table['observed']=grid.isin(observed)
        table['label']=table.timestamp_et.dt.strftime('%H:%M')
        table['known_early_close_date']=table.timestamp_et.dt.strftime('%Y-%m-%d').isin(previous['irregular_dates'])
        table['diagnostic_only_not_expected_trading_calendar']=True
        return table
    obs=presence(pd.MultiIndex.from_product([times,symbols],names=['timestamp_et','ticker']))
    main=presence(pd.MultiIndex.from_product([core_times,symbols],names=['timestamp_et','ticker']))
    obs.to_parquet(out/'observed_time_ticker_presence.parquet',index=False);main.to_parquet(out/'core_label_ticker_presence.parquet',index=False)
    obs.loc[~obs.observed].to_csv(out/'observed_label_absences.csv',index=False)
    main.loc[~main.observed].to_csv(out/'core_label_absences.csv',index=False)
    obs.groupby('ticker').agg(observed_rows=('observed','sum'),diagnostic_slots=('observed','size')).assign(absent_slots=lambda x:x.diagnostic_slots-x.observed_rows).to_csv(out/'ticker_presence_summary.csv')
    exception_flags=['flag_noncore_observed_label','flag_label_after_known_1300_close','flag_label_at_known_1300_boundary']
    df.loc[df[exception_flags].any(axis=1),['source_row_index','ticker','timestamp_et','trading_date']+exception_flags].to_csv(out/'exception_label_flags.csv',index=False)
    restored=sorted_df.sort_values('source_row_index')[original_columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(restored,df[original_columns].reset_index(drop=True),check_exact=True)
    expected_prev={'rows':len(df),'observed_grid_absent_cells':int((~obs.observed).sum()),'core_label_absent_cells':int((~main.observed).sum()),'irregular_time_rows':int((~core).sum()),'early_close_labels_later_than_1300_rows':int(df.flag_label_after_known_1300_close.sum())}
    comparisons={k:v==previous[k] for k,v in expected_prev.items()};assert all(comparisons.values())
    policy={k:{'confirmed':False,'value':'','evidence':''} for k in POLICIES};dump(out/'unconfirmed_policy.template.json',policy)
    blocked={'status':'BLOCKED','action':'NO_REAL_AGENT_INPUT_EXPORTED','reasons':['UNCONFIRMED_BAR_COMPLETION','UNCONFIRMED_TIMEZONE','UNCONFIRMED_PRICE_CONVENTION','NO_AVAILABLE_AT_OR_REVISION_HISTORY','SESSION_EXPECTED_GRID_UNCONFIRMED'],'all_rows_retained':True,'imputation_performed':False,'raw_time_conversion_performed':False,'weights_computed':False}
    dump(out/'real_data_agent_gate.json',blocked)
    flags={k:int(sorted_df[k].sum()) for k in sorted_df if k.startswith('flag_')}
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'raw_rows':len(df),'columns_original':original_columns,'symbols':len(symbols),'sorted_by':['ticker','timestamp_et','source_row_index'],'sorted_monotonic_per_ticker':bool(sorted_df.groupby('ticker').timestamp_et.apply(lambda s:s.is_monotonic_increasing).all()),'source_values_exactly_preserved':True,'observed_grid_slots':len(obs),'observed_grid_absences':int((~obs.observed).sum()),'core_diagnostic_grid_slots':len(main),'core_diagnostic_absences':int((~main.observed).sum()),'flags':flags,'previous_structure_comparisons':comparisons,'data_policy_resolved':False,'agent_export':blocked}
    dump(out/'preprocessing_results.json',result)
    env={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'pandas':pd.__version__,'pyarrow':pa.__version__,'source_commit_verified_in_prior_review':previous['starter_kit_identity'],'command':[sys.executable,'scripts/prepare_agent_inputs.py','preprocess','--output',str(out)],'script_sha256':sha(Path(__file__))}
    dump(out/'environment.json',env)
    (out/'requirements.lock.txt').write_text('\n'.join(sorted({d.metadata['Name'].lower()+'=='+d.version for d in distributions()}))+'\n')
    after={str(p.relative_to(root)):sha(p) for p in files};manifest=strict_json((root/'manifest.json').read_text())
    preservation={'protected_files':len(before),'protected_bytes_unchanged':before==after,'modified_files':[k for k in before if before[k]!=after[k]],'raw_sha256_before':before[str(raw.relative_to(root))],'raw_sha256_after':sha(raw),'manifest_hash_matches':sha(raw)==manifest['parquet_sha256']};dump(out/'preservation.json',preservation)
    assert before==after and preservation['manifest_hash_matches']
    print(json.dumps({k:result[k] for k in ('raw_rows','symbols','observed_grid_absences','core_diagnostic_absences','source_values_exactly_preserved')},ensure_ascii=False))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('preprocess');p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path,required=True)
    v=sub.add_parser('validate');v.add_argument('--input',type=Path,required=True);v.add_argument('--policy',type=Path,required=True);v.add_argument('--expected-grid',type=Path,required=True);v.add_argument('--cutoff',required=True);v.add_argument('--max-age-seconds',type=float,required=True);v.add_argument('--universe',type=Path,default=Path(__file__).resolve().parents[1]/'vendor/starter-kit/universe.json');v.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.cmd=='preprocess':preprocess(args.root.resolve(),args.output.resolve());return 0
    try:
        sectors=strict_json(args.universe.read_text())['sectors'];symbols=sorted(s for vv in sectors.values() for s in vv)
        result=validate_agent_input(strict_json(args.input.read_text()),symbols,args.cutoff,strict_json(args.policy.read_text()),strict_json(args.expected_grid.read_text()),args.max_age_seconds)
    except (InputError,OSError,UnicodeError,KeyError):result={'status':'BLOCKED','action':'DO_NOT_CALL_AGENT','errors':[{'code':'INVALID_OR_UNREADABLE_INPUT'}],'eligible_observations':None}
    with args.output.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({'status':result['status'],'error_count':len(result.get('errors',[]))}));return 2 if result['status']=='BLOCKED' else 0
if __name__=='__main__':raise SystemExit(main())
