"""Publish an already independently audited saved run; no network or credentials.
Does not alter source run, research data, checkpoint or existing legacy price panels.
"""
import collections,datetime as dt,hashlib,json,pathlib,shutil
R=pathlib.Path(__file__).resolve().parent;RUN=R/'twelvedata_user_runs/20261008T081847404121Z_collect';REPORT=R/'validation/bulk_actual/independent_result.json';UTC=dt.timezone.utc

def load(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for x in f:
   if x.strip():yield json.loads(x)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
report=load(REPORT);assert report['status']=='PASS'
seal=load(RUN/'delivery_SHA256.json');assert sha(RUN/'delivery_SHA256.json')==report['delivery_manifest_sha256']
assert all(sha(RUN/name)==h for name,h in seal['files'].items())
backup=R/'versions/20261008_before_bulk_publication';backup.mkdir(exist_ok=True)
for rel in ['manifest.json','source_metadata/current_acquisition_snapshot.json','source_metadata/latest_collection_state.json','validate_independent.py']:
 dest=backup/rel;dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():shutil.copyfile(R/rel,dest)
inputdir=R/'inputstore/verified_bulk';inputdir.mkdir(parents=True,exist_ok=True);future=R/'evaluation_future_pricestore';runprefix=str(RUN.relative_to(R))+'/'
asof=list(rows(RUN/'inputstore/asofmanifest.jsonl'));minutekeys={(x['symbol'],t) for x in asof for t in x['candidate_bar_starts_utc']};dailykeys={(x['symbol'],d) for x in asof for d in x['daily_target_dates']}
assert len(minutekeys)==94474 and len(dailykeys)==2220
counts=collections.Counter()
# Input candidates are only the union of allowed per-round targets; no same-day daily record is eligible.
with (inputdir/'minute_ohlcv.jsonl').open('w') as full,(inputdir/'initial_lookback_20260916.jsonl').open('w') as initial:
 for x in rows(RUN/'inputstore/minute_ohlcv.jsonl'):
  if (x['symbol'],x['bar_start_utc']) not in minutekeys:continue
  x['source_response']=runprefix+x['source_response'];line=json.dumps(x,separators=(',',':'))+'\n';full.write(line);counts['minute']+=1
  if x['session_date']=='2026-09-16':initial.write(line);counts['initial']+=1
with (inputdir/'daily_ohlcv.jsonl').open('w') as full,(inputdir/'warmup_daily_60sessions.jsonl').open('w') as initial:
 for x in rows(RUN/'inputstore/daily_ohlcv.jsonl'):
  if (x['symbol'],x['session_date']) not in dailykeys:continue
  assert x['session_date']<='2026-10-06'
  x['source_response']=runprefix+x['source_response'];line=json.dumps(x,separators=(',',':'))+'\n';full.write(line);counts['daily']+=1
  if x['session_date']<='2026-09-16':initial.write(line);counts['warmup']+=1
with (inputdir/'asofmanifest.jsonl').open('w') as f:
 for x in asof:
  x['input_store']='inputstore/verified_bulk/';x['daily_store']='inputstore/verified_bulk/daily_ohlcv.jsonl';x['minute_store']='inputstore/verified_bulk/minute_ohlcv.jsonl';f.write(json.dumps(x,separators=(',',':'))+'\n')
for original,dest in [('exactexecutionpanel','verified_bulk_executionpanel'),('sessionclosepanel','verified_bulk_sessionclosepanel')]:
 with (future/(dest+'.jsonl')).open('w') as f:
  for x in rows(RUN/'evaluation_future_pricestore'/(original+'.jsonl')):
   if x['source_response']:x['source_response']=runprefix+x['source_response']
   f.write(json.dumps(x,separators=(',',':'))+'\n')
assert counts=={'minute':94474,'initial':900,'daily':2220,'warmup':1800}
files={'execution':'evaluation_future_pricestore/verified_bulk_executionpanel.jsonl','sessionclose':'evaluation_future_pricestore/verified_bulk_sessionclosepanel.jsonl','input_minute':'inputstore/verified_bulk/minute_ohlcv.jsonl','input_daily':'inputstore/verified_bulk/daily_ohlcv.jsonl','warmup_daily':'inputstore/verified_bulk/warmup_daily_60sessions.jsonl','initial_minute_lookback':'inputstore/verified_bulk/initial_lookback_20260916.jsonl','asof':'inputstore/verified_bulk/asofmanifest.jsonl'}
# Verify published exact prices still resolve to the original responses, using cached source responses.
cache={};checks={};bad=[]
for key in ['execution','sessionclose']:
 for x in rows(R/files[key]):
  if not x['source_response']:continue
  name=x['source_response']
  if name not in cache:cache[name]=load(R/name)
  raw=cache[name]['values'][x['source_row_index']]
  if key=='execution':ok=raw['open']==x['source_original_OPEN_string'] and raw['datetime']==x['source_original_datetime'] and cache[name]['meta']['symbol']==x['symbol']
  else:ok=raw['close']==x['source_original_close_string'] and raw['datetime']==x['session_date'] and cache[name]['meta']['symbol']==x['symbol']
  if not ok:bad.append((key,name,x['source_row_index']))
checks['published_prices_exact_original_raw_strings_and_symbols']=not bad
checks['input_target_count_and_no_finalday_daily']=counts=={'minute':94474,'initial':900,'daily':2220,'warmup':1800}
checks['source_run_seal_unchanged_after_publication']=all(sha(RUN/name)==h for name,h in seal['files'].items())
assert all(checks.values())
state={'recorded_at_utc':dt.datetime.now(UTC).isoformat(),'state':'VERIFIED_SOURCE_DATA_PARTIAL_EXECUTION_POINT_IN_TIME_UNKNOWN','source_run':str(RUN.relative_to(R)),'counts':report['counts'],'current_stores':files,'full_source_history':{'minute':str((RUN/'inputstore/minute_ohlcv.jsonl').relative_to(R)),'daily':str((RUN/'inputstore/daily_ohlcv.jsonl').relative_to(R))},'raw_source_directory':str(RUN.relative_to(R)),'independent_verification':'validation/bulk_actual/independent_result.json','source_prices_verified':True,'data_ready':False,'full3150_execution_ready':False,'full30minute_lookback_for_all_rounds':False,'model_point_in_time_ready':False,'official_auction_match_verified':False,'organizer_feed_match':'unknown','historical_available_at_verified':False,'EOD_quarantine_retained':True,'agent_authenticated_requests':0,'user_TwelveData_requests_total':97,'bulk_requests_completed':90,'price_substitutions':0,'source_run_delivery_sha256':report['delivery_manifest_sha256'],'missing_reports':{'exact_execution':'validation/bulk_actual/execution_missing.json','full_minute':'validation/bulk_actual/missing_minute_cells.csv','symbol_date_coverage':'validation/bulk_actual/minute_coverage_by_symbol_date.csv','asof':'validation/bulk_actual/asof_missing_records.json'},'status_scope':'success/missing certify exact provider source rows, independent of organizer/auction/point-in-time unknown flags'}
write(R/'source_metadata/current_acquisition_snapshot.json',state)
m=load(R/'manifest.json');m['legacy_baseline_snapshot_manifest']='versions/20261008_before_diagnostic_review/manifest.json';m['legacy_baseline_counts']=m['counts'];m.update(dataset_state=state['state'],counts_scope='current verified bulk source cells; organizer/auction/availability flags separate',current_acquisition=state,data_stores={'evaluation':'evaluation_future_pricestore/','input':'inputstore/verified_bulk/','raw':str(RUN.relative_to(R)),'current_actual_source':files,'full_source_history':state['full_source_history']},schema='validation/bulk_actual/schema_verified_bulk.json',independent_validator='verify_bulk_actual_independent.py',collection_scope_observed='30symbols;1min Sep16..Oct7=187146/187200, daily Jun23..Oct7=2250/2250; no substitution; exactexecution3149/3150 and vendorclose450/450',official_session_close_times='All15calendar16:00ET;450source daily closes mapped from date-onlylabels; auction/feed identity unknown')
m['counts']={'execution':dict(report['counts']['execution'],unverified=0),'close':dict(report['counts']['source_sessionclose'],unverified=0),'input_minute_candidate_rows':94474,'input_daily_candidate_rows':2220,'full_source_minute_rows':187146,'full_source_daily_rows':2250,'warmup_daily_rows':1800,'initial_minute_lookback_rows':900,'expected_minute_lookback_references':94500,'candidate_minute_lookback_references':94474,'missing_minute_lookback_references':26,'price_substitutions':0,'official_close_verified_cells':0,'organizer_feed_verified_cells':0,'historical_available_input_verified_rows':0};m['validation_status'].update(actual_bulk_independent_checks=report['check_count'],actual_bulk_independent='PASS',authenticated_TwelveData_requests=97,agent_authenticated_TwelveData_requests=0,data_readiness='BLOCKED_GS_EXACT_EXECUTION_AND18_LOOKBACKS_POINT_IN_TIME_UNKNOWN');m['additional_provider_preparation']='User completed90bulk calls; independently verified; no more collection initiated';write(R/'manifest.json',m)
latest=load(R/'source_metadata/latest_collection_state.json');latest.update(latest_state=state['state'],user_executed_TwelveData_auth_requests=97,agent_executed_auth_requests=0,source_TwelveData_returned_valid_minute_bars_bulk=187146,source_bulk_daily_rows=2250,source_semantically_verified_daily_sessionclose_candidates=450,evaluation_target_exact_OPEN_candidates=3149,bulk_completed=True,raw_source_complete=False,execution_price_missing=1,minute_source_missing=54,initial_warmup_daily_complete=True,initial_minute_lookback_complete=True,historical_available_at_verified=False,feed_match='unknown',current_snapshot='source_metadata/current_acquisition_snapshot.json');write(R/'source_metadata/latest_collection_state.json',latest)
write(R/'validation/bulk_actual/publication_result.json',{'status':'PASS','checks':checks,'output_files':{name:{'path':p,'sha256':sha(R/p)} for name,p in files.items()},'counts':dict(counts),'source_run_not_modified':True,'network_requests':0,'credentials_read':0})
# Legacy regression validator is explicitly pinned to the preserved legacy Yahoo baseline manifest.
p=R/'validate_independent.py';s=p.read_text().replace("m=read('manifest.json');u=read('universe.json')", "m=read('versions/20261008_before_diagnostic_review/manifest.json');u=read('universe.json')");s=s.replace("'validator':'standalone stdlib audit; does not import builder/collector'", "'validator':'standalone legacy Yahoo baseline regression; current bulk uses verify_bulk_actual_independent.py'");p.write_text(s)
print(json.dumps({'published':dict(counts),'checks':checks,'source_run_not_modified':True,'manifest_current_counts':m['counts']},indent=2))
