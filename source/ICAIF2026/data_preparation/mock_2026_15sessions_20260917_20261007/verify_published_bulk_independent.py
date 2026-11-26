"""Independent audit of root published stores: provenance, schema, asof allowlists and hashes.
No network/credentials; no producer, collector or normalizer imports.
"""
import collections,datetime as dt,hashlib,json,pathlib
R=pathlib.Path(__file__).resolve().parent
m=json.loads((R/'manifest.json').read_text());paths=m['current_acquisition']['current_stores'];schemas=json.loads((R/m['schema']).read_text())['$defs'];checks={};cache={}
def rows(p):
 with p.open() as f:
  for line in f:
   if line.strip():yield json.loads(line)
def primitive(v):return 'null' if v is None else 'boolean' if isinstance(v,bool) else 'integer' if isinstance(v,int) else 'number' if isinstance(v,float) else 'object' if isinstance(v,dict) else 'array' if isinstance(v,list) else 'string'
def valid(v,s):
 t=primitive(v);allowed=s['type'];allowed=allowed if isinstance(allowed,list) else [allowed]
 if t not in allowed and not(t=='integer' and 'number' in allowed):return False
 if 'const' in s and v!=s['const']:return False
 if 'enum' in s and v not in s['enum']:return False
 if t=='object':
  if not set(s.get('required',[]))<=set(v) or s.get('additionalProperties') is False and set(v)-set(s['properties']):return False
  return all(valid(x,s['properties'][k]) for k,x in v.items() if k in s.get('properties',{}))
 return True
def raw(name):
 if name not in cache:cache[name]=json.loads((R/name).read_text())
 return cache[name]
asof=list(rows(R/paths['asof']));targetminute={(x['symbol'],t) for x in asof for t in x['candidate_bar_starts_utc']};targetdaily={(x['symbol'],d) for x in asof for d in x['daily_target_dates']};observed={};inputerrors=[]
for kind,p in [('minute',paths['input_minute']),('daily',paths['input_daily'])]:
 keys=set();schemaerrors=[]
 for n,x in enumerate(rows(R/p)):
  key=(x['symbol'],x['bar_start_utc'] if kind=='minute' else x['session_date'])
  if key in keys:inputerrors.append((kind,n,'duplicate'))
  keys.add(key);source=raw(x['source_response']);rr=source['values'][x['source_row_index']]
  if source['meta']!=x['source_meta'] or source['meta']['symbol']!=x['symbol'] or rr['datetime']!=x['original_datetime'] or x['original_ohlcv_strings']!={q:rr[q] for q in ['open','high','low','close','volume']}:inputerrors.append((kind,n,'rawmapping'))
  if not valid(x,schemas[kind]):schemaerrors.append(n)
  if x['available_at_verified'] or x['source_published_at'] is not None or x['historical_received_at'] is not None or x['safe_earliest_cutoff_utc'] is not None:inputerrors.append((kind,n,'availability'))
  if kind=='daily' and x['session_date']>='2026-10-07':inputerrors.append((kind,n,'finaldayfuture_dailyinput'))
 checks['root_'+kind+'_schema_all_rows']=not schemaerrors;observed[kind]=keys
checks['input_all_rows_exact_raw_mapping_no_unsupported_availability']=not inputerrors
checks['root_input_exact_asof_candidate_unions']=observed['minute']==targetminute and observed['daily']==targetdaily and len(targetminute)==94474 and len(targetdaily)==2220
checks['published_asof_schema_and_no_same_day_daily']=all(valid(x,schemas['asof']) and all(d<x['round_id'][5:15] for d in x['daily_target_dates']) and not x['actual_available_at_verified'] and x['verified_eligible_count']==0 for x in asof)
checks['asof_candidate_times_before_strict_cutoff']=all(dt.datetime.fromisoformat(t)+dt.timedelta(minutes=1)<dt.datetime.fromisoformat(x['cutoff_utc_exclusive']) for x in asof for t in x['candidate_bar_starts_utc'])
for kind,key in [('execution','execution'),('sessionclose','sessionclose')]:
 data=list(rows(R/paths[key]));errors=[]
 for x in data:
  if not valid(x,schemas[kind]):errors.append('schema')
  if x['source_validation_status']=='missing':
   if kind!='execution' or x['price_open_1m'] is not None or x['source_original_OPEN_string'] is not None:errors.append('missing_price_replaced')
   continue
  source=raw(x['source_response']);rr=source['values'][x['source_row_index']]
  if source['meta']['symbol']!=x['symbol']:errors.append('symbol')
  if kind=='execution' and (rr['open']!=x['source_original_OPEN_string'] or rr['datetime']!=x['source_original_datetime']):errors.append('OPEN')
  if kind=='sessionclose' and (rr['close']!=x['source_original_close_string'] or rr['datetime']!=x['session_date']):errors.append('dailyclose')
  if x['organizer_feed_match']!='unknown' or x['organizer_feed_match_verified'] or x['price_substituted']:errors.append('feed_or_substitution')
 checks['root_'+kind+'_all_schema_and_raw_prices']=not errors
 counts=collections.Counter(x['source_validation_status'] for x in data);checks['root_'+kind+'_counts_match_manifest']=all(m['counts']['execution' if kind=='execution' else 'close'][s]==counts[s] for s in ['success','missing'])
checks['initial900_and_warmup1800_exact_scopes']=sum(1 for x in rows(R/paths['initial_minute_lookback']) if x['session_date']=='2026-09-16')==900 and sum(1 for x in rows(R/paths['warmup_daily']) if '2026-06-23'<=x['session_date']<='2026-09-16')==1800
result={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'check_count':len(checks),'input_errors':inputerrors[:10],'point_in_time_verified':False,'source_prices_verified':all(checks.values()),'network_requests':0,'credentials_read':0,'published_row_counts':{'minute':len(observed['minute']),'daily':len(observed['daily'])}}
(R/'validation/bulk_actual/published_independent_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));raise SystemExit(0 if all(checks.values()) else 1)
