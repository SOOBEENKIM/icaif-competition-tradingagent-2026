"""Independent offline audit. Imports no collection or normalization code.
Exit0: structural/provenance consistency only. --require-data-ready exits2 here.
"""
import argparse,collections,csv,datetime as dt,hashlib,json,math,pathlib
from zoneinfo import ZoneInfo
ROOT=pathlib.Path(__file__).resolve().parent;ET=ZoneInfo('America/New_York');UTC=dt.timezone.utc

def read(name):return json.loads((ROOT/name).read_text())
def rows(name):return [json.loads(s) for s in (ROOT/name).read_text().splitlines() if s]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--require-data-ready',action='store_true');args=ap.parse_args()
 errors=[];checks=[]
 def check(name,ok,details=None):
  checks.append({'check':name,'result':'pass' if ok else 'fail','details':details})
  if not ok:errors.append(name)
 m=read('versions/20261008_before_diagnostic_review/manifest.json');u=read('universe.json');symbols=[s for g in u['sectors'].values() for s in g]
 e=rows('evaluation_future_pricestore/exactexecutionpanel.jsonl');c=rows('evaluation_future_pricestore/sessionclosepanel.jsonl');b=rows('inputstore/minute/unverified_probe_ohlcv.jsonl');a=rows('inputstore/asofmanifest.jsonl');rounds=rows('round_schedule.jsonl')
 calendar=list(csv.DictReader((ROOT/'tradingcalendar.csv').open()));cal={r['session_date']:r for r in calendar}
 raw=read('rawresponses/probe_AAPL_chart_2sessions.body')['chart']['result'][0];q=raw['indicators']['quote'][0]
 # Calendar expectation is reconstructed independently from date bounds and official scheduled holiday evidence.
 expected_dates=[];day=dt.date(2026,9,17)
 while day<=dt.date(2026,10,7):
  if day.weekday()<5:expected_dates.append(day.isoformat())
  day+=dt.timedelta(days=1)
 calendar_html=(ROOT/'rawresponses/nyse_calendar.body').read_text()
 check('official_calendar_evidence_present','September 7' in calendar_html and 'November 26' in calendar_html and 'November 27' in calendar_html and 'December 24' in calendar_html)
 check('exact_fixed15session_domain',m['evaluation_dates']==expected_dates and len(expected_dates)==15)
 check('exact30symbol_domain',len(symbols)==len(set(symbols))==30 and m['symbols']==symbols and symbols==read('rawresponses/official_schedule.body')['symbols'])
 # Derive timing from the actual bundled official schedule, then apply to mock dates.
 sched=read('rawresponses/official_schedule.body')['rounds'][:7]
 timing={r['number']:(dt.datetime.fromisoformat(r['execution_time']).astimezone(ET).time(),dt.datetime.fromisoformat(r['deadline']).astimezone(ET).time()) for r in sched}
 expected_e={(d,n,s) for d in expected_dates for n in range(1,8) for s in symbols}
 expected_c={(d,s) for d in expected_dates for s in symbols}
 ek=[(r['session_date'],r['round_number'],r['symbol']) for r in e];ck=[(r['session_date'],r['symbol']) for r in c]
 check('execution_expected_domain_and_no_duplicates',len(e)==3150 and len(set(ek))==3150 and set(ek)==expected_e)
 check('close_expected_domain_and_no_duplicates',len(c)==450 and len(set(ck))==450 and set(ck)==expected_c)
 check('round_schedule_count_and_asof_unique_domain',len(rounds)==105 and len(a)==3150 and len({(r['round_id'],r['symbol']) for r in a})==3150)
 good_time=True
 for r in e:
  t=dt.datetime.fromisoformat(r['execution_et']);cut=dt.datetime.fromisoformat(r['decision_cutoff_et_exclusive'])
  good_time &= t.time()==timing[r['round_number']][0] and cut.time()==timing[r['round_number']][1] and cut<t and dt.datetime.fromisoformat(r['execution_utc'])==t and t.utcoffset()==dt.timedelta(hours=-4)
 check('official_schedule_times_and_ET_DST_UTC_roundtrip',bool(good_time))
 check('official_close_time_mapping',all(dt.datetime.fromisoformat(r['official_session_close_et']).time()==dt.time(16) and dt.datetime.fromisoformat(r['official_session_close_utc'])==dt.datetime.fromisoformat(r['official_session_close_et']) for r in c))
 check('raw_timestamp_strict_monotonicity_and_no_duplicates',all(x<y for x,y in zip(raw['timestamp'],raw['timestamp'][1:])))
 keys=[(r['symbol'],r['original_timestamp']) for r in b];check('input_no_duplicate_symbol_timestamp',len(keys)==len(set(keys)))
 exact_provenance=True;ohlc=True;regular=True
 for r in b:
  i=r['source_row_index'];t=dt.datetime.fromtimestamp(r['original_timestamp'],UTC);start=dt.datetime.fromisoformat(r['bar_start_et']);end=dt.datetime.fromisoformat(r['bar_end_et'])
  exact_provenance &= raw['meta']['symbol']==r['symbol'] and raw['timestamp'][i]==r['original_timestamp'] and all(q[k][i]==r[k] for k in ('open','high','low','close','volume')) and t==start and end-start==dt.timedelta(minutes=1)
  vals=[r[k] for k in ('open','high','low','close')]
  if r['status']=='missing':
   ohlc &= all(r[k] is None for k in ('open','high','low','close','volume')) and r['missing_reason']=='source_null_OHLCV'
   continue
  ohlc &= all(isinstance(x,(int,float)) and math.isfinite(x) and x>0 for x in vals) and r['low']<=min(r['open'],r['close'])<=max(r['open'],r['close'])<=r['high'] and isinstance(r['volume'],(int,float)) and math.isfinite(r['volume']) and r['volume']>=0
  regular &= dt.time(9,30)<=start.time()<dt.time(16) and start.second==0 and start.utcoffset()==dt.timedelta(hours=-4)
 check('input_exact_raw_provenance_and_timezone',bool(exact_provenance));check('observed_OHLCV_integrity',bool(ohlc));check('regular_minute_bar_domain',bool(regular))
 bm={k:r for k,r in zip(keys,b) if r['status']=='unverified'};match=True
 for r in e:
  t=int(dt.datetime.fromisoformat(r['execution_utc']).timestamp());x=bm.get((r['symbol'],t))
  if r['price_open_1m'] is not None:
   match &= x is not None and r['price_open_1m']==x['open'] and r['original_timestamp']==t and r['source_bar_start_utc']==r['execution_utc'] and r['exact_symbol_timestamp_match'] and r['status']=='unverified'
  else:match &= r['status']=='missing' and r['original_timestamp'] is None and not r['exact_symbol_timestamp_match']
 check('execution_exact_symbol_minute_OPEN_no_nearest_matching',bool(match))
 check('zero_price_substitution',all(r['price_substituted'] is False for r in e+c) and m['counts']['price_substitutions']==0)
 excluded=rows('source_metadata/excluded_terminal_samples.jsonl')
 check('terminal16_00_sample_not_used_as_bar_or_close',len(excluded)==1 and excluded[0]['original_timestamp'] not in {r['original_timestamp'] for r in b} and all(r['vendor_session_close'] is None and r['vendor_daily_close'] is None and r['source_reported_session_close'] is None and r['official_closing_price'] is None for r in c))
 # Verify asof candidate identifiers and every exact last30 trading-minute reference, independently.
 asof_good=True;history_good=True;minute_reference_good=True
 holiday_basis=set(read('calendar_basis.json')['holiday_dates_2026'])
 hist=[];d=dt.date(2026,1,1)
 while d<=dt.date(2026,10,7):
  if d.weekday()<5 and d.isoformat() not in holiday_basis:hist.append(d.isoformat())
  d+=dt.timedelta(days=1)
 for r in a:
  cut=dt.datetime.fromisoformat(r['decision_cutoff_et_exclusive']);day=cut.date().isoformat();prev=hist[hist.index(day)-1]
  starts=[]
  for dd in [prev,day]:
   t=dt.datetime.fromisoformat(dd+'T09:30:00').replace(tzinfo=ET)
   terminal=dt.datetime.fromisoformat(cal[dd]['close_et'])
   while t<terminal:
    if t+dt.timedelta(minutes=1)<cut:starts.append(t.isoformat())
    t+=dt.timedelta(minutes=1)
  target=starts[-30:];minute_reference_good &= target==r['expected_minute_starts_et']
  selected=[]
  for identifier in r['candidate_bar_ids']:
   sym,t=identifier.split('|');x=bm.get((sym,int(t)));selected.append(x)
   asof_good &= x is not None and sym==r['symbol'] and dt.datetime.fromisoformat(x['bar_end_et'])<cut and x['bar_start_et'] in target
  asof_good &= len(selected)==r['candidate_count'] and len(selected)+r['missing_count']==30 and r['actual_available_at_verified'] is False and r['verified_eligible_minute_count']==0 and r['safe_earliest_cutoff_utc'] is None and r['policy_eligible_minute_count']==0
  history_good &= r['expected_daily_session_dates']==hist[hist.index(day)-60:hist.index(day)] and r['daily_missing_count']==60 and r['daily_candidate_count']==0
 check('causal_cutoff_structural_completion_only',bool(asof_good),'Strict bar_end<cutoff; this pass does not certify original publication or delivery')
 check('exact_last30_completed_regular_minute_targets',bool(minute_reference_good))
 check('exact60_completed_daily_session_targets',bool(history_good))
 check('unknown_historical_availability_not_promoted_to_verified',all(r['source_published_at'] is None and r['historical_received_at'] is None and r['safe_earliest_cutoff_utc'] is None and r['available_at_verified'] is False and r['assumed_provider_delay_seconds'] is None for r in b))
 check('feed_and_auction_claims_remain_unknown',all(r['organizer_feed_match']=='unknown' and r['opening_auction_verified'] is False for r in e) and all(r['organizer_feed_match']=='unknown' and r['official_close_verified'] is False and r['primary_exchange_auction_verified'] is False for r in c))
 check('store_separation',all(r['input_only_store']=='inputstore/' and r['evaluation_store_prohibited']=='evaluation_future_pricestore/' and r['minute_store'].startswith('inputstore/') for r in a))
 counts=collections.Counter(r['status'] for r in e);ccounts=collections.Counter(r['status'] for r in c)
 check('manifest_counts_match_payload',all(m['counts']['execution'][s]==counts[s] and m['counts']['close'][s]==ccounts[s] for s in ('success','missing','unverified')) and sum(r['status']=='unverified' for r in b)==m['counts']['input_minute_candidate_rows'])
 log=rows('collection_log.jsonl');prices=[x for x in log if '/finance/chart/' in x['url']]
 policy=read('source_metadata/policy_review.json');terms_time=dt.datetime.fromisoformat(read('rawresponses/yahoo_terms.metadata.json')['received_at_utc'])
 check('one_small_chart_request_and_no_expansion_after_terms',len(prices)==1 and all(dt.datetime.fromisoformat(x['requested_at_utc'])<terms_time for x in prices) and policy['yahoo']['expanded_market_requests_after_policy_read']==0)
 refs=read('source_metadata/existing_readonly_reference_manifest.json')['references']
 check('existing_reference_files_unchanged',all(digest(pathlib.Path(r['path']))==r['sha256'] for r in refs))
 # Small strict schema validator covers this schema's object,required,type,enum rules.
 schemas=read('schema.json')['$defs'];schema_errors=[]
 def typename(v):return 'null' if v is None else 'boolean' if isinstance(v,bool) else 'integer' if isinstance(v,int) else 'number' if isinstance(v,float) else 'array' if isinstance(v,list) else 'object' if isinstance(v,dict) else 'string'
 for name,data in [('evaluation_execution',e),('evaluation_sessionclose',c),('input_minute_unverified',b),('asof',a),('round_schedule',rounds)]:
  schema=schemas[name]
  for i,r in enumerate(data):
   if set(r)!=set(schema['required']):schema_errors.append((name,i,'keys'));continue
   for k,v in r.items():
    typ=typename(v);p=schema['properties'][k];allowed=p['type'];allowed=[allowed] if isinstance(allowed,str) else allowed
    if typ not in allowed and not (typ=='integer' and 'number' in allowed):schema_errors.append((name,i,k,'type'))
    if 'enum' in p and v not in p['enum']:schema_errors.append((name,i,k,'enum'))
 check('all_normalized_rows_strict_schema',len(schema_errors)==0,schema_errors[:5])
 # Data readiness is separately and explicitly failed, even if all structural checks pass.
 readiness=[{'requirement':'full3150_exact_execution_prices','result':'fail','success':counts['success'],'unverified':counts['unverified'],'missing':counts['missing']},{'requirement':'full450_source_reported_session_closes','result':'fail','success':0,'unverified':0,'missing':450},{'requirement':'minimum60daily_warmup_for30symbols','result':'fail','observed':0,'required':1800},{'requirement':'30_completed_minute_lookback_for_each_symbol_round','result':'fail','complete_unverified_candidates':sum(r['candidate_count']==30 for r in a),'required_records':3150},{'requirement':'supplier_automated_access_permission','result':'fail','status':policy['yahoo']['supplier_automated_access_status']},{'requirement':'actual_historical_input_availability','result':'unverified','verified_rows':0},{'requirement':'organizer_feed_identity_match','result':'unknown','verified_cells':0},{'requirement':'primary_exchange_closing_auction_identity','result':'unknown','verified_cells':0}]
 result={'run_at_utc':dt.datetime.now(UTC).isoformat(),'validator':'standalone legacy Yahoo baseline regression; current bulk uses verify_bulk_actual_independent.py','structural_and_provenance_status':'PASS' if not errors else 'FAIL','structural_checks':checks,'structural_failures':errors,'collection_complete':False,'model_input_ready':False,'competition_admissibility_verified':False,'data_readiness_status':'BLOCKED_INCOMPLETE','data_readiness_checks':readiness,'scope_limitations':['No independent second price feed','No historical publication/delivery observation','No supplier automated-access permission','Retrospectively retrieved current-vintage data; no historical revisions certified','Scheduled calendar, not a certified unexpected market-event closure archive'],'hash_audit_status':'run after sealing with seal_manifest.py --check'}
 out=ROOT/'validation'/'validation_result.json';out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'structural_and_provenance_status':result['structural_and_provenance_status'],'checks':len(checks),'failures':errors,'data_readiness_status':result['data_readiness_status'],'collection_complete':False},indent=2))
 return 1 if errors else 2 if args.require_data_ready else 0
if __name__=='__main__':raise SystemExit(main())
