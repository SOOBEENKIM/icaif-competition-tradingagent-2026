"""Offline normalization of the already captured probe. No network or model execution."""
import csv,datetime as dt,hashlib,json,pathlib,shutil,collections
from zoneinfo import ZoneInfo
ROOT=pathlib.Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
ET=ZoneInfo('America/New_York'); UTC=dt.timezone.utc
RAW=ROOT/'rawresponses'; SRC='Yahoo Finance public chart'; RESPONSE='rawresponses/probe_AAPL_chart_2sessions.body'
HOLIDAYS={'2026-01-01','2026-01-19','2026-02-16','2026-04-03','2026-05-25','2026-06-19','2026-07-03','2026-09-07','2026-11-26','2026-12-25'}
EARLY={'2026-11-27','2026-12-24'}
CALENDAR_URL='https://www.nyse.com/trade/hours-calendars'
POLICY_URL='https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html'
def js(p,obj):
 p=ROOT/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def jl(p,rows):
 p=ROOT/p;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
def csvout(p,rows):
 p=ROOT/p;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def market_days(a,b):
 d=dt.date.fromisoformat(a);out=[]
 while d<=dt.date.fromisoformat(b):
  if d.weekday()<5 and str(d) not in HOLIDAYS:out.append(str(d))
  d+=dt.timedelta(days=1)
 return out
def at(d,t):return dt.datetime.fromisoformat(d+'T'+t).replace(tzinfo=ET)
def iso(x):return x.isoformat()
def utc(x):return x.astimezone(UTC).isoformat()
def close(d):return at(d,'13:00:00' if d in EARLY else '16:00:00')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 now=dt.datetime.now(UTC).isoformat()
 u=json.loads((RAW/'official_universe.body').read_text())
 syms=[s for group in u['sectors'].values() for s in group];assert len(syms)==len(set(syms))==30
 js('universe.json',u)
 sessions=market_days('2026-09-17','2026-10-07');assert len(sessions)==15
 all_days=market_days('2026-01-01','2026-10-07');idx=all_days.index(sessions[0]);warmup=all_days[idx-60:idx]
 request_start=warmup[0];request_days=[d for d in all_days if request_start<=d<'2026-10-07']
 calendar=[]
 for d in request_days+['2026-10-07']:
  calendar.append({'session_date':d,'open_et':iso(at(d,'09:30:00')),'close_et':iso(close(d)), 'open_utc':utc(at(d,'09:30:00')),'close_utc':utc(close(d)), 'timezone':'America/New_York','utc_offset':at(d,'12:00:00').strftime('%z'),'early_close':d in EARLY,'evaluation_session':d in sessions,'warmup_session':d in warmup,'calendar_basis':'derived from official NYSE scheduled holidays/weekdays; not an unscheduled-closure event audit','calendar_source_url':CALENDAR_URL})
 csvout('tradingcalendar.csv',calendar)
 js('calendar_basis.json',{'official_source':CALENDAR_URL,'official_pdf':'https://www.nyse.com/publicdocs/nyse/ICE_NYSE_2026_Yearly_Trading_Calendar.pdf','holiday_dates_2026':sorted(HOLIDAYS),'early_close_dates_2026':sorted(EARLY),'evaluation_sessions':sessions,'warmup_60_sessions':warmup,'selection_basis':'Most recent 15 completed scheduled US equity sessions at supplied 2026-10-08T06:09:00Z; fixed before inspecting prices, never changed for missing prices/performance','unscheduled_closure_check':'not independently certified; probe tradingPeriods confirms Oct6/7 only','tz_database':'Python zoneinfo America/New_York','all_evaluation_utc_offsets':'-04:00'})
 probe=json.loads((RAW/'probe_AAPL_chart_2sessions.body').read_text())['chart']['result'][0]
 pm=json.loads((RAW/'probe_AAPL_chart_2sessions.metadata.json').read_text());q=probe['indicators']['quote'][0]
 js('source_metadata/yahoo_probe.json',{'source':SRC,'source_url':pm['url'],'response_file':RESPONSE,'request_metadata_file':'rawresponses/probe_AAPL_chart_2sessions.metadata.json','provider_meta':probe['meta'],'provider_event_payload':probe.get('events',{}),'event_scope':'only requested 2026-10-06 through exclusive 2026-10-08; absent events do not prove no historical adjustment','requested_events':['div','splits'],'adjustment_status':'provider_delivered; client adjustment disabled by direct JSON extraction; provider split/dividend adjustment unknown','feed_identity':'unknown; exchangeName/fullExchangeName identifies listing context, not verified consolidated or organizer execution feed','timestamp_semantics':'epoch seconds observed; regular grid starts exactly at regular.start. Interpreted as bar start, derived from response and yfinance client; not exchange execution/auction certification','timestamp_semantics_evidence_grade':'derived','minute_dataGranularity':probe['meta']['dataGranularity'],'exact_retention_verified':'only requested Oct6/7 returned; maximum historical retention NOT experimentally verified','request_span_limit_verified':False,'maintainer_retention_hint':'tests/test_price_repair.py: 7 days max within last30; history.py default1m start=end-8days; hints not server guarantees','publication_time':'unknown','historical_received_at':'unknown','current_collection_received_at':pm['received_at_utc'],'collection_policy_status':'quarantined after subsequently reading supplier automated-access restriction; no permission evidence','redistribution':'not authorized; private local storage only','no_adjustment_or_price_repair_performed':True})
 bars=[];excluded=[]
 for i,t in enumerate(probe['timestamp']):
  start=dt.datetime.fromtimestamp(t,UTC).astimezone(ET);day=str(start.date())
  values={k:q[k][i] for k in ('open','high','low','close','volume')}
  r={'symbol':probe['meta']['symbol'],'session_date':day,'interval':'1m','original_timestamp':t,'original_timestamp_unit':'Unix seconds UTC','bar_start_utc':utc(start),'bar_start_et':iso(start),'bar_end_utc':utc(start+dt.timedelta(minutes=1)),'bar_end_et':iso(start+dt.timedelta(minutes=1)),'source':SRC,'source_response':RESPONSE,'source_row_index':i,'source_timezone':probe['meta']['exchangeTimezoneName'],'source_data_granularity':probe['meta']['dataGranularity'],'feed_identity':'unknown','timestamp_evidence_grade':'derived','adjustment_status':'provider_delivered_adjustment_unknown','source_published_at':None,'historical_received_at':None,'collection_received_at_utc':pm['received_at_utc'],'available_at_verified':False,'availability_evidence_grade':'unknown','earliest_possible_cutoff_exclusive_utc':utc(start+dt.timedelta(minutes=1)),'safe_earliest_cutoff_utc':None,'assumed_provider_delay_seconds':None,'actual_at_time_availability':'unknown','policy_status':'blocked_automated_access_permission_not_found','status':'missing' if any(v is None for v in values.values()) else 'unverified', 'missing_reason':'source_null_OHLCV' if any(v is None for v in values.values()) else None,**values}
  if not (at(day,'09:30:00')<=start<close(day)):
   r['exclusion_reason']='timestamp_at_or_outside_regular_session_close; not a regular1m execution bar or official close';excluded.append(r)
  else:bars.append(r)
 jl('inputstore/minute/unverified_probe_ohlcv.jsonl',bars)
 jl('source_metadata/excluded_terminal_samples.jsonl',excluded)
 bar_map={(r['symbol'],r['original_timestamp']):r for r in bars if r['status']=='unverified'}
 # Evaluation prices never matched by nearest timestamp or by a different symbol.
 executions=[];closes=[];rounds=[];asofs=[];lookup_issues=[]
 for day in sessions:
  hist_days=all_days[all_days.index(day)-60:all_days.index(day)]
  for round_n in range(1,8):
   execution=at(day,f'{8+round_n:02d}:30:00');cutoff=at(day,'09:10:00' if round_n==1 else f'{8+round_n:02d}:25:00')
   if execution>=close(day):continue
   rid=f'mock-{day}-r{round_n}'
   rounds.append({'round_id':rid,'session_date':day,'round_number':round_n,'decision_cutoff_et_exclusive':iso(cutoff),'decision_cutoff_utc_exclusive':utc(cutoff),'execution_et':iso(execution),'execution_utc':utc(execution),'session_close_et':iso(close(day)),'schedule_basis':'official rules standard daily timing applied to mock historical sessions; not organizer issued mock schedule'})
   # exactly last30 completed regular trading minutes, STRICTLY before exclusive deadline
   starts=[]
   for dd in [d for d in all_days if d<=day][-2:]:
    t=at(dd,'09:30:00')
    while t<close(dd):
     if t+dt.timedelta(minutes=1)<cutoff:starts.append(t)
     t+=dt.timedelta(minutes=1)
   expected=starts[-30:];assert len(expected)==30
   for sym in syms:
    b=bar_map.get((sym,int(execution.timestamp())))
    executions.append({'round_id':rid,'session_date':day,'round_number':round_n,'symbol':sym,'execution_et':iso(execution),'execution_utc':utc(execution),'decision_cutoff_et_exclusive':iso(cutoff),'original_timestamp':b['original_timestamp'] if b else None,'original_timestamp_unit':'Unix seconds UTC' if b else None,'source_bar_start_et':b['bar_start_et'] if b else None,'source_bar_start_utc':b['bar_start_utc'] if b else None,'price_open_1m':b['open'] if b else None,'status':'unverified' if b else 'missing','exact_symbol_timestamp_match':bool(b),'timestamp_semantics_verified':False,'source':SRC if b else None,'source_response':b['source_response'] if b else None,'source_row_index':b['source_row_index'] if b else None,'source_timezone':'America/New_York' if b else None,'feed_identity':'unknown','adjustment_status':b['adjustment_status'] if b else 'unknown','price_substituted':False,'opening_auction_verified':False,'organizer_feed_match':'unknown','policy_status':'blocked_automated_access_permission_not_found','collection_received_at_utc':pm['received_at_utc'] if b else None,'missing_reason':None if b else 'not_collected; Yahoo expansion stopped after supplier automated-access restriction; no verified permissible alternative','unverified_reason':'source_timestamp_semantics/adjustment/feed/policy not certified' if b else None})
    selected=[bar_map[(sym,int(t.timestamp()))] for t in expected if (sym,int(t.timestamp())) in bar_map]
    missing_minutes=[iso(t) for t in expected if (sym,int(t.timestamp())) not in bar_map]
    selected_ids=[f'{sym}|{r["original_timestamp"]}' for r in selected]
    asofs.append({'round_id':rid,'symbol':sym,'decision_cutoff_et_exclusive':iso(cutoff),'decision_cutoff_utc_exclusive':utc(cutoff),'input_only_store':'inputstore/','evaluation_store_prohibited':'evaluation_future_pricestore/','minute_store':'inputstore/minute/unverified_probe_ohlcv.jsonl','minute_lookback_target':30,'expected_minute_starts_et':list(map(iso,expected)),'candidate_bar_ids':selected_ids,'candidate_count':len(selected),'missing_count':30-len(selected),'missing_minute_starts_et':missing_minutes,'all_candidates_completed_before_cutoff':all(dt.datetime.fromisoformat(r['bar_end_utc'])<cutoff for r in selected),'actual_available_at_verified':False,'verified_eligible_minute_count':0,'policy_eligible_minute_count':0,'availability_evidence_grade':'unknown','completion_order_evidence_grade':'derived','assumed_provider_delay_seconds':None,'safe_earliest_cutoff_utc':None,'daily_lookback_target':60,'expected_daily_session_dates':hist_days,'daily_candidate_count':0,'daily_missing_count':60,'daily_verified_eligible_count':0,'daily_store_status':'not_collected','model_input_ready':False})
    lookup_issues.append({'round_id':rid,'symbol':sym,'missing_minute_bars':30-len(selected),'unverified_minute_bars':len(selected),'verified_available_minute_bars':0,'missing_daily_bars':60,'status':'blocked'})
  for sym in syms:
   closes.append({'session_date':day,'symbol':sym,'official_session_close_et':iso(close(day)),'official_session_close_utc':utc(close(day)),'close_time_source':CALENDAR_URL,'source_reported_session_close':None,'vendor_daily_close':None,'official_closing_price':None,'source_field':None,'source_original_timestamp':None,'source':None,'source_response':None,'source_timezone':None,'adjustment_status':'unknown','source_reported_close_verified':False,'official_close_verified':False,'official_match':'unknown','organizer_feed_match':'unknown','price_substituted':False,'status':'missing','missing_reason':'daily close not collected; no certified closing auction rows obtained; terminal16:00 and15:59 bars deliberately not used'})
 jl('evaluation_future_pricestore/exactexecutionpanel.jsonl',executions)
 jl('evaluation_future_pricestore/sessionclosepanel.jsonl',closes)
 jl('inputstore/asofmanifest.jsonl',asofs)
 jl('round_schedule.jsonl',rounds)
 csvout('validation/input_lookback_missing_report.csv',lookup_issues)
 daily_missing=[{'symbol':sym,'session_date':d,'official_bar_end_et':iso(close(d)),'status':'missing','warmup_required':d in warmup,'reason':'not_collected; permitted free supplier access unconfirmed'} for d in request_days for sym in syms]
 csvout('inputstore/daily/missing_report.csv',daily_missing)
 js('inputstore/daily/STATUS.json',{'data_rows':0,'status':'not_collected','warmup_sessions':warmup,'warmup_expected_cells':1800,'warmup_observed_cells':0,'total_requested_history_sessions':len(request_days),'requested_history_start':request_start,'requested_history_last':'2026-10-06','daily_ohlcv_payload_file':None,'why_no_empty_data_file':'An empty table is not represented as a collected daily dataset.'})
 jl('inputstore/corporate_actions_observed.jsonl',[{'symbol':'AAPL','source_response':RESPONSE,'request_start_et':'2026-10-06T00:00:00-04:00','request_end_et_exclusive':'2026-10-08T00:00:00-04:00','requested_event_types':['div','splits'],'returned_events':probe.get('events',{}),'historical_adjustment_verified':False}])
 missing_rows=[]
 for kind,rows in [('execution',executions),('sessionclose',closes)]:
  for r in rows:
   if r['status']!='success':missing_rows.append({'kind':kind,'session_date':r['session_date'],'round_id':r.get('round_id',''),'symbol':r['symbol'],'status':r['status'],'reason':r.get('missing_reason') or r.get('unverified_reason'),'candidate_price_present':kind=='execution' and r.get('price_open_1m') is not None})
 csvout('validation/missing_report.csv',missing_rows)
 # Read-only provenance references: existing raw market data never enters new price stores.
 refs=['manifest.json','reports/readiness_delegation_recheck_20261003/data_audit.json','experiments/research_diffolio_stable_v1_20261005/data_contract.json','data/raw/hourly_market_data_2021_2026.parquet']
 refrows=[]
 for rel in refs:
  p=PROJECT/rel;refrows.append({'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'access':'read_only','reused_as_new_price':False})
  if p.suffix=='.json':
   dest=ROOT/'source_metadata'/'existing_readonly_references'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
 js('source_metadata/existing_readonly_reference_manifest.json',{'references':refrows,'existing_data_actual_range':'2021-01-04 through2025-12-31','existing_data_timezone_metadata':None,'existing_hourly_price_substitution_reused':False,'existing_parquet_sha_matches_declared':refrows[-1]['sha256']=='d2d60204836769b7d9472965dbcbde5c5d068ddd4a52b2f3111fded8e17b6f2a','no_existing_research_files_written':True})
 # Separate public accessibility, competition admissibility, supplier access and redistribution.
 js('source_metadata/policy_review.json',{'reviewed_at_utc':now,'yahoo':{'public_free_access_observed':True,'account_or_api_key_used':False,'competition_policy_url':'https://github.com/DeepIntoStreams/2026ICAIF_Trading_Agent_Competition/blob/main/starter-kit/docs/llm_and_external_data.md','competition_rule':'public and free, actually available no later than each cutoff; comply with source terms','competition_yahoo_news_example_is_price_whitelist':False,'competition_price_use_confirmed':False,'supplier_terms_url':POLICY_URL,'supplier_terms_local_file':'rawresponses/yahoo_terms.body','supplier_automated_access_status':'blocked_without_express_prior_permission','supplier_permission_evidence':None,'supplier_terms_clause':'Section1 Conduct: automated access/collection requires express prior permission. See original captured terms for full wording.','supplier_data_help_url':'https://help.yahoo.com/kb/SLN2352.html','supplier_data_help_redirect_observed':'https://help.yahoo.com/kb/SLN2310.html','supplier_redistribution_status':'prohibited as stated on captured Yahoo Help provider page; no public upload','probe_disposition':'preserve private research evidence; quarantine; not an approved competition input/evaluation feed','expanded_market_requests_after_policy_read':0},'alternatives':[{'source':'Stooq','urls':['https://stooq.com/db/h/','https://stooq.com/t/'],'observed':'HTTP200 JavaScript browser verification page only (796 bytes each); no policy text/data collected','status':'blocked_policy_unconfirmed; browser verification not bypassed'},{'source':'Alpha Vantage','url':'https://www.alphavantage.co/documentation/','observed':'intraday premium endpoint and required apikey; daily also requires apikey','status':'outside_scope_new_key_or_paid_service'},{'source':'Dukascopy XML','url':'https://www.dukascopy.com/plugins/cont.php?ref_id=1273','observed':'XML derivative minute statistical averages; license registration/approval required','status':'not_exchange_trade_OPEN_and_registration_outside_scope','scope_caveat':'this finding concerns documented XML service only, not a blanket claim about all Dukascopy products'},{'source':'Nasdaq NOCP public page','url':'https://www.nasdaq.com/market-activity/stocks/aapl/historical-nocp','observed':'HTTP200 page with Data is currently not available; no actual NOCP rows','status':'official_prices_not_obtained'}]})
 js('source_metadata/retention_probe_result.json',{'actual_request_symbol':'AAPL','actual_request_sessions':['2026-10-06','2026-10-07'],'requested_start_et':'2026-10-06T00:00:00-04:00','requested_end_et_exclusive':'2026-10-08T00:00:00-04:00','http_status':pm['status'],'timestamps_received':len(probe['timestamp']),'regular_session_returned_timestamps':len(bars),'regular_session_candidate_bars':sum(r['status']=='unverified' for r in bars),'regular_session_null_bars':sum(r['status']=='missing' for r in bars),'terminal_samples_excluded':len(excluded),'evaluation_exact_candidates':sum(r['price_open_1m'] is not None for r in executions),'maximum_retention_confirmed':False,'maximum_span_confirmed':False,'older_probe_or_boundary_request_performed':False,'blocking_reason':'supplier automated access restriction found after first small request; no prior permission found; no more chart requests','maintainer_source_evidence':[{'url':'https://github.com/ranaroussi/yfinance/blob/main/tests/test_price_repair.py','local':'rawresponses/yfinance_test_retention.body','line':121,'hint':'1m fetch max7days withinlast30'},{'url':'https://github.com/ranaroussi/yfinance/blob/main/yfinance/scrapers/history.py','local':'rawresponses/yfinance_history.body','line':232,'hint':'1m default range8days'}],'not_assumed':'generic60dayintraday retention is not applied to1m','fixed_full_evaluation_range':['2026-09-17','2026-10-07'],'proposed_chunks_if_ever_supplier_approved':[['2026-09-16','2026-09-23'],['2026-09-23','2026-09-30'],['2026-09-30','2026-10-07'],['2026-10-07','2026-10-08']],'proposed_scope':'one prior session for initial completed30minute lookback and evaluation; chunks are untested and period2 exclusive','daily_requested_range':[request_start,'2026-10-07 exclusive']})
 errors=[{'stage':'initial_sandbox_probe','type':'DNS_URLError','url':pm['url'],'message':'[Errno8] nodename nor servname provided, or not known','captured_body':False,'resolution':'approved ordinary network escalation; same small public request then HTTP200','not_security_bypass':True},{'stage':'supplier_policy','type':'policy_block','message':'automated Yahoo access requires prior permission; bulk and retention limit experiments stopped'},{'stage':'asof_certification','type':'historical_availability_unknown','message':'current retrieval is observed, original historical received_at/published_at is unknown; no verified timely inputs'},{'stage':'officialclose','type':'official_price_missing','message':'No vendor daily close or certified exchange closing auction series collected; no proxy substitution'}]
 jl('errors.jsonl',errors)
 counts={'execution':dict(collections.Counter(r['status'] for r in executions)),'close':dict(collections.Counter(r['status'] for r in closes)),'input_minute_returned_regular_rows':len(bars),'input_minute_source_null_rows':sum(r['status']=='missing' for r in bars),'input_minute_candidate_rows':sum(r['status']=='unverified' for r in bars),'input_daily_rows':0,'daily_warmup_required_cells':1800,'daily_warmup_missing_cells':1800,'daily_history_requested_cells':len(daily_missing),'asof_symbol_round_records':len(asofs),'asof_rounds':len(rounds),'asof_verified_eligible_input_rows':0,'asof_round_symbol_30minute_candidate_lookback_complete':sum(r['candidate_count']==30 for r in asofs),'expected_minute_lookback_references':len(asofs)*30,'candidate_minute_lookback_references':sum(r['candidate_count'] for r in asofs),'missing_minute_lookback_references':sum(r['missing_count'] for r in asofs),'price_substitutions':0,'official_close_verified_cells':0,'organizer_feed_verified_cells':0}
 for part in ('execution','close'):
  for state in ('success','missing','unverified'):counts[part].setdefault(state,0)
 js('manifest.json',{'schema_version':'1.0','dataset_state':'BLOCKED_PARTIAL_PROBE_NOT_COLLECTION_COMPLETE','created_at_utc':now,'root':str(ROOT),'evaluation_dates':sessions,'symbols':syms,'expected_execution_cells':3150,'expected_close_cells':450,'counts':counts,'input_daily_warmup_start':request_start,'input_daily_warmup_end':'2026-09-16','input_daily_warmup_sessions':60,'collection_scope_observed':'AAPL Oct6/7 1m only; remaining symbols/sessions and all daily prices not collected','data_stores':{'evaluation':'evaluation_future_pricestore/','input':'inputstore/','raw':'rawresponses/'},'schema':'schema.json','independent_validator':'validate_independent.py','policy_review':'source_metadata/policy_review.json','current_access_vs_historical_availability':'network200 observed for probe; at-time availability unknown for every historical input','feed_match':'unknown for every candidate; no organizer feed provided','adjustments':'client adjustment/repair off; supplier adjustment unknown; events preserved for request only','official_session_close_times':'NYSE scheduled close times mapped; prices unavailable and not substituted','sha256_manifest':'sha256_manifest.json','sha256_manifest_excludes':['sha256_manifest.json','SHA256SUMS'],'no_models_trained_or_run':True,'no_trading_accounts_or_submissions':True})
 # Schema is generated directly from normalized row structure; validator supplies semantic checks.
 tables={'evaluation_execution':executions,'evaluation_sessionclose':closes,'input_minute_unverified':bars,'asof':asofs,'round_schedule':rounds}
 schemas={}
 for name,rows in tables.items():
  props={}
  for key in rows[0]:
   vals=[r[key] for r in rows];types=set()
   for v in vals:
    types.add('null' if v is None else 'boolean' if isinstance(v,bool) else 'integer' if isinstance(v,int) else 'number' if isinstance(v,float) else 'array' if isinstance(v,list) else 'object' if isinstance(v,dict) else 'string')
   props[key]={'type':sorted(types)}
  schemas[name]={'type':'object','additionalProperties':False,'required':list(props),'properties':props}
 js('schema.json',{'$schema':'https://json-schema.org/draft/2020-12/schema','title':'ICAIF fixed15session collection evidence schema','$defs':schemas,'status_semantics':{'success':'obtained exact required observation with certified required semantics and source permission; none in this run','unverified':'actual returned numeric candidate but timestamp semantics, feed, adjustments, permission or historical availability unresolved','missing':'required observation not obtained; nullable prices remain null'},'input_availability_evidence_grades':{'observed':'current request receipt timestamp and returned fields only','derived':'UnixUTC toET, bar_end=start+1m, strict completion ordering','assumed':'none used for provider delay','unknown':'original publication/receipt, safe cutoff, supplier adjustment and exactfeed'}})
 print(json.dumps(counts,indent=2));print('warmup',warmup[0],warmup[-1]);print('root',ROOT)
if __name__=='__main__':main()
