"""Independent stdlib raw/normalized audit. Imports no collector, normalizer or producer.
Offline only; saved user-run files are read-only. Writes reports solely under ROOT/validation.
"""
import collections,csv,datetime as dt,decimal,hashlib,json,math,pathlib,re
from zoneinfo import ZoneInfo
R=pathlib.Path(__file__).resolve().parent;RUN=R/'twelvedata_user_runs/20261008T081847404121Z_collect';OUT=R/'validation/bulk_actual';OUT.mkdir(parents=True,exist_ok=True)
ET=ZoneInfo('America/New_York');UTC=dt.timezone.utc;D=decimal.Decimal
checks=[];failures=[]
def check(name,valid,detail=None):
 checks.append({'check':name,'pass':bool(valid),'detail':detail})
 if not valid:failures.append(name)
def load(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:
  for line in f:
   if line.strip():yield json.loads(line)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def num(s,volume=False):
 try:
  x=D(str(s));return x.is_finite() and (x>=0 and x==x.to_integral_value() if volume else x>0)
 except Exception:return False
universe=load(R/'rawresponses/official_universe.body');symbols=[s for group in universe['sectors'].values() for s in group]
cal={x['session_date']:x for x in csv.DictReader((R/'tradingcalendar.csv').open())};basis=load(R/'calendar_basis.json');holiday=set(basis['holiday_dates_2026'])
days=[];d=dt.date(2026,6,23)
while d<=dt.date(2026,10,7):
 if d.weekday()<5 and str(d) not in holiday:days.append(str(d))
 d+=dt.timedelta(days=1)
evaldays=[d for d in days if d>='2026-09-17'];minute_days=['2026-09-16']+evaldays;warmup=days[:60]
check('calendar75daily_15fixed_eval_30officialsymbols',len(days)==75 and len(evaldays)==15 and len(symbols)==len(set(symbols))==30 and all(d in cal for d in days) and basis['evaluation_sessions']==evaldays)
schedule=load(R/'rawresponses/official_schedule.body')['rounds'][:7];timing={i+1:(dt.datetime.fromisoformat(x['execution_time']).astimezone(ET).time(),dt.datetime.fromisoformat(x['deadline']).astimezone(ET).time()) for i,x in enumerate(schedule)}
expected_specs=[]
for s in symbols:
 for i,ch in enumerate([minute_days[:8],minute_days[8:]]):expected_specs.append({'label':f'{s}_chunk{i}_1min','endpoint':'time_series','params':{'symbol':s,'country':'United States','interval':'1min','timezone':'America/New_York','prepost':'false','adjust':'none','order':'asc','outputsize':5000,'format':'JSON','start_date':ch[0]+'T09:30:00','end_date':ch[-1]+'T15:59:00'}})
 expected_specs.append({'label':f'{s}_warmup_1day','endpoint':'time_series','params':{'symbol':s,'country':'United States','interval':'1day','timezone':'America/New_York','prepost':'false','adjust':'none','order':'asc','outputsize':5000,'format':'JSON','start_date':'2026-06-23','end_date':'2026-10-08'}})
plan=load(RUN/'request_plan.json');check('exact90_plan_no_credentials_params',plan['requests']==expected_specs and all(not {'apikey','api_key','token','authorization'}&set(x['params']) for x in expected_specs))
raw_seal=load(RUN/'raw_integrity_manifest.json');delivery_seal=load(RUN/'delivery_SHA256.json')
for title,seal in [('raw',raw_seal),('delivery',delivery_seal)]:
 bad=[n for n,h in seal['files'].items() if not (RUN/n).is_file() or sha(RUN/n)!=h];check(title+'_SHA256_all_files',not bad,{'files':len(seal['files']),'mismatch':bad})
check('deliveryseal_all200files_except_self',set(delivery_seal['files'])=={str(p.relative_to(RUN)) for p in RUN.rglob('*') if p.is_file() and p.name!='delivery_SHA256.json'})
raw_minute={};raw_daily={};missing=[];raw_extras=[];req_reports=[];errors=[];metadata={};received_times=[];duplicate_count=0
for spec in expected_specs:
 label=spec['label'];md=load(RUN/(label+'.metadata.json'));body=load(RUN/(label+'.body'));p=spec['params'];meta=body.get('meta',{});values=body.get('values',[]);metadata[label]=md;received_times.append(md['received_at_utc'])
 errs=[]
 if md.get('label')!=label or md.get('endpoint')!='time_series' or md.get('params')!=p or md.get('http_status')!=200 or md.get('secret_echo_redacted') or md.get('body_sha256')!=sha(RUN/(label+'.body')):errs.append('request_HTTP_hash_metadata')
 if body.get('status')!='ok' or not isinstance(values,list):errs.append('API_values_status');values=[]
 if any(meta.get(k)!=v for k,v in [('symbol',p['symbol']),('interval',p['interval']),('currency','USD'),('exchange_timezone','America/New_York'),('type','Common Stock')]) or meta.get('exchange') not in ('NYSE','NASDAQ') or not meta.get('mic_code'):errs.append('source_symbol_timezone_listing')
 if p['interval']=='1min':
  lo=p['start_date'][:10];hi=p['end_date'][:10];target=[]
  for day in minute_days:
   if lo<=day<=hi:
    t=dt.datetime.fromisoformat(cal[day]['open_et']);end=dt.datetime.fromisoformat(cal[day]['close_et'])
    while t<end:target.append(t.strftime('%Y-%m-%d %H:%M:%S'));t+=dt.timedelta(minutes=1)
 else:target=days
 expected=set(target);labels=[]
 for i,row in enumerate(values):
  labeltime=row.get('datetime');labels.append(labeltime)
  if p['interval']=='1day' and labeltime=='2026-10-08':raw_extras.append({'request':label,'row_index':i,'label':labeltime});continue
  if not isinstance(labeltime,str) or labeltime not in expected:errs.append('invalid_or_out_of_exact_datetime');continue
  if not all(isinstance(row.get(k),str) and num(row[k]) for k in ['open','high','low','close']) or not isinstance(row.get('volume'),str) or not num(row['volume'],True):errs.append('invalid_OHLCV');continue
  o,h,l,c=[D(row[k]) for k in ['open','high','low','close']]
  if not l<=min(o,c)<=max(o,c)<=h:errs.append('OHLC_order');continue
  key=(p['symbol'],labeltime);store=raw_minute if p['interval']=='1min' else raw_daily
  if key in store:errs.append('duplicate_exact_symbol_label');duplicate_count+=1
  store[key]=(row,label+'.body',i,meta)
 if len(labels)!=len(set(labels)) or labels!=sorted(labels):errs.append('duplicates_or_nonmonotonic')
 misses=sorted(expected-set(labels))
 for t in misses:
  te=dt.datetime.fromisoformat(t).replace(tzinfo=ET) if p['interval']=='1min' else None
  missing.append({'request':label,'symbol':p['symbol'],'interval':p['interval'],'source_exact_target':t,'session_date':t[:10],'ET':te.isoformat() if te else None,'UTC':te.astimezone(UTC).isoformat() if te else None,'reason':'not present in actual raw response; no substitution'})
 errors.extend({'request':label,'error':e} for e in sorted(set(errs)))
 req_reports.append({'label':label,'rows':len(values),'expected':len(target),'missing':misses,'errors':sorted(set(errs)),'source_status':'partial_missing' if misses and not errs else 'invalid' if errs else 'success'})
check('all90_actual_source_metadata_OHLCV_monotonicity',not errors,errors[:20]);check('zero_raw_duplicate_symbol_timestamp',duplicate_count==0)
check('187200minute_targets_and2250daily_labels',len(raw_minute)+sum(x['interval']=='1min' for x in missing)==187200 and len(raw_daily)==2250)
check('chunk_boundaries_no_overlap_with_Sep16',all(x['expected']==3120 for x in req_reports if '_1min' in x['label']) and all((s,'2026-09-16 15:30:00') in raw_minute and (s,'2026-09-16 15:59:00') in raw_minute for s in symbols))
stored_audit=load(RUN/'raw_validation_result.json');stored_by={x['label']:x for x in stored_audit['request_validations']};ledger=load(RUN/'bulk_manifest.json')['request_ledger']
check('stored_raw_validation_matches_independent',all(stored_by[x['label']]['missing_labels']==x['missing'] and stored_by[x['label']]['rows']==x['rows'] and stored_by[x['label']]['structural_valid']==(x['source_status']=='success') and (stored_by[x['label']]['errors']==['missing_expected_cells'] if x['source_status']=='partial_missing' else not stored_by[x['label']]['errors']) for x in req_reports))
check('stored_request_status_counts_match',collections.Counter(x['source_status'] for x in req_reports)==collections.Counter(x['source_validation_status'] for x in ledger))
# Full normalized OHLCV audit streams rows and checks exact raw strings and timezone conversion.
normalized_stats={};key_shapes={};templates={};report_map={x['label']:x for x in req_reports}
for kind,store in [('minute',raw_minute),('daily',raw_daily)]:
 seen=set();bad=[];shape=None;timeprev=None
 for n,x in enumerate(rows(RUN/f'inputstore/{kind}_ohlcv.jsonl')):
  shape=shape or set(x)
  if n==0:templates[kind]=x
  key=(x['symbol'],x['original_datetime']);rawrow=store.get(key)
  if set(x)!=shape or key in seen or rawrow is None:bad.append((n,'schema_or_exact_key'));continue
  seen.add(key);rr,response,index,meta=rawrow
  if x['original_ohlcv_strings']!={k:rr[k] for k in ['open','high','low','close','volume']} or x['source_response']!=response or x['source_row_index']!=index or x['source_meta']!=meta or any(x[k]!=float(rr[k]) for k in ['open','high','low','close','volume']):bad.append((n,'raw_price_or_metadata_mapping'))
  if x['source_request_range_complete']!=(report_map[response[:-5]]['source_status']=='success'):bad.append((n,'source_range_flag'))
  if x['status']!='success' or x['source_validation_status']!='success' or not x['ohlcv_integrity_verified'] or not x['source_request_hash_verified'] or x['adjustment_requested']!='none':bad.append((n,'source_status_or_adjustnone'))
  if x['available_at_verified'] or x['source_published_at'] is not None or x['historical_received_at'] is not None or x['safe_earliest_cutoff_utc'] is not None or x['availability_evidence_grade']!='unknown':bad.append((n,'unsupported_historical_availability'))
  if kind=='minute':
   t=dt.datetime.fromisoformat(rr['datetime']).replace(tzinfo=ET)
   if x['bar_start_et']!=t.isoformat() or x['bar_start_utc']!=t.astimezone(UTC).isoformat() or x['bar_end_et']!=(t+dt.timedelta(minutes=1)).isoformat() or t.utcoffset()!=dt.timedelta(hours=-4):bad.append((n,'ET_UTC_DST_minute_semantics'))
  else:
   if x['bar_start_et'] is not None or x['bar_start_utc'] is not None or x['source_date_label']!=rr['datetime'] or x['bar_end_et']!=cal[rr['datetime']]['close_et']:bad.append((n,'date_only_not_epoch_or_close_calendar'))
  order=(x['original_datetime'],x['symbol'])
  if timeprev and order<timeprev:bad.append((n,'normalized_order'))
  timeprev=order
 check('full_normalized_'+kind+'_schema_price_provenance_timezone',not bad and seen==set(store),{'rows':len(seen),'errors':bad[:10]});normalized_stats[kind]=len(seen);key_shapes[kind]=sorted(shape)
# Reconstruct official round times and each exact execution cell, independent of generated schedule.
execution=list(rows(RUN/'evaluation_future_pricestore/exactexecutionpanel.jsonl'));seen=set();bad=[];exec_missing=[];sample=[]
for x in execution:
 day=x['round_id'][5:15];number=int(x['round_id'].split('-r')[-1]);t=dt.datetime.combine(dt.date.fromisoformat(day),timing[number][0],ET);key=(day,number,x['symbol']);source=raw_minute.get((x['symbol'],t.strftime('%Y-%m-%d %H:%M:%S')));seen.add(key)
 if x['execution_et']!=t.isoformat() or x['execution_utc']!=t.astimezone(UTC).isoformat() or x['organizer_feed_match']!='unknown' or x['organizer_feed_match_verified'] or x['auction_verified'] or x['price_substituted']:bad.append((key,'time_feed_or_substitution'))
 if source:
  rr,filename,index,meta=source
  if x['source_original_OPEN_string']!=rr['open'] or x['price_open_1m']!=float(rr['open']) or x['source_response']!=filename or x['source_row_index']!=index or not x['exact_symbol_minute_match'] or x['source_validation_status']!='success':bad.append((key,'exact_OPEN_source_index'))
  if (day,number) in [(evaldays[0],1),(evaldays[-1],7)]:sample.append({'symbol':x['symbol'],'ET':t.isoformat(),'UTC':t.astimezone(UTC).isoformat(),'OPEN_original':rr['open'],'source':filename,'row_index':index})
 else:
  if x['price_open_1m'] is not None or x['source_original_OPEN_string'] is not None or x['exact_symbol_minute_match'] or x['source_validation_status']!='missing':bad.append((key,'missing_replaced'))
  exec_missing.append({'symbol':x['symbol'],'round_id':x['round_id'],'ET':t.isoformat(),'UTC':t.astimezone(UTC).isoformat(),'reason':'raw exact minute absent'})
check('all3150_exact_OPEN_official_times_domain_no_substitution',not bad and len(execution)==len(seen)==3150 and seen=={(d,n,s) for d in evaldays for n in range(1,8) for s in symbols},bad[:10])
closes=list(rows(RUN/'evaluation_future_pricestore/sessionclosepanel.jsonl'));seen=set();bad=[]
for x in closes:
 key=(x['symbol'],x['session_date']);seen.add(key);rr,filename,index,meta=raw_daily[key]
 if x['source_original_close_string']!=rr['close'] or x['vendor_session_close']!=float(rr['close']) or x['source_daily_datetime_original']!=x['session_date'] or x['source_response']!=filename or x['source_row_index']!=index or x['official_session_close_et']!=cal[x['session_date']]['close_et'] or x['source_field']!='time_series1day.close':bad.append((key,'source_close_date_calendar_mapping'))
 if not x['source_sessionclose_eligible'] or x['source_validation_status']!='success' or not x['session_date_close_mapping_verified'] or x['official_close_verified'] or x['primary_exchange_auction_verified'] or x['organizer_feed_match']!='unknown' or x['price_substituted'] or x['EOD_evaluation_use_approved'] or x['quarantined_eod_close'] is not None:bad.append((key,'source_vs_official_or_EOD'))
check('all450_vendor_dailyclose_date_mapping_independent_from_auction',not bad and len(closes)==len(seen)==450 and seen=={(s,d) for s in symbols for d in evaldays},bad[:10])
# Derive each last30 and prior60 from scheduled trading minutes; verify no evaluation-day daily rows enter inputs.
asof=list(rows(RUN/'inputstore/asofmanifest.jsonl'));bad=[];asof_missing=[];input_minute_keys=set();input_daily_keys=set();reference_count=0
for x in asof:
 day=x['round_id'][5:15];number=int(x['round_id'].split('-r')[-1]);cut=dt.datetime.combine(dt.date.fromisoformat(day),timing[number][1],ET);idx=days.index(day);prior=days[idx-1];possible=[]
 for dd in [prior,day]:
  t=dt.datetime.fromisoformat(cal[dd]['open_et']);end=dt.datetime.fromisoformat(cal[dd]['close_et'])
  while t<end:
   if t+dt.timedelta(minutes=1)<cut:possible.append(t)
   t+=dt.timedelta(minutes=1)
 target=possible[-30:];observed=[t for t in target if (x['symbol'],t.strftime('%Y-%m-%d %H:%M:%S')) in raw_minute];misses=[t.isoformat() for t in target if t not in observed];ds=days[idx-60:idx];input_minute_keys.update((x['symbol'],t.strftime('%Y-%m-%d %H:%M:%S')) for t in observed);input_daily_keys.update((x['symbol'],dd) for dd in ds);reference_count+=len(observed)
 if x['cutoff_utc_exclusive']!=cut.astimezone(UTC).isoformat() or x['expected_minute_starts_et']!=[t.isoformat() for t in target] or x['candidate_bar_starts_utc']!=[t.astimezone(UTC).isoformat() for t in observed] or x['minute_missing_count']!=len(misses) or x['completed_candidate_count']!=len(observed) or x['daily_target_dates']!=ds or x['daily_candidate_count']!=60 or any(dd>=day for dd in ds):bad.append((x['round_id'],x['symbol'],'targets_or_causal_completion'))
 if x['actual_available_at_verified'] or x['safe_earliest_cutoff_utc'] is not None or x['verified_eligible_count']!=0 or x['daily_verified_eligible_count']!=0:bad.append((x['round_id'],x['symbol'],'availability_promoted'))
 if misses:asof_missing.append({'round_id':x['round_id'],'symbol':x['symbol'],'cutoff_ET':cut.isoformat(),'missing_count':len(misses),'exact_missing_bar_starts_ET':misses})
check('all3150_asof_exact_prior60_last30_strict_cutoff_no_same_day_daily',not bad and len(asof)==3150 and len({(x['round_id'],x['symbol']) for x in asof})==3150,bad[:10])
check('all3150_initial_60daily_complete_no_future_daily',len(input_daily_keys)==2220 and all(key in raw_daily for key in input_daily_keys) and max(d for s,d in input_daily_keys)=='2026-10-06')
check('900_initial_Sep16_last30_complete',sum((s,f'2026-09-16 15:{m:02d}:00') in raw_minute for s in symbols for m in range(30,60))==900)
summary=load(RUN/'normalization_summary.json');bulk=load(RUN/'bulk_manifest.json');stage=load(RUN/'stage_result.json')
counts={'requests':dict(collections.Counter(x['source_status'] for x in req_reports)),'execution':{'success':3150-len(exec_missing),'missing':len(exec_missing)},'source_sessionclose':{'success':450,'missing':0},'minute_expected':187200,'minute_observed':len(raw_minute),'minute_missing':len([x for x in missing if x['interval']=='1min']),'daily_expected':2250,'daily_observed':len(raw_daily),'daily_missing':0,'initial60_warmup_daily':sum(d in warmup for s,d in raw_daily),'initial_Sep16_last30':900,'asof_records':len(asof),'complete30minute_asof_records':3150-len(asof_missing),'incomplete30minute_asof_records':len(asof_missing),'missing_minute_asof_references':94500-reference_count,'input_minute_distinct_targeted_candidates':len(input_minute_keys),'input_daily_prior_session_union':len(input_daily_keys),'historical_available_at_verified':0,'price_substitutions':0,'official_auction_verified':0,'organizer_feed_verified':0}
check('stored_summary_stage_bulk_counts_and_readiness_honest',summary['minute_rows']==counts['minute_observed'] and summary['daily_rows']==2250 and summary['source_status_counts']['execution']==counts['execution'] and summary['source_status_counts']['sessionclose']==counts['source_sessionclose'] and bulk['request_status_counts']['success']==counts['requests']['success'] and bulk['request_status_counts']['partial_missing']==counts['requests']['partial_missing'] and stage['requests_attempted']==90 and not stage['source_collection_complete'] and not stage['collection_complete'] and not stage['historical_available_at_verified'] and bulk['EOD_candidates_used']==0)
# Standalone schema: manually defined critical types plus full consistent key-shape checking above.
schema={'$schema':'https://json-schema.org/draft/2020-12/schema','scope':'verified bulk source records; official/availability independent','definitions':{'minute':{'required':key_shapes['minute'],'raw_price_fields_type':'string in original_ohlcv_strings','datetime_semantics':'barstartAmerica/New_York;ET/UTCderived'},'daily':{'required':key_shapes['daily'],'datetime_semantics':'date-onlylabel;bar_startnullable;calendarclose derived'},'execution':{'required':list(execution[0]),'price_fields':['price_open_1m','source_original_OPEN_string'],'source_validation_status':['success','missing'],'organizer_feed_match':['unknown']},'sessionclose':{'required':list(closes[0]),'source_validation_status':['success'],'official_close_verified':[False]},'asof':{'required':list(asof[0]),'actual_available_at_verified':[False],'safe_earliest_cutoff_utc':[None]}}}
for name,data in [('execution',execution),('sessionclose',closes),('asof',asof)]:check('full_'+name+'_key_schema',all(set(x)==set(schema['definitions'][name]['required']) for x in data))
# Formal JSON Schema and independent recursive validation of every emitted row.
def primitive(v):return 'null' if v is None else 'boolean' if isinstance(v,bool) else 'integer' if isinstance(v,int) else 'number' if isinstance(v,float) else 'object' if isinstance(v,dict) else 'array' if isinstance(v,list) else 'string'
def object_schema(template):
    props={}
    nullable={'price_open_1m','source_original_datetime','source_response','source_original_OPEN_string','source_row_index'}
    for k,v in template.items():
        typ=primitive(v);props[k]={'type':[typ,'null'] if k in nullable and typ!='null' else typ}
        if k=='original_ohlcv_strings':props[k]={'type':'object','required':['open','high','low','close','volume'],'properties':{q:{'type':'string'} for q in ['open','high','low','close','volume']},'additionalProperties':False}
        if k in ['available_at_verified','actual_available_at_verified','organizer_feed_match_verified','auction_verified','official_close_verified','primary_exchange_auction_verified','EOD_evaluation_use_approved','price_substituted']:props[k]['const']=False
        if k=='organizer_feed_match':props[k]['const']='unknown'
        if k=='source_validation_status':props[k]['enum']=['success','missing']
    return {'type':'object','required':sorted(template),'properties':props,'additionalProperties':False}
formal={'$schema':'https://json-schema.org/draft/2020-12/schema','$defs':{name:object_schema(template) for name,template in [('minute',templates['minute']),('daily',templates['daily']),('execution',execution[0]),('sessionclose',closes[0]),('asof',asof[0])]}}
def schema_ok(value,spec):
    typ=primitive(value);allowed=spec['type'];allowed=allowed if isinstance(allowed,list) else [allowed]
    if typ not in allowed and not (typ=='integer' and 'number' in allowed):return False
    if 'const' in spec and value!=spec['const']:return False
    if 'enum' in spec and value not in spec['enum']:return False
    if typ=='object':
        if any(k not in value for k in spec.get('required',[])):return False
        if spec.get('additionalProperties') is False and set(value)-set(spec['properties']):return False
        return all(schema_ok(v,spec['properties'][k]) for k,v in value.items() if k in spec.get('properties',{}))
    return True
for name,path in [('minute','inputstore/minute_ohlcv.jsonl'),('daily','inputstore/daily_ohlcv.jsonl'),('execution','evaluation_future_pricestore/exactexecutionpanel.jsonl'),('sessionclose','evaluation_future_pricestore/sessionclosepanel.jsonl'),('asof','inputstore/asofmanifest.jsonl')]:
    schema_bad=[i for i,row in enumerate(rows(RUN/path)) if not schema_ok(row,formal['$defs'][name])]
    check('formal_JSON_schema_'+name+'_all_rows',not schema_bad,{'bad_rows':schema_bad[:10]})
schema=formal
with (OUT/'missing_minute_cells.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['request','symbol','interval','source_exact_target','session_date','ET','UTC','reason']);w.writeheader();w.writerows(missing)
with (OUT/'minute_coverage_by_symbol_date.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['symbol','session_date','expected','observed','missing'])
 observed=collections.Counter((s,t[:10]) for s,t in raw_minute)
 for s in symbols:
  for d in minute_days:w.writerow([s,d,390,observed[(s,d)],390-observed[(s,d)]])
for name,value in [('execution_missing.json',exec_missing),('asof_missing_records.json',asof_missing),('request_coverage.json',req_reports),('schema_verified_bulk.json',schema),('source_price_samples.json',sample)]:
 (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
result={'verified_at_utc':dt.datetime.now(UTC).isoformat(),'validator':'independent stdlib; no collector/normalizer imports; raw and output full scan','run':str(RUN.relative_to(R)),'status':'PASS' if not failures else 'FAIL','checks':checks,'check_count':len(checks),'failures':failures,'counts':counts,'missing_minutes_by_symbol':dict(collections.Counter(x['symbol'] for x in missing)),'missing_minutes_by_date':dict(sorted(collections.Counter(x['session_date'] for x in missing).items())),'execution_missing':exec_missing,'collection_first_received_UTC':min(received_times),'collection_last_received_UTC':max(received_times),'raw_integrity_manifest_sha256':sha(RUN/'raw_integrity_manifest.json'),'delivery_manifest_sha256':sha(RUN/'delivery_SHA256.json'),'raw_run_files_unchanged':not failures,'source_prices_verified':True if not failures else False,'full3150_execution_ready':not exec_missing,'full30minute_inputs_ready':not asof_missing,'model_point_in_time_ready':False,'officialauction_or_organizer_match':'unknown','EOD_quarantine_retained':True,'network_requests':0,'credentials_read':0,'scope_limits':['No original per-bar publication or historical receipt observations','No original-vintage or adjustment/corporateaction independent certification','No organizerfeed or closingauction comparison feed','Scheduledcalendar evidence; no independent unexpectedhalt audit']}
(OUT/'independent_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['status','check_count','failures','counts','missing_minutes_by_symbol','missing_minutes_by_date','execution_missing','raw_integrity_manifest_sha256','delivery_manifest_sha256']},ensure_ascii=False,indent=2))
raise SystemExit(0 if not failures else 1)
