"""Offline normalization into EACH user-run folder; never modifies baseline stores.
Retains original string prices and exact vendor timestamps; no filling/resampling.
"""
import datetime as dt,json,math,pathlib,csv
from zoneinfo import ZoneInfo
ET=ZoneInfo('America/New_York');UTC=dt.timezone.utc;ROOT=pathlib.Path(__file__).resolve().parent

def normalize(run,validated_labels=None):
 if validated_labels is None:raise ValueError("Raw-validated label scope required; use collector finalization")
 run=pathlib.Path(run).resolve()
 if ROOT not in run.parents:raise ValueError('Output outside independent folder')
 def write(name,obj):
  p=run/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2)+'\n')
 def lines(name,data):
  p=run/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in data))
 def num(v):
  try:return float(v) if v is not None and math.isfinite(float(v)) else None
  except (TypeError,ValueError):return None
 calendar={r['session_date']:r for r in csv.DictReader((ROOT/'tradingcalendar.csv').open())}
 minutes=[];daily=[];eods=[];excluded=[];errors=[];minute_meta_ok=True
 for mf in sorted(run.glob('*.metadata.json')):
  md=json.loads(mf.read_text());bf=mf.with_name(mf.name.replace('.metadata.json','.body'))
  if md['endpoint']!='eod' and md['label'] not in validated_labels:
   excluded.append({'source_response':bf.name,'reason':'source validation failure; raw preserved, no replacement'});continue
  try:j=json.loads(bf.read_bytes())
  except Exception:errors.append({'source':bf.name,'error':'not_json'});continue
  if md['http_status']!=200 or j.get('status')=='error':errors.append({'source':bf.name,'error':'HTTP_or_API_error','http':md['http_status']});continue
  req=md['params'];sym=req['symbol']
  if md['endpoint']=='eod':
   epoch=j.get('timestamp');epoch_et=None
   try:epoch_et=dt.datetime.fromtimestamp(int(epoch),UTC).astimezone(ET).isoformat() if epoch is not None else None
   except (ValueError,TypeError,OverflowError):pass
   eods.append({'source_epoch_timestamp_original':epoch,'interpreted_epoch_ET':epoch_et,'epoch_semantics':'unknown; notdefinedinpublicEODschema','epoch_session_date_conflict':bool(epoch_et and epoch_et[:10]!=req['date']),'evaluation_use_approved':False,'quarantine_reason':'EOD timestamp meaning/dateambiguity unresolved; neverusedasexecutionorclosevaluation','symbol':sym,'requested_session_date':req['date'],'source_datetime':j.get('datetime'),'source_symbol':j.get('symbol'),'vendor_session_close':num(j.get('close')),'original_close_string':j.get('close'),'source_response':bf.name,'source_field':'close','session_date_close_mapping_verified':j.get('datetime')==req['date'] and j.get('symbol')==sym,'prepost_requested':False,'adjustment_status':'endpoint_adjustment_not_documented; do not assume matches adjustnone time_series','official_close_verified':False,'primary_exchange_auction_verified':False,'organizer_feed_match':'unknown','collected_at_utc':md['received_at_utc']});continue
  interval=req['interval'];meta=j.get('meta',{})
  valid=meta.get('symbol')==sym and meta.get('exchange_timezone')=='America/New_York' and meta.get('interval')==interval
  if interval=='1min':minute_meta_ok &= valid
  if not valid:errors.append({'source':bf.name,'error':'symbol_timezone_interval_mismatch'});continue
  for idx,row in enumerate(j.get('values',[])):
   original=row.get('datetime');values={k:num(row.get(k)) for k in ['open','high','low','close','volume']}
   t=dt.datetime.fromisoformat(original).replace(tzinfo=ET)
   if interval=='1min':end=t+dt.timedelta(minutes=1)
   else:end=dt.datetime.fromisoformat(calendar[str(t.date())]['close_et']) if str(t.date()) in calendar else None
   complete=all(v is not None for v in values.values())
   integrity=complete and values['low']<=min(values['open'],values['close'])<=max(values['open'],values['close'])<=values['high'] and all(values[k]>0 for k in ['open','high','low','close']) and values['volume']>=0
   r={'symbol':sym,'session_date':t.date().isoformat(),'interval':interval,'original_datetime':original,'original_ohlcv_strings':{k:row.get(k) for k in values},'bar_start_et':t.isoformat(),'bar_start_utc':t.astimezone(UTC).isoformat(),'bar_end_et':end.isoformat() if end else None,'bar_end_utc':end.astimezone(UTC).isoformat() if end else None,'timestamp_semantics':'vendor documentation: bar opened at datetime','timestamp_evidence_grade':'observed_source_definition; derived_timezone_conversion','source':'Twelve Data','source_response':bf.name,'source_row_index':idx,'source_meta':meta,'adjustment_requested':req['adjust'],'adjustment_status':'provider_requested_none; response adjustment and corporate actions not independently certified','source_published_at':None,'historical_received_at':None,'collection_received_at_utc':md['received_at_utc'],'safe_earliest_cutoff_utc':None,'available_at_verified':False,'availability_evidence_grade':'unknown','vendor_publication_policy_url':'https://support.twelvedata.com/en/articles/9935903-us-equities-market-data','vendor_historical_release_hint':'after00:00ET next tradingday, general provider statement only; no perbar original receipt','feed_identity':'provider historical product; exactvenue/organizerfeed unknown','ohlcv_integrity_verified':integrity,'source_request_range_complete':validated_labels[md['label']]['source_range_complete'],'source_request_hash_verified':True,'source_validation_status':'success' if integrity else 'missing','status':'success' if integrity else 'missing','status_scope':'source OHLCV/metadata validation; independent of organizerfeed and historicalavailability','missing_reason':None if integrity else 'null_or_invalid_original_OHLCV',**values}
   if interval=='1min':
    if str(t.date()) in calendar and dt.datetime.fromisoformat(calendar[str(t.date())]['open_et'])<=t<dt.datetime.fromisoformat(calendar[str(t.date())]['close_et']):minutes.append(r)
    else:r['excluded_reason']='outside_regular_session';excluded.append(r)
   else:
    r['source_date_label']=original;r['interpreted_session_date']=original;r['bar_start_et']=None;r['bar_start_utc']=None;r['timestamp_semantics']='date-only exchange-localsessionlabel; sourceintradaystarttimeunknown'
    if original not in calendar:r['excluded_reason']='outsidecompletedcalendar target; rawpreserved';excluded.append(r)
    else:daily.append(r)
 def dedupe(data):
  seen={};conflicts=[]
  for r in data:
   key=(r['symbol'],r['interval'],r['original_datetime'])
   if key in seen:
    conflicts.append({'key':key,'duplicate_identical':r['original_ohlcv_strings']==seen[key]['original_ohlcv_strings'],'reason':'all duplicates reported; rawnotchanged'})
   else:seen[key]=r
  return sorted(seen.values(),key=lambda r:(r['original_datetime'],r['symbol'])),conflicts
 minutes,mc=dedupe(minutes);daily,dc=dedupe(daily)
 minute_map={(r['symbol'],r['bar_start_utc']):r for r in minutes if r['status']=='success'}
 manifest=json.loads((ROOT/'manifest.json').read_text());rounds=[json.loads(x) for x in (ROOT/'round_schedule.jsonl').read_text().splitlines()]
 panels=[];closepanel=[];asofs=[]
 baseline={(x['round_id'],x['symbol']):x for x in [json.loads(v) for v in (ROOT/'inputstore/asofmanifest.jsonl').read_text().splitlines()]}
 for round_ in rounds:
  cut=dt.datetime.fromisoformat(round_['decision_cutoff_utc_exclusive'])
  for sym in manifest['symbols']:
   r=minute_map.get((sym,round_['execution_utc']))
   panels.append({'round_id':round_['round_id'],'symbol':sym,'execution_utc':round_['execution_utc'],'execution_et':round_['execution_et'],'price_open_1m':r['open'] if r else None,'source_original_datetime':r['original_datetime'] if r else None,'source_response':r['source_response'] if r else None,'exact_symbol_minute_match':bool(r),'price_substituted':False,'status':'success' if r else 'missing','source_validation_status':'success' if r else 'missing','source_symbol_timezone_OHLCV_verified':bool(r),'source_range_complete':r['source_request_range_complete'] if r else False,'source_request_hash_verified':bool(r),'source_original_OPEN_string':r['original_ohlcv_strings']['open'] if r else None,'source_row_index':r['source_row_index'] if r else None,'source_exact_minute_OPEN_eligible':bool(r),'organizer_feed_match_verified':False,'status_scope':'source exactminuteOPEN validation only','organizer_feed_match':'unknown','auction_verified':False})
   # Use fixed original expected-lookback grid, never a nearest available replacement.
   expected=baseline[(round_['round_id'],sym)]
   expected_starts={dt.datetime.fromisoformat(t).astimezone(UTC).isoformat() for t in expected['expected_minute_starts_et']}
   prior=[x for x in minutes if x['symbol']==sym and x['status']=='success' and x['bar_start_utc'] in expected_starts and dt.datetime.fromisoformat(x['bar_end_utc'])<cut]
   asofs.append({'round_id':round_['round_id'],'symbol':sym,'cutoff_utc_exclusive':cut.isoformat(),'completed_candidate_count':len(prior),'minute_target_count':30,'minute_missing_count':30-len(prior),'expected_minute_starts_et':expected['expected_minute_starts_et'],'candidate_bar_starts_utc':[x['bar_start_utc'] for x in prior],'daily_target_dates':expected['expected_daily_session_dates'],'daily_target_count':60,'daily_candidate_count':sum(x['symbol']==sym and x['session_date'] in expected['expected_daily_session_dates'] and x['status']=='success' for x in daily),'last_candidate_bar_end_utc':prior[-1]['bar_end_utc'] if prior else None,'actual_available_at_verified':False,'safe_earliest_cutoff_utc':None,'verified_eligible_count':0,'input_store':'inputstore/','evaluation_future_store':'evaluation_future_pricestore/','daily_store':'inputstore/daily_ohlcv.jsonl','minute_store':'inputstore/minute_ohlcv.jsonl','daily_verified_eligible_count':0,'note':'completion ordering only; current historical fullmarket product is not a certificate of the contemporaneous real-time feed'})
 eodmap={(r['symbol'],r['requested_session_date']):r for r in eods} # quarantine lookup only; never valuation source
 dmap={(r['symbol'],r['session_date']):r for r in daily if r['status']=='success'}
 for d in manifest['evaluation_dates']:
  for sym in manifest['symbols']:
   e=eodmap.get((sym,d));b=dmap.get((sym,d))
   closepanel.append({'symbol':sym,'session_date':d,'official_session_close_et':calendar[d]['close_et'],'vendor_session_close':b['close'] if b else None,'quarantined_eod_close':e['vendor_session_close'] if e else None,'EOD_evaluation_use_approved':False,'vendor_daily_close':b['close'] if b else None,'source_reported_session_close':b['close'] if b else None,'source_response':b['source_response'] if b else None,'source_field':'time_series1day.close' if b else None,'session_date_close_mapping_verified':bool(b),'source_daily_datetime_original':b['original_datetime'] if b else None,'vendor_session_close_definition_url':'https://support.twelvedata.com/en/articles/6374888-why-close-and-ohlc-prices-can-differ','vendor_reported_official_EOD_definition':True,'daily_close_equals_eod_close':e['vendor_session_close']==b['close'] if e and b else None,'adjustment_comparison_certified':False,'official_close_verified':False,'primary_exchange_auction_verified':False,'organizer_feed_match':'unknown','price_substituted':False,'status':'success' if b else 'missing','source_validation_status':'success' if b else 'missing','source_symbol_timezone_OHLCV_verified':bool(b),'source_range_complete':b['source_request_range_complete'] if b else False,'source_request_hash_verified':bool(b),'source_original_close_string':b['original_ohlcv_strings']['close'] if b else None,'source_row_index':b['source_row_index'] if b else None,'source_sessionclose_eligible':bool(b),'organizer_feed_match_verified':False,'status_scope':'source daily sessionclose validation only'})
 lines('evaluation_future_pricestore/quarantined_EOD_candidates.jsonl',eods);lines('inputstore/minute_ohlcv.jsonl',minutes);lines('inputstore/daily_ohlcv.jsonl',daily);lines('inputstore/asofmanifest.jsonl',asofs);lines('evaluation_future_pricestore/exactexecutionpanel.jsonl',panels);lines('evaluation_future_pricestore/sessionclosepanel.jsonl',closepanel);lines('excluded_rows.jsonl',excluded);lines('normalization_errors.jsonl',errors)
 result={'minute_rows':len(minutes),'daily_rows':len(daily),'eod_rows':len(eods),'minute_symbol_timezone_interval_verified':bool(minute_meta_ok) and bool(minutes),'duplicate_value_conflicts':mc+dc,'candidate_exact_execution_cells':sum(r['price_open_1m'] is not None for r in panels),'vendor_session_close_cells':sum(r['vendor_session_close'] is not None for r in closepanel),'official_closing_auction_verified':0,'verified_historical_available_inputs':0,'price_substitutions':0,'schema_scope':'Twelve Data userrun rows; source strings and provider metadata retained. Baseline schema is not silently overwritten.'}
 result['source_status_counts']={name:{st:sum(x['source_validation_status']==st for x in data) for st in ['success','missing']} for name,data in [('execution',panels),('sessionclose',closepanel)]}
 result['source_validated_minute_rows']=len(minutes);result['source_validated_daily_rows']=len(daily);result['source_status_scope']='actual provider metadata/OHLCV/exactlabels, independent of organizerfeed or actualhistoricalavailability'
 write('normalization_summary.json',result);return result
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('run');args=p.parse_args()
 from collect_twelvedata_manual import requests_for
 from twelvedata_raw_validation import validate_run
 run=pathlib.Path(args.run);stage=json.loads((run/'request_plan.json').read_text())['stage'];audit=validate_run(run,requests_for(stage),stage)
 labels={x['label']:{'source_range_complete':x['structural_valid'],'raw_hash_verified':True} for x in audit['request_validations'] if audit['raw_hash_verified'] and x['endpoint']=='time_series' and (x['structural_valid'] or x.get('errors')==['missing_expected_cells'])}
 print(json.dumps(normalize(run,validated_labels=labels),indent=2))
