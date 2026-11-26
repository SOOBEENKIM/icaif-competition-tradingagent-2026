import json,pathlib
R=pathlib.Path(__file__).resolve().parent
p=R/'evaluation_future_pricestore/sessionclosepanel.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()]
for r in rows:r.update(vendor_session_close=None,vendor_session_close_definition=None,session_date_close_mapping_verified=False,primary_exchange_auction_verified=False)
p.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows))
s=json.loads((R/'schema.json').read_text());defs=s['$defs'];close=defs['evaluation_sessionclose'];close['required']+=['vendor_session_close','vendor_session_close_definition','session_date_close_mapping_verified','primary_exchange_auction_verified'];close['properties'].update(vendor_session_close={'type':['number','null']},vendor_session_close_definition={'type':['string','null']},session_date_close_mapping_verified={'type':'boolean'},primary_exchange_auction_verified={'type':'boolean'})
for schema in defs.values():
 for k,prop in schema['properties'].items():
  if k=='status':prop['type']='string';prop['enum']=['success','missing','unverified']
  if prop['type']==['null']:
   prop['type']=['integer','null'] if k in ('original_timestamp','source_original_timestamp','source_row_index','assumed_provider_delay_seconds') else ['number','null'] if k in ('source_reported_session_close','vendor_daily_close','official_closing_price') else ['string','null']
  if k=='price_open_1m':prop['type']=['number','null']
s['$defs']['input_daily_future']={'type':'object','additionalProperties':False,'required':['symbol','session_date','original_timestamp','official_bar_end_et','open','high','low','close','volume','adjclose','adjustment_status','source','source_response','source_published_at','historical_received_at','collection_received_at_utc','available_at_verified','safe_earliest_cutoff_utc','status'],'properties':{}}
for k in s['$defs']['input_daily_future']['required']:s['$defs']['input_daily_future']['properties'][k]={'type':['number','null'] if k in ['open','high','low','close','volume','adjclose'] else ['integer','null'] if k=='original_timestamp' else 'boolean' if k=='available_at_verified' else ['string','null']}
s['file_map']={'evaluation_execution':'evaluation_future_pricestore/exactexecutionpanel.jsonl','evaluation_sessionclose':'evaluation_future_pricestore/sessionclosepanel.jsonl','input_minute_unverified':'inputstore/minute/unverified_probe_ohlcv.jsonl','asof':'inputstore/asofmanifest.jsonl','round_schedule':'round_schedule.jsonl','input_daily_future':'no payload collected; inputstore/daily/STATUS.json'}
s['primary_keys']={'evaluation_execution':['symbol','execution_utc'],'evaluation_sessionclose':['symbol','session_date'],'input_minute_unverified':['symbol','original_timestamp'],'asof':['round_id','symbol']}
(R/'schema.json').write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n')
policy=json.loads((R/'source_metadata/policy_review.json').read_text());metadata=json.loads((R/'rawresponses/yahoo_terms.metadata.json').read_text());policy['yahoo'].update(supplier_terms_retrieved_at_utc=metadata['received_at_utc'],supplier_terms_section='1. Using the Services — Member conduct (subsection d), automated data access/collection bullet',supplier_terms_effective_date='not asserted; captured version and retrieval timestamp preserved')
(R/'source_metadata/policy_review.json').write_text(json.dumps(policy,ensure_ascii=False,indent=2)+'\n')
