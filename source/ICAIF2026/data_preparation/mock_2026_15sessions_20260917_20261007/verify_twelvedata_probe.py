"""Standalone offline cross-check of user-run raw probe; no keys, no network.
Writes separate verification files and never overwrites captured or normalized data.
"""
import collections,csv,datetime as dt,decimal,hashlib,json,pathlib
from zoneinfo import ZoneInfo
ROOT=pathlib.Path(__file__).resolve().parent
RUN=ROOT/'twelvedata_user_runs'/'20261008T065133752752Z_probe'
ET=ZoneInfo('America/New_York');UTC=dt.timezone.utc;D=decimal.Decimal

def load(name):return json.loads((RUN/name).read_text())
def lines(name):return [json.loads(x) for x in (RUN/name).read_text().splitlines() if x]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 rawfiles=sorted(RUN.glob('*.body'))+sorted(RUN.glob('*.metadata.json'))
 rawhash={p.name:sha(p) for p in rawfiles}
 labels=['AAPL_probe_1min','AAPL_probe_1day','AAPL_eod_2026-10-06','AAPL_eod_2026-10-07']
 raw={n:load(n+'.body') for n in labels};md={n:load(n+'.metadata.json') for n in labels}
 minutes=raw['AAPL_probe_1min'];daily=raw['AAPL_probe_1day'];meta=minutes['meta']
 checks={};warnings=[]
 checks['four_HTTP200']=all(md[n]['http_status']==200 for n in labels)
 checks['minute_symbol_interval_timezone']=meta['symbol']=='AAPL' and meta['interval']=='1min' and meta['exchange_timezone']=='America/New_York'
 normalized=lines('inputstore/minute_ohlcv.jsonl');nmap={r['original_datetime']:r for r in normalized}
 execution=lines('evaluation_future_pricestore/exactexecutionpanel.jsonl');emap={(r['symbol'],r['execution_et']):r for r in execution}
 bm={r['datetime']:r for r in minutes['values']};timestamps=[r['datetime'] for r in minutes['values']]
 checks['minute_monotonic_no_duplicates']=timestamps==sorted(timestamps) and len(timestamps)==len(set(timestamps))
 expected=[]
 for day in ['2026-10-06','2026-10-07']:
  start=dt.datetime.fromisoformat(day+'T09:30:00')
  expected += [(start+dt.timedelta(minutes=i)).strftime('%Y-%m-%d %H:%M:%S') for i in range(390)]
 checks['full_two_session780_exact_minute_grid']=set(timestamps)==set(expected) and len(timestamps)==780
 invalid=[];null=[];nfail=[]
 for r in minutes['values']:
  if any(r.get(k) is None for k in ['open','high','low','close','volume']):null.append(r['datetime']);continue
  try:
   o,h,l,c,v=[D(r[k]) for k in ['open','high','low','close','volume']]
   if not all(x.is_finite() for x in [o,h,l,c,v]) or min(o,h,l,c)<=0 or v<0 or not l<=min(o,c)<=max(o,c)<=h:invalid.append(r['datetime'])
  except decimal.InvalidOperation:invalid.append(r['datetime'])
  n=nmap.get(r['datetime'])
  if not n or n['original_ohlcv_strings']!={k:r[k] for k in ['open','high','low','close','volume']} or any(D(str(n[k]))!=D(r[k]) for k in ['open','high','low','close','volume']):nfail.append(r['datetime'])
 checks['minute_OHLCV_complete_integrity']=not invalid and not null
 checks['minute_normalized_original_strings_and_numeric_match']=not nfail and len(normalized)==780
 selected=[]
 for day in ['2026-10-06','2026-10-07']:
  for hour in range(9,16):
   original=f'{day} {hour:02d}:30:00';r=bm.get(original);t=dt.datetime.fromisoformat(original).replace(tzinfo=ET);n=emap.get(('AAPL',t.isoformat()))
   selected.append({'symbol':'AAPL','session_date':day,'round_number':hour-8,'original_datetime_string':original,'timestamp_timezone_from_response':'America/New_York','execution_et':t.isoformat(),'execution_utc':t.astimezone(UTC).isoformat(),'source_open_string':r['open'] if r else None,'normalized_open_matches':bool(r and n and D(str(n['price_open_1m']))==D(r['open']) and n['source_original_datetime']==original),'missing':not bool(r),'source_row_index':timestamps.index(original) if r else None,'source_response':'AAPL_probe_1min.body','requested_adjust':'none','provider_adjustment_independently_verified':False,'organizer_feed_match':'unknown','auction_match_verified':False})
 checks['14_exact_round_OPEN_raw_normalized_match']=len(selected)==14 and all(r['normalized_open_matches'] and not r['missing'] for r in selected)
 checks['ET_DST_and_UTC_roundtrip']=all(dt.datetime.fromisoformat(r['execution_et']).utcoffset()==dt.timedelta(hours=-4) and dt.datetime.fromisoformat(r['execution_et'])==dt.datetime.fromisoformat(r['execution_utc']) for r in selected)
 daily_map={r['datetime']:r for r in daily.get('values',[])};norm_daily={r['session_date']:r for r in lines('inputstore/daily_ohlcv.jsonl')}
 close_map={(r['symbol'],r['session_date']):r for r in lines('evaluation_future_pricestore/sessionclosepanel.jsonl')}
 closes=[]
 for day in ['2026-10-06','2026-10-07']:
  label='AAPL_eod_'+day;e=raw[label];b=daily_map.get(day);n=norm_daily.get(day);p=close_map.get(('AAPL',day));epoch=e.get('timestamp');epochdt=dt.datetime.fromtimestamp(epoch,UTC).astimezone(ET) if epoch is not None else None
  closes.append({'symbol':'AAPL','session_date':day,'official_session_close_et':day+'T16:00:00-04:00','official_session_close_utc':day+'T20:00:00+00:00','daily_close_original_string':b['close'] if b else None,'daily_OHLCV_obtained':bool(b),'daily_normalized_raw_match':bool(b and n and n['original_ohlcv_strings']=={k:b[k] for k in ['open','high','low','close','volume']}),'eod_close_original_string':e.get('close'),'eod_datetime_original':e.get('datetime'),'eod_epoch_original':epoch,'eod_epoch_et':epochdt.isoformat() if epochdt else None,'eod_epoch_utc':epochdt.astimezone(UTC).isoformat() if epochdt else None,'eod_date_label_matches_requested_session':e.get('datetime')==day and e.get('symbol')=='AAPL','eod_epoch_date_matches_requested_session':epochdt.date().isoformat()==day if epochdt else None,'eod_epoch_equals_official_close':epochdt==dt.datetime.fromisoformat(day+'T16:00:00-04:00') if epochdt else None,'daily_equals_eod_by_decimal':D(b['close'])==D(e['close']) if b else None,'normalized_vendor_close_matches_raw_price':bool(p and D(str(p['vendor_session_close']))==D(b['close'] if b else e['close'])),'vendor_session_close_date_mapping':'daily_date_confirmed' if b else 'EOD_date_label_confirmed_but_timestamp_semantics_unverified','source_reported_official_EOD_definition':True,'source_definition_url':'https://support.twelvedata.com/en/articles/6374888-why-close-and-ohlc-prices-can-differ','daily_adjust_request':md['AAPL_probe_1day']['params']['adjust'],'eod_adjustment_mode':'not present in request; not independently certified','primary_exchange_closing_auction_verified':False,'organizer_feed_match':'unknown','price_substituted':False})
 missing_daily=[d for d in ['2026-10-06','2026-10-07'] if d not in daily_map]
 checks['daily_two_days_complete']=not missing_daily
 checks['daily_observed_Oct6_matches_raw_andEOD']=closes[0]['daily_normalized_raw_match'] and closes[0]['daily_equals_eod_by_decimal']
 checks['EOD_two_date_labels_and_normalized_prices_match']=all(r['eod_date_label_matches_requested_session'] and r['normalized_vendor_close_matches_raw_price'] for r in closes)
 checks['EOD_epoch_dates_match_both_sessions']=all(r['eod_epoch_date_matches_requested_session'] for r in closes)
 checks['rawfiles_unchanged']=all(sha(RUN/name)==h for name,h in rawhash.items())
 warnings=[{'issue':'daily_response_missing_Oct7','request':md['AAPL_probe_1day']['params'],'returned_daily_dates':list(daily_map),'reason':'server returned onlyOct6 under supplied datebounds; enddate boundary handling is a possible cause but NOT verified with a new request; no authenticated retries performed'},{'issue':'EOD_epoch_repeated_crossdate','observed':{r['session_date']:r['eod_epoch_et'] for r in closes},'reason':'both responses reuse epoch1791403140=Oct7 15:59ET. Oct6 epoch date disagrees with source datetimeOct6; neither timestamp equals16:00 close. Meaning/cause unknown; mapping uses retained source date labels and daily definition, not epoch substitution.'},{'issue':'whole_probe_gate_remains_false','reason':'existing stage_result small_probe_access_verified=false because daily_rows1 instead of2; the minute-specific14OPEN check passes but full four-request completeness does not'}]
 result={'run_path':str(RUN),'verified_at_utc':dt.datetime.now(UTC).isoformat(),'network_calls_this_audit':0,'credentials_read':0,'minute_access_status':'SUCCESS' if all(checks[k] for k in ['four_HTTP200','minute_symbol_interval_timezone','full_two_session780_exact_minute_grid','minute_OHLCV_complete_integrity','14_exact_round_OPEN_raw_normalized_match']) else 'FAIL','all_probe_requirements_status':'PARTIAL_DAILY_GAP_AND_EOD_TIMESTAMP_UNVERIFIED','checks':checks,'warnings':warnings,'counts':{'raw_minute_rows':len(minutes['values']),'exact_round_OPEN':sum(r['normalized_open_matches'] for r in selected),'minute_nulls':len(null),'minute_invalid_OHLCV':len(invalid),'daily_OHLCV_rows':len(daily_map),'daily_requested_session_gap':len(missing_daily),'EOD_date_labeled_prices':len(closes),'EOD_epoch_session_date_conflicts':sum(not r['eod_epoch_date_matches_requested_session'] for r in closes)},'execution_OPEN_rows':selected,'session_closes':closes,'request_adjustment':'time_series adjustnone,prepostfalse; EOD noadjust param; observed request does not independently verify supplier adjustments','feed_identity':'Twelve Data returned listingmetadata NASDAQ XNGS; historicalvenue/SIPequivalence and organizerfeed unknown','availability':{'published_at':None,'original_received_at':None,'current_receipt_observed':True,'available_at_verified':False,'safe_earliest_cutoff':None},'raw_SHA256':rawhash,'boundary_next_step':{'script':'collect_twelvedata_manual.py','stage':'boundary-probe','requests':1,'symbol':'AAPL','interval':'1min','start_date':'2026-09-16T09:30:00','end_date':'2026-09-17T15:59:00','timezone':'America/New_York','expected_rows_if_no_source_gaps':780,'required_Sep17_round_OPEN_cells':7,'success_criteria':'HTTP200 APIok; actualAAPL1min America/New_York metadata; sevenSep17 exact09:30..15:30 OPEN all present and valid; monotonicunique timestamps; exactdatebounds; no nearest-minute replacement; preserve Sept16 completedminute warmup','bulk_not_yet_cleared':'existing recentprobe daily gap remains unresolved; boundary success is separate and must not turn wholeprobecomplete into true'}}
 (RUN/'probe_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 with (RUN/'verified_round_OPEN.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
 with (RUN/'verified_session_closes.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(closes[0]));w.writeheader();w.writerows(closes)
 table='\n'.join('| '+str(r['round_number'])+' | '+r['original_datetime_string']+' | '+r['execution_utc']+' | '+r['source_open_string']+' |' for r in selected)
 report=f'''# Twelve Data 사용자 probe 검증\n\n과거 1분봉 접근 **성공**: AAPL 2026-10-06~07, 780개 정확 분봉, null/중복/부정합0, 14개 라운드 OPEN 원본·정규화 일치. 인증 요청/키 조회0.\n\n전체 probe는 **부분 성공**이다. 일봉 요청 `start_date=2026-10-06,end_date=2026-10-07`은 10월6일 1행만 반환했다. 7일 일봉 OHLCV/종가는 미확보. 날짜 경계 처리 가능성은 있으나 새 요청으로 원인을 입증하지 않았으며 원본 요청을 수정하지 않았다. 기존 stage_result의 small_probe_access_verified=false를 유지한다.\n\n| round | 원본 datetime (America/New_York) | UTC | 원본 OPEN 문자열 USD |\n|---|---|---|---|\n{table}\n\n두 날짜 모두 EDT UTC−04:00이다. time_series는 adjust=none,prepost=false로 요청했고 원본 문자열을 보존했다. 공급자 조정/기업행사·과거 수정 이력은 독립 검증하지 못했다.\n\n| 거래일 | 일봉 close 원본 | EOD close 원본 | 확인 수준 |\n|---|---|---|---|\n| 2026-10-06 | 333.63000 | 333.63000 | 일봉·EOD 가격 일치 |\n| 2026-10-07 | 미확보 | 336.67001 | 날짜가 표시된 EOD 가격만 확보 |\n\nEOD timestamp는 두 응답 모두 1791403140, 즉 **2026-10-07 15:59 ET**이다. 6일의 원본 datetime 날짜와 불일치하며 둘 다 공식16:00과 다르다. 의미/원인은 unknown이다. EOD 날짜 label·원본 epoch·calendarclose를 별도 보존했다. 이를 공식 closingauction timestamp나 다른시각 가격대체로 처리하지 않았다. 기존 정규화 파일이 EOD epoch를 보존하지 않은 한계는 이 보고서/CSV/JSON에서 원본과 연결해 보완했다.\n\n공급자는 일봉 close를 거래소 official EOD 값으로 정의하지만, 정확한 primaryexchange closingauction 인증과 주최 feed 일치는 **미확인**이다. 마지막 분봉 close를 종가로 대체하지 않았다. 실제 당시 published_at/received_at도unknown이므로 available_at_verified=false, safecutoff=null이다.\n\n다음 boundary는 사용자가 직접1회 실행하여 **9월16~17일 AAPL 1분봉**을 조회한다. 16일은 최초 입력30완료분봉 예열용이며 평가대상17일의 정확7라운드 OPEN을 확인한다. 키는 숨김 프롬프트에만 입력하고 SEND를 직접 확인한다.\n\n```sh\ncd {ROOT}\npython3 collect_twelvedata_manual.py --stage boundary-probe --remaining-credits 1\n```\n\nHTTP200/APIok만으로 충분하지 않다. symbol/interval/timezone, 범위·중복·OHLCV, 17일09:30~15:30 각 OPEN7개 정확 매칭을 확인해야 한다. boundary는 일봉 누락을 해결하지 않으며 전체 수집 gate는 아직 통과하지 않았다.\n'''
 (RUN/'probe_verification_ko.md').write_text(report)
 verified_files=['probe_verification.json','verified_round_OPEN.csv','verified_session_closes.csv','probe_verification_ko.md']
 (RUN/'verification_SHA256.json').write_text(json.dumps({'raw_files':rawhash,'verification_files':{n:sha(RUN/n) for n in verified_files}},indent=2)+'\n')
 print(json.dumps({'minute_access':result['minute_access_status'],'overall':result['all_probe_requirements_status'],'counts':result['counts'],'failed_checks':[k for k,v in checks.items() if not v],'report':str(RUN/'probe_verification_ko.md'),'raw_unchanged':checks['rawfiles_unchanged']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
