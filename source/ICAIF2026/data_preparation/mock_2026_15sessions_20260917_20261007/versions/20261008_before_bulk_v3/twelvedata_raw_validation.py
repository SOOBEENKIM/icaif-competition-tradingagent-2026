"""Pure raw validators and local hash rechecks. No network or credential access."""
import datetime as dt,decimal,hashlib,json,pathlib,re
from zoneinfo import ZoneInfo
ROOT=pathlib.Path(__file__).resolve().parent;ET=ZoneInfo('America/New_York');UTC=dt.timezone.utc;D=decimal.Decimal
CAL={r['session_date']:r for r in __import__('csv').DictReader((ROOT/'tradingcalendar.csv').open())}

def sha(data):return hashlib.sha256(data).hexdigest()
def number(v,positive=False,volume=False):
    try:
        x=D(str(v))
        return x.is_finite() and (x>0 if positive else x>=0 if volume else True) and (x==x.to_integral_value() if volume else True)
    except (decimal.InvalidOperation,ValueError,TypeError):return False

def validate_payload(md,payload,spec):
    errors=[];warnings=[];excluded=[];prices=[];req=spec['params']
    if md.get('label')!=spec['label'] or md.get('endpoint')!=spec['endpoint'] or md.get('params')!=req:errors.append('request_metadata_mismatch')
    if md.get('http_status')!=200:errors.append('HTTP_not200')
    if md.get('secret_echo_redacted'):errors.append('secret_echo_redacted_payload_not_market_evidence')
    if spec['endpoint']=='eod':
        label=payload.get('datetime');epoch=payload.get('timestamp');epoch_et=None
        if payload.get('symbol')!=req['symbol'] or payload.get('currency')!='USD':errors.append('EOD_symbol_currency')
        if label!=req['date']:errors.append('EOD_date_label_mismatch')
        if not number(payload.get('close'),positive=True):errors.append('EOD_invalid_price')
        try:epoch_et=dt.datetime.fromtimestamp(int(epoch),UTC).astimezone(ET).isoformat() if epoch is not None else None
        except (TypeError,ValueError,OverflowError):warnings.append('EOD_invalid_epoch')
        conflict=bool(epoch_et and epoch_et[:10]!=req['date'])
        if conflict:warnings.append('EOD_epoch_date_conflict')
        warnings.append('EOD_epoch_semantics_undefined_in_public_schema;quarantined')
        return {'structural_valid':not errors,'evaluation_eligible':False,'errors':errors,'warnings':warnings,'source_datetime':label,'source_epoch_timestamp':epoch,'interpreted_epoch_ET':epoch_et,'epoch_date_conflict':conflict,'source_close_string':payload.get('close'),'source_price_eligible_for_evaluation':False}
    meta=payload.get('meta',{});values=payload.get('values',[]);interval=req['interval']
    if payload.get('status')!='ok' or not isinstance(values,list):errors.append('API_status_or_values_type');values=[]
    for k,v in [('symbol',req['symbol']),('interval',interval),('exchange_timezone','America/New_York'),('currency','USD'),('type','Common Stock')]:
        if meta.get(k)!=v:errors.append('meta_'+k)
    if req['symbol']=='AAPL' and (meta.get('exchange')!='NASDAQ' or meta.get('mic_code') not in ('XNAS','XNGS')):errors.append('AAPL_listing_metadata')
    if req.get('timezone')!='America/New_York' or req.get('prepost')!='false' or req.get('adjust')!='none':errors.append('request_timezone_adjustment_regular_session')
    if interval=='1min':
        start=dt.datetime.fromisoformat(req['start_date']);end=dt.datetime.fromisoformat(req['end_date']);expected=[]
        day=start.date()
        while day<=end.date():
            c=CAL.get(str(day))
            if c:
                t=dt.datetime.fromisoformat(c['open_et']).replace(tzinfo=None);terminal=dt.datetime.fromisoformat(c['close_et']).replace(tzinfo=None)
                while t<terminal:
                    if start<=t<=end:expected.append(t.strftime('%Y-%m-%d %H:%M:%S'))
                    t+=dt.timedelta(minutes=1)
            day+=dt.timedelta(days=1)
    else:
        if 'date' in req:expected=[req['date']];allowed=set(expected)
        else:
            # Daily source labels are dates; expected history excludes the currentOct8 session.
            lo=req['start_date'][:10];hi=req['end_date'][:10];expected=[d for d in sorted(CAL) if lo<=d<=hi]
            allowed=set(expected)|{hi}
    labels=[];invalid=[];bad_range=[]
    for index,row in enumerate(values):
        label=row.get('datetime');labels.append(label)
        if interval=='1min':
            if not isinstance(label,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:00',label) or label not in set(expected):bad_range.append(label)
        else:
            if not isinstance(label,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}',label) or label not in allowed:bad_range.append(label)
            elif label not in expected:excluded.append({'source_row_index':index,'source_datetime':label,'reason':'outside_completed_target_sessions;raw_preserved_not_used'});continue
        valid=all(number(row.get(k),positive=True) for k in ('open','high','low','close')) and number(row.get('volume'),volume=True)
        if valid:
            o,h,l,c=[D(row[k]) for k in ('open','high','low','close')];valid=l<=min(o,c)<=max(o,c)<=h
        if not valid:invalid.append(label)
        prices.append({'source_row_index':index,'source_datetime':label,'source_close_string':row.get('close'),'source_open_string':row.get('open')})
    if any(not isinstance(x,str) for x in labels):errors.append('invalid_datetime_type')
    else:
        if labels!=sorted(labels):errors.append('timestamp_nonmonotonic')
        if len(labels)!=len(set(labels)):errors.append('duplicate_timestamp_including_equal_values')
    if invalid:errors.append('nonfinite_nonpositive_null_or_OHLCV_inconsistent')
    if bad_range:errors.append('out_of_exact_date_time_range')
    missing=sorted(set(expected)-set(x for x in labels if isinstance(x,str)))
    if missing:errors.append('missing_expected_cells')
    if not expected:errors.append('empty_expected_scope')
    return {'structural_valid':not errors,'evaluation_eligible':False,'errors':errors,'warnings':warnings,'symbol':req['symbol'],'interval':interval,'source_timezone':meta.get('exchange_timezone'),'expected_labels':expected,'observed_labels':labels,'missing_labels':missing,'invalid_labels':invalid,'out_of_range_labels':bad_range,'excluded_extra_daily_labels':excluded,'source_price_rows':prices,'rows':len(values),'date_mapping':'daily date-only sessionlabel; no epoch forced' if interval=='1day' else 'exact bar-start datetime in America/New_York','request_adjust':'none','provider_adjustment_independently_verified':False}

def seal_raw_run(run,specs):
    files={}
    for spec in specs:
        for suffix in ('.body','.metadata.json'):
            p=run/(spec['label']+suffix)
            if p.exists():files[p.name]=sha(p.read_bytes())
    p=run/'request_plan.json'
    if p.exists():files[p.name]=sha(p.read_bytes())
    value={'algorithm':'sha256','scope':'local request+response consistency, not a supplier digital signature','files':files}
    p=run/'raw_integrity_manifest.json';p.write_text(json.dumps(value,indent=2)+'\n');return sha(p.read_bytes())

def validate_run(run,specs,stage):
    run=pathlib.Path(run).resolve()
    if ROOT not in run.parents:raise ValueError('run outside independent folder')
    reference=None;reference_source=None
    legacy_path=ROOT/'source_metadata/trusted_user_run_hashes_v1.json'
    if legacy_path.exists():reference=json.loads(legacy_path.read_text())['runs'].get(run.name);reference_source='reviewed_legacy_snapshot' if reference else None
    if reference is None and (run/'raw_integrity_manifest.json').exists():reference=json.loads((run/'raw_integrity_manifest.json').read_text())['files'];reference_source='new_capture_raw_manifest'
    hash_errors=[]
    if not (run/'request_plan.json').exists() or not reference or 'request_plan.json' not in reference:hash_errors.append('missing_or_unsealed_request_plan')
    if not reference:hash_errors.append('no_raw_hash_evidence')
    else:
        for name,h in reference.items():
            p=run/name
            if not p.exists() or sha(p.read_bytes())!=h:hash_errors.append(name)
    results=[]
    for spec in specs:
        bp=run/(spec['label']+'.body');mp=run/(spec['label']+'.metadata.json')
        if not bp.exists() or not mp.exists():results.append({'label':spec['label'],'structural_valid':False,'errors':['missing_raw_or_metadata'],'interval':spec['params'].get('interval'),'endpoint':spec['endpoint']});continue
        md={}
        try:md=json.loads(mp.read_text());payload=json.loads(bp.read_bytes());r=validate_payload(md,payload,spec)
        except Exception:r={'structural_valid':False,'errors':['malformed_raw_metadata_or_values']}
        r.update(label=spec['label'],endpoint=spec['endpoint'],interval=spec['params'].get('interval'),raw_body_sha256=sha(bp.read_bytes()),metadata_sha256=sha(mp.read_bytes()))
        if reference is not None and (bp.name not in reference or mp.name not in reference):hash_errors.append('unsealed_request_'+spec['label'])
        if md.get('body_sha256') is not None and md['body_sha256']!=sha(bp.read_bytes()):hash_errors.append('metadata_body_hash_'+spec['label'])
        results.append(r)
    hash_ok=not hash_errors
    minute=[r for r in results if r['interval']=='1min'];daily=[r for r in results if r['interval']=='1day'];eod=[r for r in results if r['endpoint']=='eod']
    access=hash_ok and bool(minute) and all(r['structural_valid'] for r in minute)
    daily_ok=hash_ok and bool(daily) and all(r['structural_valid'] for r in daily)
    same_price=None
    if stage=='daily-diagnostic' and daily_ok and len(daily)==2:
        maps=[{r['source_datetime']:r['source_close_string'] for r in x['source_price_rows']} for x in daily]
        a=maps[0].get('2026-10-07');b=maps[1].get('2026-10-07');same_price=bool(a and b and D(a)==D(b));daily_ok &= same_price
    return {'stage':stage,'raw_hash_verified':hash_ok,'raw_hash_reference':reference_source,'hash_errors':hash_errors,'request_validations':results,'execution_access_verified_AAPL_sample':access,'closing_daily_date_coverage_verified':daily_ok,'diagnostic_single_date_vs_range_close_match':same_price,'EOD_candidates_quarantined':eod,'EOD_evaluation_eligible':False,'diagnostic_data_verified':bool(stage=='daily-diagnostic' and daily_ok),'all30symbol_access_verified':False,'available_at_verified':False,'organizer_feed_match':'unknown','whole_evaluation_approved':False,'bulk_collection_allowed':False,'bulk_blocker':'diagnostic response review and explicit subsequent collection readiness decision pending; no savedsummaryflag can unlockbulk'}
