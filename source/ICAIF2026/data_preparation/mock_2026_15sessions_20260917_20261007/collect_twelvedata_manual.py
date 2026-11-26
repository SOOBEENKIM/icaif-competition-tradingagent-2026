"""v3: human-only bulk after raw preflight; independent source/feed/availability gates.
No .env/environment/keychain reads. --plan has no network or credential use.
"""
import argparse,datetime as dt,getpass,hashlib,json,pathlib,sys,time,urllib.request,urllib.error,urllib.parse,warnings
from twelvedata_raw_validation import validate_run,seal_raw_run
ROOT=pathlib.Path(__file__).resolve().parent;BASE='https://api.twelvedata.com/'
VERSION='v3_human_bulk_raw_preflight'
def requests_for(stage):
    m=json.loads((ROOT/'manifest.json').read_text());symbols=m['symbols'];days=m['evaluation_dates']
    def ts(label,s,interval,start=None,end=None,date=None):
        p={'symbol':s,'country':'United States','interval':interval,'timezone':'America/New_York','prepost':'false','adjust':'none','order':'asc','outputsize':5000,'format':'JSON'}
        if date is not None:p['date']=date
        else:p.update(start_date=start,end_date=end)
        return {'label':label,'endpoint':'time_series','params':p}
    def eod(s,d):return {'label':f'{s}_eod_{d}','endpoint':'eod','params':{'symbol':s,'country':'United States','date':d,'prepost':'false'}}
    if stage=='probe':return [ts('AAPL_probe_1min','AAPL','1min','2026-10-06T09:30:00','2026-10-07T15:59:00'),ts('AAPL_probe_1day','AAPL','1day','2026-10-06','2026-10-07'),eod('AAPL','2026-10-06'),eod('AAPL','2026-10-07')]
    if stage=='boundary-probe':return [ts('AAPL_boundary_1min','AAPL','1min','2026-09-16T09:30:00','2026-09-17T15:59:00')]
    if stage=='daily-diagnostic':return [ts('AAPL_daily_date_20261007','AAPL','1day',date='2026-10-07'),ts('AAPL_daily_range_20261006_20261008','AAPL','1day','2026-10-06','2026-10-08')]
    scope=['2026-09-16']+days;chunks=[scope[i:i+8] for i in range(0,len(scope),8)];out=[]
    for s in symbols:
        for n,chunk in enumerate(chunks):out.append(ts(f'{s}_chunk{n}_1min',s,'1min',chunk[0]+'T09:30:00',chunk[-1]+'T15:59:00'))
        out.append(ts(f'{s}_warmup_1day',s,'1day','2026-06-23','2026-10-08'))
    return out
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):raise RuntimeError('Redirect refused; credentials not forwarded')

def bulk_readiness(probe_run=None,boundary_run=None):
    results={}
    for stage,arg,default in [('probe',probe_run,'20261008T065133752752Z_probe'),('boundary-probe',boundary_run,'20261008T070034367037Z_boundary-probe'),('daily-diagnostic',None,'20261008T072646172447Z_daily-diagnostic')]:
        p=pathlib.Path(arg).resolve() if arg else ROOT/'twelvedata_user_runs'/default
        if p.exists():results[stage]=validate_run(p,requests_for(stage),stage)
        else:results[stage]={'raw_hash_verified':False,'execution_access_verified_AAPL_sample':False,'closing_daily_date_coverage_verified':False,'error':'missing evidence'}
    consistency=False
    try:
        d=ROOT/'twelvedata_user_runs/20261008T072646172447Z_daily-diagnostic'
        a,b=[json.loads((d/(x['label']+'.body')).read_bytes())['values'] for x in requests_for('daily-diagnostic')]
        consistency=a[0]=={x['datetime']:x for x in b}['2026-10-07']
    except Exception:pass
    allowed=all(results[x].get('raw_hash_verified') and results[x].get('execution_access_verified_AAPL_sample') for x in ['probe','boundary-probe']) and bool(results['daily-diagnostic'].get('raw_hash_verified') and results['daily-diagnostic'].get('diagnostic_data_verified') and consistency)
    return {'allowed':allowed,'state':'READY_FOR_USER_MANUAL_BULK' if allowed else 'BLOCKED_PREFLIGHT_RAW_VALIDATION','raw_revalidated_runs':results,'diagnostic_all_OHLCV_consistent':consistency,'no_summary_boolean_unlock':True,'all30symbol_access_verified':False,'account_Basic_entitlement_verified':False,'quota_verified':False}

def response_action(code,payload,redacted=False):
    # Fail closed on global access, quota, connection, redirect or server failures.
    if redacted:return 'halt_secret_echo'
    if code is None:return 'halt_connection_or_redirect'
    try:api_code=int(payload.get('code',0)) if isinstance(payload,dict) else 0
    except (TypeError,ValueError):api_code=0
    message=str(payload.get('message','')).lower() if isinstance(payload,dict) else ''
    authquota=code in (401,429) or api_code in (401,429) or any(t in message for t in ['api key','apikey','unauthorized','quota','rate limit','credits','too many requests'])
    if authquota:return 'halt_auth_or_quota'
    if (code==403 or api_code==403) and any(t in message for t in ['subscription','plan','symbol access','symbol permission']):return 'continue_individual_entitlement_error'
    if code==403 or api_code==403:return 'halt_auth_or_quota'
    if code>=500 or api_code>=500 or 300<=code<400:return 'halt_server_or_redirect'
    if code in (400,404) or (isinstance(payload,dict) and payload.get('status')=='error'):return 'continue_individual_request_error'
    if code!=200:return 'halt_other_HTTP_failure'
    return 'continue_validate_raw'

def finalize_bulk(run,reqs,audit,halt,attempted):
    ledger=[];accepted={}
    (run/'SCHEMA_BULK_README_KO.md').write_text((ROOT/'SCHEMA_BULK_README_KO.md').read_text())
    for r in audit['request_validations']:
        valid=bool(audit['raw_hash_verified'] and r['structural_valid'])
        partial=bool(audit['raw_hash_verified'] and r.get('errors')==['missing_expected_cells'] and r.get('rows',0)>0)
        if valid or partial:accepted[r['label']]={'source_range_complete':valid,'raw_hash_verified':True}
        ledger.append({'label':r['label'],'endpoint':r['endpoint'],'symbol':next(s['params']['symbol'] for s in reqs if s['label']==r['label']),'interval':r['interval'],'source_validation_status':'success' if valid else 'partial_missing' if partial else 'missing' if r.get('errors')==['missing_raw_or_metadata'] else 'invalid_or_error','source_symbol_timezone_OHLCV_valid':bool(valid or partial),'source_range_complete':valid,'raw_hash_verified':audit['raw_hash_verified'],'exact_labels_missing':r.get('missing_labels',[]),'errors':r.get('errors',[]),'source_rows_accepted_without_substitution':bool(valid or partial),'organizer_feed_match':'unknown','available_at_verified':False})
    from normalize_twelvedata import normalize
    summary=normalize(run,validated_labels=accepted)
    manifest={'collector_version':VERSION,'stage':'collect','planned_calls':len(reqs),'attempted_calls':attempted,'halt_reason':halt,'request_status_counts':{s:sum(x['source_validation_status']==s for x in ledger) for s in ['success','partial_missing','missing','invalid_or_error']},'request_ledger':ledger,'normalization':summary,'source_structure_complete':len(ledger)==90 and all(x['source_range_complete'] for x in ledger),'all30symbol_access_observed':len({x['symbol'] for x in ledger if x['source_symbol_timezone_OHLCV_valid']})==30,'all30symbol_full_scope_verified':len(ledger)==90 and all(x['source_range_complete'] for x in ledger),'organizer_feed_match':'unknown','official_auction_verified':False,'historical_available_at_verified':False,'competition_evaluation_certified':False,'EOD_candidates_used':0,'price_substitution_count':0,'input_store':'inputstore/','evaluation_future_store':'evaluation_future_pricestore/','raw_integrity_manifest':'raw_integrity_manifest.json','raw_hash_verified':audit['raw_hash_verified'],'status_scope':'source success and exact mapping are independent of unknown organizerfeed/auction and historical availability','schema_readme':'SCHEMA_BULK_README_KO.md','failure_policy':'Auth/quota/connection/redirect/server failure halt. Explicit per-symbol/plan entitlement denial, API400/404 or semantic range mismatch retained then continue; unknown403 halts; retries0. Only valid source requests or missing-only partialrequests emit observed exact rows; other invalid requests excluded.'}
    (run/'bulk_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (run/'request_status.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in ledger))
    (run/'errors.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in ledger if x['source_validation_status']!='success'))
    import csv
    with (run/'missing_report.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['store','symbol','exact_target','source_status','reason'])
        for store in ['exactexecutionpanel','sessionclosepanel']:
            for line in (run/'evaluation_future_pricestore'/f'{store}.jsonl').read_text().splitlines():
                x=json.loads(line)
                if x['source_validation_status']!='success':w.writerow([store,x['symbol'],x.get('execution_utc',x.get('session_date')),x['source_validation_status'],'exact target absent or source request excluded; no replacement'])
    # Seal finished run files, excluding only the self-hash file and runtime bytecode.
    files={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(run.rglob('*')) if p.is_file() and p.name not in ['delivery_SHA256.json','stage_result.json'] and '__pycache__' not in p.parts}
    (run/'delivery_SHA256.json').write_text(json.dumps({'algorithm':'sha256','files':files,'excludes':['delivery_SHA256.json','stage_result.json'],'stage_result_reason':'written after finalization; raw_integrity and normalizedmanifest hashes sealed here'},indent=2)+'\n')
    return manifest


def write_daily_candidates(run,audit):
    out=run/'inputstore';out.mkdir(exist_ok=True);rows=[];excluded=[]
    for validation in audit['request_validations']:
        label=validation['label'];path=run/(label+'.body')
        if not path.exists():continue
        try:j=json.loads(path.read_bytes())
        except Exception:continue
        if not isinstance(j.get('values'),list):continue
        for i,row in enumerate(j['values']):
            if not isinstance(row,dict):continue
            day=row.get('datetime');r={'symbol':'AAPL','source_response':path.name,'source_row_index':i,'source_datetime_original':day,'source_datetime_semantics':'date-only exchange-local session label; no inferred source epoch','interpreted_session_date':day,'source_original_OHLCV_strings':{k:row.get(k) for k in ['open','high','low','close','volume']},'adjust_requested':'none','source_published_at':None,'historical_received_at':None,'available_at_verified':False,'organizer_feed_match':'unknown','source_structural_valid':validation['structural_valid'],'evaluation_use_approved':False}
            if day in ('2026-10-06','2026-10-07'):rows.append(r)
            else:r['exclusion_reason']='outside completed diagnostic target dates';excluded.append(r)
    (out/'daily_diagnostic_candidates.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
    (run/'excluded_diagnostic_daily_labels.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in excluded))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['probe','boundary-probe','daily-diagnostic','collect'],default='probe');ap.add_argument('--plan',action='store_true');ap.add_argument('--probe-run');ap.add_argument('--boundary-run');ap.add_argument('--remaining-credits',type=int,default=700);args=ap.parse_args();reqs=requests_for(args.stage)
    plan={'collector_version':VERSION,'stage':args.stage,'planned_calls':len(reqs),'max_attempts':len(reqs),'concurrency':1,'spacing_seconds':8.5,'retries':0,'HTTP429':'halt; no automatic retry; wait>=60seconds before manualrestart','documented_account_limits':{'per_minute':8,'per_day':800},'configured_max_attempt_budget':min(args.remaining_credits,700),'account_usage_other_tools':'unknown; user checks actualquota','bulk_execution_mode':'human_only_with_raw_preflight','all30symbol_access_verified':False,'private_output_parent':str(ROOT/'twelvedata_user_runs'),'key_handling':'localgetpass->memory->Authorizationheader; noenv/url/file/logpersist','requests':reqs}
    if args.plan:print(json.dumps(plan,indent=2));return 0
    if args.stage=='collect':
        readiness=bulk_readiness(args.probe_run,args.boundary_run)
        summary={stage:{k:r.get(k) for k in ['raw_hash_verified','execution_access_verified_AAPL_sample','closing_daily_date_coverage_verified']} for stage,r in readiness['raw_revalidated_runs'].items()}
        print(json.dumps({'allowed':readiness['allowed'],'state':readiness['state'],'raw_revalidation_summary':summary,'all30symbol_access_verified':False},indent=2))
        if not readiness['allowed']:print('Bulk blocked before key entry: raw preflight failed.');return 3
        plan['preflight']={'allowed':True,'samples_only':True,'all30symbol_access_verified':False};plan['failure_policy']='individual400/404/API or semantic failures record and continue; auth/quota/transport/server halt; no retries'
    if not sys.stdin.isatty() or not sys.stdout.isatty():print('Requires user local interactive terminal; no piped key input.');return 3
    if not 1<=args.remaining_credits<=800 or len(reqs)>min(args.remaining_credits,700):print('Insufficient or invalid declared Basic remaining-credit budget.');return 3
    print(f'개인 저장: {ROOT / "twelvedata_user_runs"}\n단계: {args.stage}; 최대 {len(reqs)} 호출; 단일 요청·8.5초간격·재시도0.\n무료 잔여 quota는 직접 확인하세요. 키는 숨김 입력하며 저장하지 않습니다.\nHTTP200은 가격 검증과 별개입니다. 전체 종목 접근권한·주최피드 일치는 사전 인증하지 않습니다.')
    warnings.simplefilter('error',getpass.GetPassWarning)
    try:key=getpass.getpass('Twelve Data API key (숨김 입력): ')
    except (getpass.GetPassWarning,EOFError,KeyboardInterrupt):print('Secure terminal input unavailable or cancelled; no request.');return 3
    if not key or '\n' in key or '\r' in key:print('Invalid key input; no request.');return 3
    if input('범위·권한·무료 quota를 확인했고 전송하려면 SEND 입력: ').strip()!='SEND':key=None;print('Cancelled; no request.');return 0
    run=ROOT/'twelvedata_user_runs'/(dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+args.stage);run.mkdir(parents=True,exist_ok=False)
    (run/'request_plan.json').write_text(json.dumps(plan,indent=2)+'\n');opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect());results=[];halt=None;request=None;keybytes=None
    try:
        for i,r in enumerate(reqs):
            if i:time.sleep(8.5)
            url=BASE+r['endpoint']+'?'+urllib.parse.urlencode(r['params']);meta={'collector_version':VERSION,'label':r['label'],'endpoint':r['endpoint'],'params':r['params'],'request_url_without_credentials':url,'requested_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'authentication':'Authorization header; not logged','attempt':i+1}
            request=urllib.request.Request(url,headers={'Authorization':'apikey '+key,'User-Agent':'ICAIF-personal-data-preparation/2.0','Accept':'application/json'})
            try:
                with opener.open(request,timeout=30) as response:
                    body=response.read();code=response.status
                    meta['account_credit_headers']={k:int(response.headers[k]) for k in ['api-credits-used','api-credits-left'] if k in response.headers and response.headers[k].isdigit()}
            except urllib.error.HTTPError as exc:body=exc.read();code=exc.code
            except Exception as exc:body=b'';code=None;meta['error_type']=type(exc).__name__
            keybytes=key.encode();redacted=keybytes in body
            if redacted:body=body.replace(keybytes,b'[REDACTED_API_KEY]')
            meta.update(http_status=code,received_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),secret_echo_redacted=redacted,body_sha256=hashlib.sha256(body).hexdigest())
            (run/(r['label']+'.body')).write_bytes(body);(run/(r['label']+'.metadata.json')).write_text(json.dumps(meta,indent=2)+'\n')
            with (run/'collection_log.jsonl').open('a') as f:f.write(json.dumps(meta)+'\n')
            try:payload=json.loads(body)
            except Exception:payload={}
            action=response_action(code,payload,redacted)
            if not isinstance(payload,dict):payload={}
            transport_ok=code==200 and payload.get('status')!='error'
            results.append({'label':r['label'],'http_status':code,'transport_ok':transport_ok,'payload_rows':len(payload['values']) if isinstance(payload.get('values'),list) else 0,'payload_obtained':bool(payload.get('values') or payload.get('close')),'validation_pending':True,'response_action':action})
            print(f'{i+1}/{len(reqs)} {r["label"]}: HTTP {code}; semantic validation pending')
            if action.startswith('halt_') or (args.stage!='collect' and not transport_ok):halt=action if action.startswith('halt_') else 'HTTP/API failure';break
    except (KeyboardInterrupt,EOFError):halt='user interrupted'
    finally:key=None;keybytes=None;request=None
    integrity_hash=seal_raw_run(run,reqs);audit=validate_run(run,reqs,args.stage)
    (run/'raw_validation_result.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    bulk=None
    if args.stage=='collect':bulk=finalize_bulk(run,reqs,audit,halt,len(results))
    elif args.stage=='daily-diagnostic':write_daily_candidates(run,audit)
    elif audit['execution_access_verified_AAPL_sample']:
        from normalize_twelvedata import normalize
        normalize(run,validated_labels={x['label']:{'source_range_complete':True,'raw_hash_verified':True} for x in audit['request_validations'] if x['structural_valid'] and x['endpoint']=='time_series'})
    (run/'raw_validation_result.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    access=bool(not halt and audit['execution_access_verified_AAPL_sample'])
    result={'collector_version':VERSION,'stage':args.stage,'requests_attempted':len(results),'max_attempts':len(reqs),'results':results,'halt_reason':halt,'small_probe_access_verified':access,'execution_access_verified_AAPL_sample':access,'diagnostic_data_verified':audit['diagnostic_data_verified'],'closing_daily_date_coverage_verified':audit['closing_daily_date_coverage_verified'],'EOD_evaluation_eligible':False,'raw_hash_verified':audit['raw_hash_verified'],'raw_integrity_manifest_sha256':integrity_hash,'bulk_collection_allowed':bool(args.stage=='collect' and not halt),'all30symbol_access_verified':bool(bulk and bulk['all30symbol_full_scope_verified']),'provider_account_Basic_status_verified':False,'quota_verified':False,'collection_complete':False,'historical_available_at_verified':False,'organizer_feed_match':'unknown','key_saved':False,'run_path':str(run)}
    if bulk:result.update(source_collection_complete=bulk['source_structure_complete'],source_validation_counts=bulk['normalization']['source_status_counts'],competition_evaluation_certified=False)
    (run/'stage_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if bulk:
        files={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(run.rglob('*')) if p.is_file() and p.name!='delivery_SHA256.json' and '__pycache__' not in p.parts}
        (run/'delivery_SHA256.json').write_text(json.dumps({'algorithm':'sha256','files':files,'excludes':['delivery_SHA256.json','__pycache__/**'],'scope':'finished local run; not supplier digital signature'},indent=2)+'\n')
    print('Saved private evidence:',run);print('Inspect raw_validation_result.json, stage_result.json and bulk_manifest.json if collect.');return 0 if not halt and (bulk['source_structure_complete'] if bulk else audit['diagnostic_data_verified'] if args.stage=='daily-diagnostic' else access) else 2
if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:print('Cancelled; key not saved.');raise SystemExit(3)
    except Exception as exc:print('Stopped safely:',type(exc).__name__,'(details suppressed to protect credentials)');raise SystemExit(3)
