"""v2: human-only key entry and SEND; raw validation; bulk stays blocked.
No .env/environment/keychain reads. --plan has no network or credential use.
"""
import argparse,datetime as dt,getpass,hashlib,json,pathlib,sys,time,urllib.request,urllib.error,urllib.parse,warnings
from twelvedata_raw_validation import validate_run,seal_raw_run
ROOT=pathlib.Path(__file__).resolve().parent;BASE='https://api.twelvedata.com/'
VERSION='v2_daily_diagnostic_raw_gates'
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
    for stage,arg,default in [('probe',probe_run,'20261008T065133752752Z_probe'),('boundary-probe',boundary_run,'20261008T070034367037Z_boundary-probe')]:
        p=pathlib.Path(arg).resolve() if arg else ROOT/'twelvedata_user_runs'/default
        if p.exists():results[stage]=validate_run(p,requests_for(stage),stage)
        else:results[stage]={'raw_hash_verified':False,'execution_access_verified_AAPL_sample':False,'closing_daily_date_coverage_verified':False,'error':'missing evidence'}
    return {'allowed':False,'state':'BLOCKED_PENDING_DAILY_DIAGNOSTIC_REVIEW','raw_revalidated_runs':results,'no_summary_boolean_unlock':True,'all30symbol_access_verified':False,'account_Basic_entitlement_verified':False,'quota_verified':False}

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
    plan={'collector_version':VERSION,'stage':args.stage,'planned_calls':len(reqs),'max_attempts':len(reqs),'concurrency':1,'spacing_seconds':8.5,'retries':0,'HTTP429':'halt; no automatic retry; wait>=60seconds before manualrestart','documented_account_limits':{'per_minute':8,'per_day':800},'configured_max_attempt_budget':min(args.remaining_credits,700),'account_usage_other_tools':'unknown; user checks actualquota','bulk_locked':True,'all30symbol_access_verified':False,'private_output_parent':str(ROOT/'twelvedata_user_runs'),'key_handling':'localgetpass->memory->Authorizationheader; noenv/url/file/logpersist','requests':reqs}
    if args.plan:print(json.dumps(plan,indent=2));return 0
    if args.stage=='collect':
        readiness=bulk_readiness(args.probe_run,args.boundary_run)
        summary={stage:{k:r.get(k) for k in ['raw_hash_verified','execution_access_verified_AAPL_sample','closing_daily_date_coverage_verified']} for stage,r in readiness['raw_revalidated_runs'].items()}
        print(json.dumps({'allowed':False,'state':readiness['state'],'raw_revalidation_summary':summary,'all30symbol_access_verified':False},indent=2));print('Bulk blocked before key entry: review daily diagnostic evidence first.');return 3
    if not sys.stdin.isatty() or not sys.stdout.isatty():print('Requires user local interactive terminal; no piped key input.');return 3
    if not 1<=args.remaining_credits<=800 or len(reqs)>min(args.remaining_credits,700):print('Insufficient or invalid declared Basic remaining-credit budget.');return 3
    print(f'개인 저장: {ROOT / "twelvedata_user_runs"}\n단계: {args.stage}; 최대 {len(reqs)} 호출; 단일 요청·8.5초간격·재시도0.\n무료 잔여 quota는 직접 확인하세요. 키는 숨김 입력하며 저장하지 않습니다.\n진단의 HTTP200은 검증 통과와 별개이며 전체수집은 계속 차단합니다.')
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
            transport_ok=code==200 and payload.get('status')!='error'
            results.append({'label':r['label'],'http_status':code,'transport_ok':transport_ok,'payload_rows':len(payload.get('values',[])),'payload_obtained':bool(payload.get('values') or payload.get('close')),'validation_pending':True})
            print(f'{i+1}/{len(reqs)} {r["label"]}: HTTP {code}; semantic validation pending')
            if not transport_ok:halt='HTTP/API failure; no auth/quota workaround or retry';break
    except (KeyboardInterrupt,EOFError):halt='user interrupted'
    finally:key=None;keybytes=None;request=None
    integrity_hash=seal_raw_run(run,reqs);audit=validate_run(run,reqs,args.stage)
    if args.stage=='daily-diagnostic':write_daily_candidates(run,audit)
    elif audit['execution_access_verified_AAPL_sample']:
        from normalize_twelvedata import normalize
        normalize(run)
    (run/'raw_validation_result.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    access=bool(not halt and audit['execution_access_verified_AAPL_sample'])
    result={'collector_version':VERSION,'stage':args.stage,'requests_attempted':len(results),'max_attempts':len(reqs),'results':results,'halt_reason':halt,'small_probe_access_verified':access,'execution_access_verified_AAPL_sample':access,'diagnostic_data_verified':audit['diagnostic_data_verified'],'closing_daily_date_coverage_verified':audit['closing_daily_date_coverage_verified'],'EOD_evaluation_eligible':False,'raw_hash_verified':audit['raw_hash_verified'],'raw_integrity_manifest_sha256':integrity_hash,'bulk_collection_allowed':False,'all30symbol_access_verified':False,'provider_account_Basic_status_verified':False,'quota_verified':False,'collection_complete':False,'historical_available_at_verified':False,'organizer_feed_match':'unknown','key_saved':False,'run_path':str(run)}
    (run/'stage_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print('Saved private evidence:',run);print('Inspect raw_validation_result.json and stage_result.json; bulk remains blocked.');return 0 if not halt and (audit['diagnostic_data_verified'] if args.stage=='daily-diagnostic' else access) else 2
if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:print('Cancelled; key not saved.');raise SystemExit(3)
    except Exception as exc:print('Stopped safely:',type(exc).__name__,'(details suppressed to protect credentials)');raise SystemExit(3)
