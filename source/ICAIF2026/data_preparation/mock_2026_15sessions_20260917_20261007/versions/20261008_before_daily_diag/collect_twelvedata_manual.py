"""Human-run only. --plan is offline. Network stages require local TTY,
hidden getpass entry, and an explicit human confirmation AFTER seeing scope.
Never reads env, .env, keychains, config secrets, or stores the API key.
"""
import argparse,csv,datetime as dt,getpass,hashlib,json,pathlib,sys,time,urllib.request,urllib.error,urllib.parse,warnings
ROOT=pathlib.Path(__file__).resolve().parent
BASE='https://api.twelvedata.com/'

def requests_for(stage):
 symbols=json.loads((ROOT/'manifest.json').read_text())['symbols']
 days=json.loads((ROOT/'manifest.json').read_text())['evaluation_dates']
 def ts(label,symbol,interval,start,end):return {'label':label,'endpoint':'time_series','params':{'symbol':symbol,'country':'United States','interval':interval,'start_date':start,'end_date':end,'timezone':'America/New_York','prepost':'false','adjust':'none','order':'asc','outputsize':5000,'format':'JSON'}}
 def eod(s,d):return {'label':f'{s}_eod_{d}','endpoint':'eod','params':{'symbol':s,'country':'United States','date':d,'prepost':'false'}}
 if stage=='probe':return [ts('AAPL_probe_1min','AAPL','1min','2026-10-06T09:30:00','2026-10-07T15:59:00'),ts('AAPL_probe_1day','AAPL','1day','2026-10-06','2026-10-07'),eod('AAPL','2026-10-06'),eod('AAPL','2026-10-07')]
 if stage=='boundary-probe':return [ts('AAPL_boundary_1min','AAPL','1min','2026-09-16T09:30:00','2026-09-17T15:59:00')]
 scope=['2026-09-16']+days;chunks=[scope[i:i+8] for i in range(0,len(scope),8)]
 out=[]
 for s in symbols:
  for n,chunk in enumerate(chunks):out.append(ts(f'{s}_chunk{n}_1min',s,'1min',chunk[0]+'T09:30:00',chunk[-1]+'T15:59:00'))
  out.append(ts(f'{s}_warmup_1day',s,'1day','2026-06-23','2026-10-07'))
  # Daily close is a source-defined session EOD field; two eod probes are separate cross-checks.
 return out

class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):raise RuntimeError('Redirect refused; credentials not forwarded')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['probe','boundary-probe','collect'],default='probe');ap.add_argument('--plan',action='store_true');ap.add_argument('--probe-run');ap.add_argument('--boundary-run');ap.add_argument('--remaining-credits',type=int,default=700);args=ap.parse_args()
 reqs=requests_for(args.stage)
 plan={'stage':args.stage,'planned_calls':len(reqs),'max_attempts':len(reqs),'concurrency':1,'spacing_seconds':8.5,'retries':0,'HTTP429':'halt; wait>=60seconds before any manual restart; no automatic retry','documented_account_limits':{'per_minute':8,'per_day':800},'configured_max_attempt_budget':min(args.remaining_credits,700),'daily_account_usage_other_tools':'unknown; user must inspect actual account usage','no_new_account_or_subscription_changes':True,'private_output_parent':str(ROOT/'twelvedata_user_runs'),'key_handling':'localgetpass->memory->Authorizationheader only; no key in URL/files/logs; no secret environment reads','requests':reqs}
 if args.plan:print(json.dumps(plan,indent=2));return 0
 if not sys.stdin.isatty() or not sys.stdout.isatty():print('Requires the user’s local interactive terminal; no piped key input.');return 3
 if args.stage=='collect':
  for flag,expected_stage in [(args.probe_run,'probe'),(args.boundary_run,'boundary-probe')]:
   if not flag:print('Run probe and boundary-probe first, inspect their reports, then supply --probe-run and --boundary-run.');return 3
   p=pathlib.Path(flag).resolve()
   if ROOT not in p.parents:print('Probe evidence must be inside this independent folder.');return 3
   j=json.loads((p/'stage_result.json').read_text())
   if j.get('stage')!=expected_stage or not j.get('small_probe_access_verified'):print('Probe access/semantics did not pass. Inspect evidence; no bulk request.');return 3
 if args.remaining_credits<1 or args.remaining_credits>800 or len(reqs)>min(args.remaining_credits,700):print('Insufficient or invalid declared Basic remaining-credit budget.');return 3
 print(f'개인 저장: {ROOT / "twelvedata_user_runs"}\n단계: {args.stage}; 최대 {len(reqs)} HTTP/API 시도; 단일 요청, 8.5초 간격, 재시도0.\n현재 계정 무료 과거 권한/남은 credits는 아직 서버 검증 전입니다.\n키는 다음 숨김 프롬프트에서 직접 입력하며 저장하지 않습니다. 채팅에는 입력하지 마세요.')
 warnings.simplefilter('error',getpass.GetPassWarning)
 try:key=getpass.getpass('Twelve Data API key (숨김 입력): ')
 except (getpass.GetPassWarning,EOFError,KeyboardInterrupt):print('Secure terminal input unavailable or cancelled; no request.');return 3
 if not key or '\n' in key or '\r' in key:print('Invalid key input; no request.');return 3
 if input('계정 이용권한·무료 잔여 quota를 직접 확인했고 위 범위의 전송을 시작하려면 SEND 입력: ').strip()!='SEND':key=None;print('Cancelled; no request.');return 0
 run=ROOT/'twelvedata_user_runs'/(dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+args.stage);run.mkdir(parents=True,exist_ok=False)
 (run/'request_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
 results=[];halt=None
 try:
  for i,r in enumerate(reqs):
   if i:time.sleep(8.5)
   url=BASE+r['endpoint']+'?'+urllib.parse.urlencode(r['params']);meta={'label':r['label'],'endpoint':r['endpoint'],'params':r['params'],'request_url_without_credentials':url,'requested_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'authentication':'Authorization header; value not logged','attempt':i+1}
   request=urllib.request.Request(url,headers={'Authorization':'apikey '+key,'User-Agent':'ICAIF-personal-data-preparation/1.0','Accept':'application/json'})
   try:
    with opener.open(request,timeout=30) as response:
     body=response.read();code=response.status
     meta['account_credit_headers']={k:response.headers[k] for k in ['api-credits-used','api-credits-left'] if k in response.headers}
   except urllib.error.HTTPError as exc:body=exc.read();code=exc.code
   except Exception as exc:body=b'';code=None;meta['error_type']=type(exc).__name__
   # Supplier error bodies can echo secrets. Redact actual key bytes before any persistence.
   keybytes=key.encode();redacted=keybytes in body
   if redacted:body=body.replace(keybytes,b'[REDACTED_API_KEY]')
   meta.update(http_status=code,received_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),secret_echo_redacted=redacted)
   (run/(r['label']+'.body')).write_bytes(body)
   (run/(r['label']+'.metadata.json')).write_text(json.dumps(meta,indent=2)+'\n')
   with (run/'collection_log.jsonl').open('a') as f:f.write(json.dumps(meta)+'\n')
   try:payload=json.loads(body)
   except Exception:payload={}
   good=code==200 and payload.get('status')!='error' and (bool(payload.get('values')) if r['endpoint']=='time_series' else payload.get('close') is not None)
   results.append({'label':r['label'],'http_status':code,'api_status':payload.get('status'),'rows':len(payload.get('values',[])),'payload_obtained':good})
   print(f'{i+1}/{len(reqs)} {r["label"]}: HTTP {code}, data={good}')
   if not good:halt='HTTP/API error or missing data; no authentication/quota workaround';break
 except (KeyboardInterrupt,EOFError):halt='user interrupted'
 finally:key=None;request=None
 from normalize_twelvedata import normalize
 audit=normalize(run)
 access=not halt and args.stage!='collect' and len(results)==len(reqs) and all(x['payload_obtained'] for x in results) and audit['minute_symbol_timezone_interval_verified'] and audit['candidate_exact_execution_cells']==(14 if args.stage=='probe' else 7) and not audit['duplicate_value_conflicts'] and (args.stage!='probe' or (audit['daily_rows']==2 and audit['eod_rows']==2))
 result={'stage':args.stage,'requests_attempted':len(results),'max_attempts':len(reqs),'results':results,'halt_reason':halt,'small_probe_access_verified':access,'provider_account_Basic_status_verified':False,'public_plan_information_is_not_account_verification':True,'audit':audit,'collection_complete':False,'historical_available_at_verified':False,'organizer_feed_match':'unknown','key_saved':False,'run_path':str(run)}
 (run/'stage_result.json').write_text(json.dumps(result,indent=2)+'\n');print('Saved private evidence:',run);print('Inspect stage_result.json and normalized candidates before the next stage.');return 0 if not halt else 2
if __name__=='__main__':
 try:raise SystemExit(main())
 except KeyboardInterrupt:print('Cancelled; key not saved.');raise SystemExit(3)
 except Exception as exc:print('Stopped safely:',type(exc).__name__,'(details omitted to protect credentials)');raise SystemExit(3)
