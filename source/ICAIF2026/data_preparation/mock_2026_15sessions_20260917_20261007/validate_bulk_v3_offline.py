"""Plan/security/actual-response regression. No real credentials, network or persistent fake price fixtures."""
import copy,datetime as dt,hashlib,io,json,pathlib,shutil,tempfile
from unittest import mock
import collect_twelvedata_manual as C
import twelvedata_raw_validation as V
R=pathlib.Path(__file__).resolve().parent;checks={};reqs=C.requests_for('collect');symbols=json.loads((R/'manifest.json').read_text())['symbols']
checks['90requests_exact30symbols']=len(reqs)==90 and {x['params']['symbol'] for x in reqs}==set(symbols)
checks['two_minute_chunks_plus_one_daily_each']=all(sum(x['params']['symbol']==s and x['params']['interval']=='1min' for x in reqs)==2 and sum(x['params']['symbol']==s and x['params']['interval']=='1day' for x in reqs)==1 for s in symbols)
minute=[x for x in reqs if x['params']['symbol']=='AAPL' and x['params']['interval']=='1min'];grid=[]
for spec in minute:
 md={'label':spec['label'],'endpoint':spec['endpoint'],'params':spec['params'],'http_status':200}
 v=V.validate_payload(md,{'status':'ok','meta':{},'values':[]},spec);grid.append(v['expected_labels'])
checks['3120_each_less_than5000']=all(len(x)==3120<5000 for x in grid)
checks['16sessions6240minutes_no_overlap']=len(set(grid[0])|set(grid[1]))==6240 and not set(grid[0])&set(grid[1])
checks['exact_minute_upperbounds']=minute[0]['params']['start_date']=='2026-09-16T09:30:00' and minute[0]['params']['end_date']=='2026-09-25T15:59:00' and minute[1]['params']['start_date']=='2026-09-28T09:30:00' and minute[1]['params']['end_date']=='2026-10-07T15:59:00'
checks['Sep16_first_round_last30_included']=all('2026-09-16 15:%02d:00'%m in grid[0] for m in range(30,60))
daily=[x for x in reqs if x['params']['interval']=='1day'];spec=daily[0]
v=V.validate_payload({'label':spec['label'],'endpoint':spec['endpoint'],'params':spec['params'],'http_status':200},{'status':'ok','meta':{},'values':[]},spec)
checks['daily75completedlabels_endOct8']=len(v['expected_labels'])==75 and v['expected_labels'][0]=='2026-06-23' and v['expected_labels'][-1]=='2026-10-07' and all(x['params']['end_date']=='2026-10-08' for x in daily)
checks['warmup60_and_evaluation15']=sum(d<='2026-09-16' for d in v['expected_labels'])==60 and sum(d>='2026-09-17' for d in v['expected_labels'])==15
checks['raw_three_stage_preflight_pass']=C.bulk_readiness()['allowed'] and not C.bulk_readiness()['all30symbol_access_verified']
for field in ['raw_hash_verified','execution_access_verified_AAPL_sample','diagnostic_data_verified']:
 with mock.patch.object(C,'validate_run',return_value={'raw_hash_verified':field!='raw_hash_verified','execution_access_verified_AAPL_sample':field!='execution_access_verified_AAPL_sample','diagnostic_data_verified':field!='diagnostic_data_verified'}):
  checks['reject_failed_preflight_'+field]=not C.bulk_readiness()['allowed']
for name,code,payload,action in [
 ('HTTP401',401,{},'halt_auth_or_quota'),('unknown_HTTP403',403,{},'halt_auth_or_quota'),('HTTP429',429,{},'halt_auth_or_quota'),
 ('API401',200,{'status':'error','code':401},'halt_auth_or_quota'),('API429',200,{'status':'error','code':429},'halt_auth_or_quota'),
 ('quota_message',200,{'status':'error','code':400,'message':'API credits exhausted'},'halt_auth_or_quota'),
 ('APIkey_message',200,{'status':'error','code':400,'message':'invalid API key'},'halt_auth_or_quota'),
 ('symbol404',404,{},'continue_individual_request_error'),('symbol400',200,{'status':'error','code':400,'message':'invalid symbol'},'continue_individual_request_error'),
 ('explicit_symbol_plan403',403,{'status':'error','message':'symbol requires subscription plan'},'continue_individual_entitlement_error'),
 ('auth_overrides_plan',403,{'status':'error','message':'invalid API key for subscription plan'},'halt_auth_or_quota'),
 ('server500',500,{},'halt_server_or_redirect'),('redirect302',302,{},'halt_server_or_redirect'),('transport_none',None,{},'halt_connection_or_redirect'),
 ('malformed200',200,[], 'continue_validate_raw')]:
 checks['policy_'+name]=C.response_action(code,payload)==action
checks['secret_echo_halts']=C.response_action(200,{'status':'ok'},True)=='halt_secret_echo'
# Actual source response subset exercises normalized source success, partial coverage and full missing grid.
source_specs=[C.requests_for('boundary-probe')[0],C.requests_for('daily-diagnostic')[1]]
source_runs=[R/'twelvedata_user_runs/20261008T070034367037Z_boundary-probe',R/'twelvedata_user_runs/20261008T072646172447Z_daily-diagnostic']
original_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for run in source_runs for p in run.glob('*') if p.is_file()}
with tempfile.TemporaryDirectory(prefix='bulk_offline_',dir=R/'validation') as temp:
 t=pathlib.Path(temp);(t/'request_plan.json').write_text(json.dumps({'stage':'collect','requests':source_specs}))
 for source,spec in zip(source_runs,source_specs):
  for ext in ['.body','.metadata.json']:shutil.copyfile(source/(spec['label']+ext),t/(spec['label']+ext))
 V.seal_raw_run(t,source_specs);audit=V.validate_run(t,source_specs,'collect');manifest=C.finalize_bulk(t,source_specs,audit,None,2)
 summary=manifest['normalization'];checks['actual_subset_normalizes780minutes_2daily']=summary['minute_rows']==780 and summary['daily_rows']==2
 checks['separate_source_execution_success_organizer_unknown']=summary['source_status_counts']['execution']=={'success':7,'missing':3143} and all(json.loads(x)['organizer_feed_match']=='unknown' for x in (t/'evaluation_future_pricestore/exactexecutionpanel.jsonl').read_text().splitlines())
 checks['separate_source_close_success_EOD_unused']=summary['source_status_counts']['sessionclose']=={'success':2,'missing':448} and manifest['EOD_candidates_used']==0
 checks['source_status_not_historical_availability']=all(json.loads(x)['status']=='success' and not json.loads(x)['available_at_verified'] for x in (t/'inputstore/minute_ohlcv.jsonl').read_text().splitlines())
 checks['daily_date_only_start_unknown']=all(json.loads(x)['bar_start_et'] is None for x in (t/'inputstore/daily_ohlcv.jsonl').read_text().splitlines())
 checks['missing_report_only_exact_targets']=(t/'missing_report.csv').exists() and summary['price_substitutions']==0
 # Missing-only failure retains exact observed valid bars, with independent range-incomplete flag.
 missingaudit=copy.deepcopy(audit);r=missingaudit['request_validations'][0];r.update(structural_valid=False,errors=['missing_expected_cells'],missing_labels=['2026-09-16 09:30:00'])
 m=C.finalize_bulk(t,source_specs,missingaudit,None,2)
 checks['missing_only_range_flag_separate']=m['request_status_counts']['partial_missing']==1 and m['normalization']['minute_rows']==780 and all(not json.loads(x)['source_request_range_complete'] for x in (t/'inputstore/minute_ohlcv.jsonl').read_text().splitlines())
 badaudit=copy.deepcopy(audit);badaudit['request_validations'][0].update(structural_valid=False,errors=['meta_symbol'])
 m=C.finalize_bulk(t,source_specs,badaudit,None,2);checks['wrong_symbol_excluded_not_substituted']=m['normalization']['minute_rows']==0 and m['normalization']['source_status_counts']['execution']['success']==0
checks['original_real_source_files_unchanged']=all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in original_hashes.items())
# Run actual main guards using mock hidden input, but stop before creating an opener.
class BeforeNetwork(Exception):pass
with tempfile.TemporaryDirectory(prefix='bulk_send_',dir=R/'validation') as temp:
 for entered,accept in [('ㄴSEND',False),('SEND',True)]:
  sentinel=mock.Mock(side_effect=BeforeNetwork)
  with mock.patch.object(C,'ROOT',pathlib.Path(temp)),mock.patch.object(C,'requests_for',return_value=reqs),mock.patch.object(C,'bulk_readiness',return_value={'allowed':True,'state':'READY','raw_revalidated_runs':{}}),mock.patch('sys.argv',['collector','--stage','collect','--remaining-credits','90']),mock.patch('sys.stdout',new=io.StringIO()):
   with mock.patch.object(C.sys.stdout,'isatty',return_value=True),mock.patch.object(C.sys.stdin,'isatty',return_value=True),mock.patch.object(C.getpass,'getpass',return_value='OFFLINE_TEST_NONCREDENTIAL'),mock.patch('builtins.input',return_value=entered),mock.patch.object(C.urllib.request,'build_opener',sentinel):
    stopped=False
    try:rc=C.main()
    except BeforeNetwork:stopped=True
  checks['bulk_SEND_'+('accept' if accept else 'reject_Unicode')]=stopped if accept else rc==0 and not sentinel.called
 with mock.patch.object(C,'requests_for',return_value=reqs),mock.patch.object(C,'bulk_readiness',return_value={'allowed':False,'state':'BLOCKED','raw_revalidated_runs':{}}),mock.patch('sys.argv',['collector','--stage','collect']),mock.patch.object(C.getpass,'getpass') as getkey,mock.patch('sys.stdout',new=io.StringIO()):
  rc=C.main()
 checks['failed_preflight_never_prompts_key']=rc==3 and not getkey.called
result={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'check_count':len(checks),'network_calls':0,'real_credentials_read':0,'authenticated_runtime_tested':False,'fixtures':'real saved source subsets plus in-memory negatives and removed temp directories; no synthetic prices persisted'}
(R/'validation/bulk_v3_offline_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));raise SystemExit(0 if all(checks.values()) else 1)
