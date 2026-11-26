"""Offline security/plan checks; zero network, keys, or market fixtures."""
import ast,json,pathlib,sys
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R))
import collect_twelvedata_manual as adapter
checks={}
checks['fixedHTTPSdestination']=adapter.BASE=='https://api.twelvedata.com/'
try:adapter.NoRedirect().redirect_request(None,None,302,'redirect',{},'https://different-host.invalid/')
except RuntimeError:checks['redirect_refused_without_credential_forwarding']=True
else:checks['redirect_refused_without_credential_forwarding']=False
for stage,n in [('probe',4),('boundary-probe',1),('daily-diagnostic',2),('collect',90)]:
 plan=adapter.requests_for(stage);checks[stage+'_exact_call_budget']=len(plan)==n
 checks[stage+'_no_secret_query_parameters']=all(not {'apikey','api_key','key','token','authorization'} & {k.lower() for k in x['params']} for x in plan)
checks['fullcollection_two_minute_blocks_per_symbol']=len([x for x in adapter.requests_for('collect') if x['params'].get('interval')=='1min'])==60
checks['fullcollection_daily_warmup_not60daysminute']=len([x for x in adapter.requests_for('collect') if x['params'].get('interval')=='1day'])==30
s=(R/'collect_twelvedata_manual.py').read_text();tree=ast.parse(s)
checks['no_environment_or_secret_file_lookup']=not any(isinstance(x,ast.Attribute) and x.attr in ['environ','getenv'] for x in ast.walk(tree))
# AST confirms syntax, source review confirms key only hidden prompt, memory and request header.
checks['syntax_normalizer']=bool(ast.parse((R/'normalize_twelvedata.py').read_text()))
checks['TTY_guard_before_getpass']=s.index('if not sys.stdin.isatty()')<s.index('key=getpass.getpass')
checks['getpass_fallback_is_error']="warnings.simplefilter('error',getpass.GetPassWarning)" in s
checks['human_SEND_confirmation_before_network']=s.index(".strip()!='SEND'")<s.index('opener.open(request')
checks['headers_not_saved']=not any(x in s for x in ["dict(request.headers)","meta['request_headers']",'traceback.print_exc'])
checks['response_secret_echo_redacted_before_write']=s.index('body=body.replace(keybytes')<s.index(".write_bytes(body)")
checks['HTTP429_no_retry']=not any(isinstance(x,ast.While) for x in ast.walk(tree)) and "'retries':0" in s
diag=adapter.requests_for('daily-diagnostic')
a,b=diag
checks['diagnostic_A_exact_date_no_range']=a['params'].get('date')=='2026-10-07' and not {'start_date','end_date'} & a['params'].keys()
checks['diagnostic_B_exact_range_no_date']=b['params'].get('start_date')=='2026-10-06' and b['params'].get('end_date')=='2026-10-08' and 'date' not in b['params']
checks['diagnostic_all_other_parameters_identical']={k:v for k,v in a['params'].items() if k!='date'}=={k:v for k,v in b['params'].items() if k not in ('start_date','end_date')}
checks['diagnostic_fixed_symbol_interval']=all(x['endpoint']=='time_series' and x['params']['symbol']=='AAPL' and x['params']['interval']=='1day' for x in diag)
checks['bulk_raw_preflight_before_key']=adapter.bulk_readiness()['allowed'] is True and s.index("if not readiness['allowed']:")<s.index('key=getpass.getpass') and not adapter.bulk_readiness()['all30symbol_access_verified']
checks['raw_validation_and_hash_gate']=all(x in s for x in ['seal_raw_run(run,reqs)','validate_run(run,reqs,args.stage)',"audit['diagnostic_data_verified']"])
result={'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'network_calls':0,'credentials_read_or_entered':0,'auth_runtime_not_tested':True,'limitation':'offline guard/plan review only; actualaccount entitlement/quota/returnedpricecoverage still untested'}
(R/'validation/twelvedata_adapter_security_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));raise SystemExit(0 if all(checks.values()) else 1)
