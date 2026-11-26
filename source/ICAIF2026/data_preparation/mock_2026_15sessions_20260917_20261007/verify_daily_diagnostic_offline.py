"""Read actual saved diagnostic; independently cross-check fields and mock SEND. No network or secrets."""
import contextlib,copy,csv,datetime as dt,decimal,hashlib,io,json,pathlib,tempfile
from unittest import mock
from zoneinfo import ZoneInfo
import collect_twelvedata_manual as C
from twelvedata_raw_validation import validate_run
R=pathlib.Path(__file__).resolve().parent;ET=ZoneInfo('America/New_York');D=decimal.Decimal
RUN=R/'twelvedata_user_runs/20261008T072646172447Z_daily-diagnostic'
checks={};specs=C.requests_for('daily-diagnostic');audit=validate_run(RUN,specs,'daily-diagnostic');stored=json.loads((RUN/'raw_validation_result.json').read_text());stage=json.loads((RUN/'stage_result.json').read_text())
raw=[json.loads((RUN/(s['label']+'.body')).read_text()) for s in specs];md=[json.loads((RUN/(s['label']+'.metadata.json')).read_text()) for s in specs]
a=raw[0]['values'][0];b={x['datetime']:x for x in raw[1]['values']}
oldrun=R/'twelvedata_user_runs/20261008T065133752752Z_probe';old=json.loads((oldrun/'AAPL_probe_1day.body').read_text());oldmd=json.loads((oldrun/'AAPL_probe_1day.metadata.json').read_text())
checks['raw_hash_reverified']=audit['raw_hash_verified']
checks['fresh_validation_equals_saved']=audit==stored
checks['stage_flags_match_raw']=stage['diagnostic_data_verified']==audit['diagnostic_data_verified'] and stage['closing_daily_date_coverage_verified']==audit['closing_daily_date_coverage_verified']
checks['A_only_Oct7']=len(raw[0]['values'])==1 and a['datetime']=='2026-10-07'
checks['B_exact_Oct6_Oct7']=list(b)==['2026-10-06','2026-10-07'] and len(raw[1]['values'])==2
checks['Oct7_all_fields_equal']=a==b['2026-10-07']
checks['Oct6_all_fields_equal_previous']=b['2026-10-06']==old['values'][0]
checks['metadata_symbol_timezone_interval']=all(x['meta']['symbol']=='AAPL' and x['meta']['exchange_timezone']=='America/New_York' and x['meta']['interval']=='1day' for x in raw)
checks['daily_date_labels_not_epoch']=all(len(x['datetime'])==10 for r in raw for x in r['values'])
checks['date_only_A_and_extended_B_exact']=md[0]['params']==specs[0]['params'] and md[1]['params']==specs[1]['params']
checks['no_duplicates_missing_invalid']=all(not r['errors'] and not r['missing_labels'] and not r['invalid_labels'] for r in audit['request_validations'])
checks['preflight_raw_ready_without_all30_certification']=C.bulk_readiness()['allowed'] and not C.bulk_readiness()['all30symbol_access_verified'] and not stage['all30symbol_access_verified']
checks['historical_availability_not_verified']=not stage['historical_available_at_verified']
# Call the actual main() branch with mocked terminal/input/getpass and a forbidden opener.
# Temporary isolated output root is deleted; no actual credentials or network requests.
class StopBeforeNetwork(Exception):pass
send_results={}
with tempfile.TemporaryDirectory(prefix='send_mock_',dir=R/'validation') as temp:
 for entered,accepted in [('ㄴSEND',False),('SENDㄴ',False),('send',False),('',False),('S END',False),('SEND',True),(' SEND ',True)]:
  sentinel=mock.Mock(side_effect=StopBeforeNetwork)
  with mock.patch.object(C,'ROOT',pathlib.Path(temp)),mock.patch.object(C,'requests_for',return_value=specs),mock.patch('sys.argv',['collector','--stage','daily-diagnostic','--remaining-credits','2']),contextlib.redirect_stdout(io.StringIO()),mock.patch.object(C.sys.stdin,'isatty',return_value=True),mock.patch.object(C.sys.stdout,'isatty',return_value=True),mock.patch.object(C.getpass,'getpass',return_value='OFFLINE_TEST_NONCREDENTIAL'),mock.patch('builtins.input',return_value=entered),mock.patch.object(C.urllib.request,'build_opener',sentinel):
   stopped=False
   try:rc=C.main()
   except StopBeforeNetwork:stopped=True
  passed=stopped if accepted else rc==0 and not sentinel.called
  send_results[repr(entered)]={'expected_accept_after_strip':accepted,'passes':passed,'opener_construct_attempted':sentinel.called,'network_requests':0}
checks['actual_main_rejects_Unicode_prefix']=send_results[repr('ㄴSEND')]['passes']
checks['actual_main_SEND_and_negative_cases']=all(x['passes'] for x in send_results.values())
# Manifest equality and no raw overwrites are rechecked after all mocks.
checks['diagnostic_raw_still_hash_valid']=validate_run(RUN,specs,'daily-diagnostic')['raw_hash_verified']
result={'status':'PASS' if all(checks.values()) else 'FAIL','check_count':len(checks),'checks':checks,'Oct7_original_daily':a,'Oct6_original_daily':b['2026-10-06'],'request_times_UTC':{'previous_range_end_Oct7':oldmd['requested_at_utc'],'new_date':md[0]['requested_at_utc'],'new_range_end_Oct8':md[1]['requested_at_utc']},'end_boundary_inference':'Supported: extending upperbound exposes final date and date-only fetch agrees. Not proved sole cause: previous call was approximately35minutes earlier; no same-time repeat of original range; update/cache behavior cannot be excluded.','SEND_mock_results':send_results,'SEND_conclusion':'actual main accepts only input.strip()==SEND; Unicode prefix ㄴSEND cancels before opener construction. Pasted terminal appearance cause unknown; no history read; no bug found.','EOD_timestamp_semantics':'still unknown and quarantined; daily evidence independent','source_daily_sessionclose_eligible':True,'official_auction_or_organizer_match_verified':False,'historical_available_at_verified':False,'all30_access_verified':False,'manual_bulk_preflight_ready':True,'network_calls':0,'real_credentials_read':0}
(R/'validation/daily_diagnostic_semantic_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if all(checks.values()) else 1)
