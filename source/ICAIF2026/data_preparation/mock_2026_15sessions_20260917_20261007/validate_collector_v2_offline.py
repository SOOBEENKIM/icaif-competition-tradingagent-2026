"""Actual saved evidence and in-memory negatives only; no key or network access."""
import copy,hashlib,json,pathlib,shutil,tempfile
import importlib.util
_v2=pathlib.Path(__file__).resolve().parent/'versions/20261008_before_bulk_v3/collect_twelvedata_manual.py'
_spec=importlib.util.spec_from_file_location('preserved_collector_v2',_v2);C=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(C)
C.ROOT=pathlib.Path(__file__).resolve().parent
import twelvedata_raw_validation as V
R=pathlib.Path(__file__).resolve().parent;checks={}
probe=R/'twelvedata_user_runs/20261008T065133752752Z_probe';boundary=R/'twelvedata_user_runs/20261008T070034367037Z_boundary-probe'
spec=C.requests_for('boundary-probe')[0]
md=json.loads((boundary/(spec['label']+'.metadata.json')).read_text());data=json.loads((boundary/(spec['label']+'.body')).read_text())
checks['actual_boundary_780_exact_valid_bars']=V.validate_payload(md,data,spec)['structural_valid'] and len(data['values'])==780
for name,mutate in [
 ('wrong_symbol',lambda x:x['meta'].update(symbol='MSFT')),
 ('wrong_timezone',lambda x:x['meta'].update(exchange_timezone='UTC')),
 ('wrong_interval',lambda x:x['meta'].update(interval='5min')),
 ('missing_minute',lambda x:x['values'].pop(30)),
 ('identical_duplicate',lambda x:x['values'].append(copy.deepcopy(x['values'][-1]))),
 ('nonmonotonic',lambda x:x['values'].reverse()),
 ('nonfinite_price',lambda x:x['values'][0].update(close='NaN')),
 ('null_price',lambda x:x['values'][0].update(open=None)),
 ('negative_price',lambda x:x['values'][0].update(low='-1')),
 ('fractional_volume',lambda x:x['values'][0].update(volume='0.5')),
 ('OHLC_order',lambda x:x['values'][0].update(high='1')),
 ('off_minute_timestamp',lambda x:x['values'][0].update(datetime='2026-09-16 09:30:01')),
 ('outside_regular_session',lambda x:x['values'][0].update(datetime='2026-09-16 16:00:00'))]:
 x=copy.deepcopy(data);mutate(x);checks['reject_'+name]=not V.validate_payload(md,x,spec)['structural_valid']
for key,value in [('http_status',429),('secret_echo_redacted',True),('params',{})]:
 m=copy.deepcopy(md);m[key]=value;checks['reject_metadata_'+key]=not V.validate_payload(m,data,spec)['structural_valid']
audit=V.validate_run(probe,C.requests_for('probe'),'probe')
checks['actual_probe_minute_access_separate_daily_missing']=audit['raw_hash_verified'] and audit['execution_access_verified_AAPL_sample'] and not audit['closing_daily_date_coverage_verified']
checks['both_actual_EOD_quarantined']=len(audit['EOD_candidates_quarantined'])==2 and all(not x['evaluation_eligible'] for x in audit['EOD_candidates_quarantined'])
checks['actual_EOD_date_conflict_preserved']=audit['EOD_candidates_quarantined'][0]['epoch_date_conflict']
ds=C.requests_for('probe')[1];dm=json.loads((probe/(ds['label']+'.metadata.json')).read_text());dd=json.loads((probe/(ds['label']+'.body')).read_text())
# Use ONLY the real Oct6 daily row for an Oct6 date-only positive fixture.
date_spec=copy.deepcopy(C.requests_for('daily-diagnostic')[0]);date_spec['params']['date']='2026-10-06';date_md=copy.deepcopy(dm);date_md.update(label=date_spec['label'],params=date_spec['params'])
v=V.validate_payload(date_md,dd,date_spec)
checks['actual_daily_date_only_no_epoch_forcing']=v['structural_valid'] and v['observed_labels']==['2026-10-06'] and 'date-only' in v['date_mapping']
neg=copy.deepcopy(dd);neg['values'][0]['datetime']='2026-10-06 00:00:00';checks['reject_daily_intraday_label']=not V.validate_payload(date_md,neg,date_spec)['structural_valid']
neg=copy.deepcopy(dd);neg['values'].append(copy.deepcopy(neg['values'][0]));checks['reject_daily_identical_duplicate']=not V.validate_payload(date_md,neg,date_spec)['structural_valid']
checks['actual_Oct7_absence_not_passed']=not V.validate_payload(dict(dm,label=C.requests_for('daily-diagnostic')[0]['label'],params=C.requests_for('daily-diagnostic')[0]['params']),dd,C.requests_for('daily-diagnostic')[0])['structural_valid']
with tempfile.TemporaryDirectory(prefix='offline_hash_test_',dir=R/'validation') as temp:
 t=pathlib.Path(temp)
 for suffix in ('.body','.metadata.json'):shutil.copyfile(boundary/(spec['label']+suffix),t/(spec['label']+suffix))
 shutil.copyfile(boundary/'request_plan.json',t/'request_plan.json');V.seal_raw_run(t,[spec])
 checks['copied_actual_raw_hash_pass']=V.validate_run(t,[spec],'boundary-probe')['raw_hash_verified']
 p=t/(spec['label']+'.body');old=p.read_bytes();p.write_bytes(old+b' ')
 checks['raw_one_byte_tamper_rejected']=not V.validate_run(t,[spec],'boundary-probe')['raw_hash_verified'];p.write_bytes(old)
 p=t/(spec['label']+'.metadata.json');old=p.read_bytes();p.write_bytes(old+b' ')
 checks['metadata_one_byte_tamper_rejected']=not V.validate_run(t,[spec],'boundary-probe')['raw_hash_verified'];p.write_bytes(old)
 (t/'request_plan.json').unlink();checks['missing_plan_rejected']=not V.validate_run(t,[spec],'boundary-probe')['raw_hash_verified']
checks['bulk_locked_with_actual_minute_success']=C.bulk_readiness()['allowed'] is False
checks['all30_never_certified']=not audit['all30symbol_access_verified'] and not audit['whole_evaluation_approved']
checks['historical_asof_not_certified']=not audit['available_at_verified']
# Compare immutable user raw snapshots after tests.
trusted=json.loads((R/'source_metadata/trusted_user_run_hashes_v1.json').read_text())['runs']
checks['original_user_raw_and_metadata_unchanged']=all(hashlib.sha256((R/'twelvedata_user_runs'/run/name).read_bytes()).hexdigest()==h for run,files in trusted.items() for name,h in files.items())
result={'status':'PASS' if all(checks.values()) else 'FAIL','check_count':len(checks),'checks':checks,'network_calls':0,'credentials_read':0,'fixtures':'real user responses; negative mutations in memory or automatically removed temporary copies; no synthetic price artifacts','new_diagnostic_authenticated_runtime_tested':False}
(R/'validation/collector_v2_offline_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));raise SystemExit(0 if all(checks.values()) else 1)
