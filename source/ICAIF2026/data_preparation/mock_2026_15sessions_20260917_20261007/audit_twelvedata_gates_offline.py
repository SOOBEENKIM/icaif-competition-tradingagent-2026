"""Actual-raw standalone boundary validation and current gate negative tests.
No network/auth/secret reads; negative fixtures are IN-MEMORY ONLY and alter
metadata/nulls/duplicates, never invent price values or write test price datasets.
"""
import ast,copy,csv,datetime as dt,decimal,hashlib,json,pathlib
from zoneinfo import ZoneInfo
R=pathlib.Path(__file__).resolve().parent;ET=ZoneInfo('America/New_York');UTC=dt.timezone.utc;D=decimal.Decimal
runs=R/'twelvedata_user_runs';boundary=sorted(runs.glob('*boundary-probe'))[-1];recent=runs/'20261008T065133752752Z_probe'
def read(path):return json.loads(path.read_text())
def jl(path):return [json.loads(x) for x in path.read_text().splitlines() if x]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def strict_minutes(payload,md):
 errors=[];meta=payload.get('meta',{});req=md['params'];vals=payload.get('values',[])
 if md['http_status']!=200 or payload.get('status')!='ok':errors.append('HTTP_API_status')
 if meta.get('symbol')!='AAPL' or req.get('symbol')!='AAPL':errors.append('symbol')
 if meta.get('exchange_timezone')!='America/New_York' or req.get('timezone')!='America/New_York':errors.append('timezone')
 if meta.get('interval')!='1min' or req.get('interval')!='1min':errors.append('interval')
 if meta.get('currency')!='USD':errors.append('currency')
 timestamps=[];number_errors=[];outofrange=[]
 expected=[]
 for day in ['2026-09-16','2026-09-17']:
  start=dt.datetime.fromisoformat(day+'T09:30:00')
  expected.extend((start+dt.timedelta(minutes=i)).strftime('%Y-%m-%d %H:%M:%S') for i in range(390))
 for row in vals:
  label=row.get('datetime');timestamps.append(label)
  if label not in expected:outofrange.append(label)
  try:
   o,h,l,c,v=[D(row[k]) for k in ['open','high','low','close','volume']]
   if not all(x.is_finite() for x in [o,h,l,c,v]) or min(o,h,l,c)<=0 or v<0 or v!=v.to_integral_value() or not l<=min(o,c)<=max(o,c)<=h:number_errors.append(label)
  except (KeyError,TypeError,decimal.InvalidOperation):number_errors.append(label)
 if number_errors:errors.append('invalid_or_null_OHLCV')
 if outofrange:errors.append('out_of_date_time_range')
 if len(timestamps)!=len(set(timestamps)):errors.append('duplicate_timestamp')
 if timestamps!=sorted(timestamps):errors.append('nonmonotonic_timestamp')
 missing=sorted(set(expected)-set(timestamps))
 if missing or len(timestamps)!=780:errors.append('missing_or_extra_expected_minutes')
 targets=[f'2026-09-17 {h:02d}:30:00' for h in range(9,16)];bytime={r['datetime']:r for r in vals}
 if any(t not in bytime for t in targets):errors.append('missing_execution_OPEN')
 warmup=[f'2026-09-16 15:{m:02d}:00' for m in range(30,60)]
 if any(t not in bytime for t in warmup):errors.append('initial_30_completed_minute_warmup_missing')
 return {'pass':not errors,'errors':errors,'rows':len(vals),'missing_minutes':missing,'invalid_minutes':number_errors,'out_of_range':outofrange}

def main():
 before={str(p):sha(p) for run in [boundary,recent] for p in run.glob('*.body')}
 payload=read(boundary/'AAPL_boundary_1min.body');md=read(boundary/'AAPL_boundary_1min.metadata.json');strict=strict_minutes(payload,md)
 rawmap={r['datetime']:r for r in payload['values']};norm=jl(boundary/'inputstore/minute_ohlcv.jsonl');normmap={r['original_datetime']:r for r in norm};panelmap={(r['symbol'],r['execution_et']):r for r in jl(boundary/'evaluation_future_pricestore/exactexecutionpanel.jsonl')}
 values=[]
 for hour in range(9,16):
  label=f'2026-09-17 {hour:02d}:30:00';row=rawmap[label];t=dt.datetime.fromisoformat(label).replace(tzinfo=ET);n=normmap[label];p=panelmap[('AAPL',t.isoformat())]
  values.append({'symbol':'AAPL','round_number':hour-8,'source_datetime_original':label,'source_timezone':'America/New_York','source_open_original_string':row['open'],'execution_ET':t.isoformat(),'execution_UTC':t.astimezone(UTC).isoformat(),'missing':False,'exact_raw_vs_normalized':n['original_ohlcv_strings']['open']==row['open'] and D(str(p['price_open_1m']))==D(row['open']) and p['source_original_datetime']==label,'request_adjust':'none','adjustment_independently_verified':False,'organizer_feed_match':'unknown'})
 # Evaluate precisely the existing AST gate expression against actual saved summaries.
 source=(R/'versions/20261008_before_daily_diag/collect_twelvedata_manual.py').read_text();tree=ast.parse(source)
 node=next(x.value for x in ast.walk(tree) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='access' for t in x.targets))
 compiled=compile(ast.Expression(node),'<existing_gate_expression>','eval')
 class Args:stage='boundary-probe'
 bstage=read(boundary/'stage_result.json');pstage=read(recent/'stage_result.json')
 def gate(audit,stage,results):
  args=Args();args.stage=stage
  return bool(eval(compiled,{'__builtins__':{'len':len,'all':all}},{'halt':None,'args':args,'results':results,'reqs':[None]*len(results),'audit':audit}))
 actual_boundary_gate=gate(bstage['audit'],'boundary-probe',bstage['results']);actual_recent_gate=gate(pstage['audit'],'probe',pstage['results'])
 tests=[]
 variants=[]
 q=copy.deepcopy(payload);q['meta']['symbol']='MSFT';variants.append(('wrong_symbol',q))
 q=copy.deepcopy(payload);q['meta']['exchange_timezone']='UTC';variants.append(('wrong_timezone',q))
 q=copy.deepcopy(payload);q['values'].append(copy.deepcopy(q['values'][100]));variants.append(('identical_duplicate',q))
 q=copy.deepcopy(payload);q['values'][100]['datetime']='2026-09-18 11:10:00';variants.append(('outside_requested_dates',q))
 q=copy.deepcopy(payload);q['values'][100]['open']=None;variants.append(('null_nontarget_OPEN',q))
 q=copy.deepcopy(payload);q['values'][100]['open']='NaN';variants.append(('nonfinite_nontarget_OPEN',q))
 q=copy.deepcopy(payload);q['values'].pop(100);variants.append(('missing_nontarget_minute',q))
 q=copy.deepcopy(payload);q['values'].reverse();variants.append(('nonmonotonic',q))
 q=copy.deepcopy(payload);q['values']=[x for x in q['values'] if x['datetime']!='2026-09-16 15:59:00'];variants.append(('initial_warmup_gap',q))
 for name,q in variants:
  verdict=strict_minutes(q,md);tests.append({'case':name,'strict_raw_check_rejected':not verdict['pass'],'strict_reasons':verdict['errors'],'fixture':'memory_only originalpayload with specified invalid metadata/null/duplication; no pricefabrication'})
 weaknesses=[]
 for name,added in [('duplicate_identical_not_reported_by_current_dedupe',{'raw_duplicate_count':1}),('out_of_range_not_checked_by_current_summarygate',{'raw_out_of_range_count':1}),('null_nontarget_bar_not_checked_by_current_summarygate',{'raw_invalid_OHLCV_count':1}),('missing_nontarget_grid_not_checked_by_current_summarygate',{'raw_expected_grid_missing':1})]:
  a={**bstage['audit'],**added};weaknesses.append({'case':name,'current_expression_accepts_invalid_audit_flag':gate(a,'boundary-probe',bstage['results']),'scope':'gateexpressiondoesnotreadflag; actualnormalizer source review confirmsmissingcheck; no fake pricesor live invocation'})
 # Counterfactual row-count restoration shows existing gate ignores known EOD epoch problem.
 hypothetical={**pstage['audit'],'daily_rows':2,'EOD_epoch_date_conflicts':1};weaknesses.append({'case':'daily_count_only_restored_known_EOD_epochconflict_remains','current_expression_accepts':gate(hypothetical,'probe',pstage['results']),'scope':'hypotheticalsummaryonly; this is NOT an obtained extra dailyrow and neverstoredasdata'})
 eo=[]
 for d in ['2026-10-06','2026-10-07']:
  r=read(recent/('AAPL_eod_'+d+'.body'));epoch=dt.datetime.fromtimestamp(r['timestamp'],UTC).astimezone(ET)
  eo.append({'source_endpoint':'eod','requested_session_date':d,'source_datetime_original':r['datetime'],'source_epoch_timestamp_original':r['timestamp'],'interpreted_epoch_ET':epoch.isoformat(),'source_close_original_string':r['close'],'date_label_match':r['datetime']==d,'epoch_session_date_match':str(epoch.date())==d,'epoch_semantics':'unknown_not_defined_in_public_EODschema','evaluation_use_approved':False,'quarantine_reason':'EOD repeatedepoch/date ambiguity unresolved; preserveasdiagnosticcandidateonly','no_last_minute_close_substitution':True})
 approved={'EOD_candidates':eo,'independent_daily_candidate':{'session_date':'2026-10-06','source_close_original_string':'333.63000','date_label_mapping_supported':True,'source_definition':'vendor_dailyEOD','official_closing_auction_certified':False,'organizer_feed_match':'unknown','complete_daily_scope':False},'missing_daily_session':'2026-10-07','wholeevaluation_run_approved':False}
 (recent/'evaluation_price_approval.json').write_text(json.dumps(approved,ensure_ascii=False,indent=2)+'\n')
 result={'audit_at_UTC':dt.datetime.now(UTC).isoformat(),'boundary_run':str(boundary),'agent_auth_requests':0,'key_reads':0,'boundary_strict_raw_validation':strict,'seven_execution_rows':values,'seven_raw_normalized_match':all(r['exact_raw_vs_normalized'] for r in values),'entitlement_scope':'AAPL1min Sept16/17andOct6/7sample observed; all30symbols notverified; actualBasicplan/quota notaccountverified','closing_data_status':'dailyOct6 obtained; dailyOct7missing; EODepochsunknownandquarantined','existing_gate_actual':{'boundary':actual_boundary_gate,'recent_probe':actual_recent_gate,'full_collection_gate_blocked':not (actual_boundary_gate and actual_recent_gate)},'negative_tests':tests,'all_negative_tests_rejected_by_strict_checker':all(t['strict_raw_check_rejected'] for t in tests),'current_gate_weaknesses':weaknesses,'static_findings':[{'file':'collect_twelvedata_manual.py','line':39,'finding':'bulk trusts savedstage flag, no fresh raw verification'},{'file':'collect_twelvedata_manual.py','line':79,'finding':'gate checks counts/meta/targetOPEN andconflictingduplicates; no rawgrid/allnumbers/EODdatefields'},{'file':'normalize_twelvedata.py','line':26,'finding':'EODsourceepoch not retained; mapping ignores epochorsemanticunknown'},{'file':'normalize_twelvedata.py','line':47,'finding':'equalduplicate silentlydeduplicated without warning'},{'file':'normalize_twelvedata.py','line':40,'finding':'regularhour filter but norequesteddatebounds'},{'file':'normalize_twelvedata.py','line':35,'finding':'daily16:00mappinghardcoded ratherthancalendarlookup; requestedrange noearlyclose butreusablevalidation shouldusecalendar'}],'operator_code_modified':False,'needed_minimal_changes':['freshrawvalidation gate for symbol/interval/timezone/USD/requestbounds/minutegrid/numericintegrity/monotonicity/all duplicates/initial30warmup','retain originaldatetime andepoch separately; EOD unknown-dateepochcandidate staysunapproved; use independentlyverifieddailydateonlyclose','dailyboundary paired2calldiagnosticstage; alterfullcollectionenddateonlyafterconfirmation andrequireexactexpecteddatedcoverage','bulkguard consumes newverified supplementalrun withoutrewriting oldresults; no HTTP200onlypromotion'],'raw_response_hashes_unchanged':all(sha(pathlib.Path(p))==h for p,h in before.items()),'future_data_asof_verified':False,'organizer_feed_match':'unknown'}
 (boundary/'boundary_and_gate_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 with (boundary/'verified_20260917_OPEN.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
 table='\n'.join('|'+r['source_datetime_original']+'|'+r['execution_ET']+'|'+r['execution_UTC']+'|'+r['source_open_original_string']+'|' for r in values)
 report=f'''# boundary与gate独立검증\n\nAAPL 9월16~17일 1분봉 접근은 성공했다. 원본780행, 정확780분 grid, null/숫자부정합/중복/범위밖0, 17일7개executionOPEN 원본·정규화 일치. 원본 timestamp는datetime문자열이고 meta.exchange_timezone=America/New_York이며 EDTUTC−04:00으로변환했다. 16일마지막30완료분봉 예열도확보됐다. 이는AAPL표본이며30종목권한·계정Basic등급·잔여quota는미인증이다.\n\n| 원본 datetime | ET | UTC | 원본OPEN문자열USD |\n|---|---|---|---|\n{table}\n\n체결분봉과종가는분리했다. 10월6일dailyclose333.63000은독립날짜label가격이다. 7일daily는미확보. 두EOD응답의timestamp1791403140 반복·의미미정 문제가남아있어 해당EOD가격은evaluation_use_approved=false로격리했다. 15:59분봉close 대체0. actualasofavailability와organizerfeedmatch는미확인이다.\n\n현재gate의boundary는true지만recentprobe는daily1행때문에false이므로전체수집은blocked다. 기존gate는요약행수/플래그를신뢰하며전체rawdategrid·동일중복·비대상null·EODepoch를재검증하지않는다. 오프라인AST시험에서누락/중복/범위밖auditflag와EODepoch문제를추가해도기존표현식은그항목을읽지않는다. 이는실제추가daily가격을확보했다는뜻이아니다. 메모리에서원본구조만변형한9개negativecase는독립strictchecker가모두거부했다. fake가격dataset/인증/network호출은없다.\n\n최소수정제안: raw기반gate, source_date/epoch/derivedsessionmap/semanticunknown분리, 모든중복보존경고, calendarclose조회, 2호출dailyboundary진단과검증된보완run참조. 운영수집기·normalizer는아직수정하지않았다. 보완시험설계는상위daily_boundary_diagnostic_plan.json, 원인보고는daily_gap_EOD_timestamp_diagnosis_ko.md이다. 먼저사용자가별도승인·직접실행할두일봉요청을설계했으며실행stage/명령은아직추가하지않았다. 전체수집시작0,키조회0,원본수정0.\n'''
 (boundary/'boundary_and_gate_audit_ko.md').write_text(report)
 (boundary/'boundary_audit_SHA256.json').write_text(json.dumps({'raw_files':{pathlib.Path(p).name:h for p,h in before.items() if str(boundary) in p},'verification_files':{n:sha(boundary/n) for n in ['boundary_and_gate_audit.json','verified_20260917_OPEN.csv','boundary_and_gate_audit_ko.md']}},indent=2)+'\n')
 print(json.dumps({'boundary_strict_pass':strict['pass'],'exactSept17OPEN':len(values),'all7normalized_match':all(r['exact_raw_vs_normalized'] for r in values),'negativecases_rejected':sum(t['strict_raw_check_rejected'] for t in tests),'current_gate':result['existing_gate_actual'],'EOD_eval_approved':False,'operationalcode_modified':False,'raw_unchanged':result['raw_response_hashes_unchanged'],'report':str(boundary/'boundary_and_gate_audit_ko.md')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
