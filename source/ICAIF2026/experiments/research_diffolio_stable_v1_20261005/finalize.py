"""Final local verification, two reserved existingRuflo reviews, and Korean report."""
import os,sys,json,time,subprocess,hashlib,fcntl,datetime,platform,importlib.metadata
from pathlib import Path
import numpy as np,pandas as pd
from common import H,R,write,sha,now,Budget
SEEDS=[20261004,20261005]
def read(p):return json.loads(Path(p).read_text())
def table(df,columns):
 if df.empty:return '(결과 없음)'
 def value(x):
  if pd.isna(x):return '—'
  if isinstance(x,(float,np.floating)):return f'{x:.6f}'
  return str(x)
 return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(value(r[c]) for c in columns)+' |' for _,r in df.iterrows())
def environment():
 import torch
 write('environment_lock.json',{'utc':now().isoformat(),'python':sys.version,'python_executable':sys.executable,'platform':platform.platform(),'machine':platform.machine(),'cpu_count':os.cpu_count(),'MPS_available_in_actual_environment':torch.backends.mps.is_available(),'torch_threads_for_science':4,'packages':{p:importlib.metadata.version(p) for p in ['torch','numpy','pandas','scipy','scikit-learn','pyarrow','jsonschema','matplotlib']},'isolated_extra_deps':'deps/PyMuPDF1.28.2,openpyxl3.1.5','network':'Freehistorical data alreadyacquired; no paidkeys/livefeeds/financialLLM','browser':'web search tool, no Safari/Chrome GUI'})

def flow_example():
 z=np.load(H/'features.npz');out={}
 for n in ['D','S']:
  p=H/'accounts'/f'{n}_{SEEDS[0]}_2025_annual/rounds.json'
  if not p.exists():continue
  rows=read(p);r=rows[0];d=r['time'][:10];j=list(z['days']).index(d);samples=np.load(H/'forecasts'/f'{n}_{SEEDS[0]}_train2024'/(d+'.npz'))['samples'];first=samples if n=='D' else np.expm1(samples[:,0]);native=samples if n=='D' else np.expm1(samples.sum(axis=1));context={'asset_shape':[1,*z['asset'][j].shape],'macro_shape':[1,*z['market'][j].shape]} if n=='D' else {'macro_shape':[1,*z['stable_macro'][j].shape],'corporate_shape':[1,*z['stable_corporate'][j].shape]}
  out[n]={'date':d,'cutoff':d+' 09:09 ET','last_complete_price_day':str(z['days'][j-1]),'last_known_R1_interval':[str(z['days'][j-2]),str(z['days'][j-1])],'D_input_history_start':str(z['days'][max(0,j-63)]),'context_shapes':context,'sample_shape':list(samples.shape),'past_raw_values_first4':dict(zip(z['symbols'][:4],z['lastclose'][j,:4].tolist())),'native_forecast_mean':dict(zip(z['symbols'],native.mean(axis=0).tolist())),'native_forecast_std':dict(zip(z['symbols'],native.std(axis=0,ddof=1).tolist())),'common_firststep_forecast_mean':dict(zip(z['symbols'],first.mean(axis=0).tolist())),'stock_weights':dict(zip(z['symbols'],r['target_weights'] or [None]*30)),'cash_target':r['cash_target'],'delta_shares':dict(zip(z['symbols'],r['delta'])),'gross':r['gross'],'fee':r['fee'],'cash_after':r['cash'],'end_nav_first_R1_period':r['end_nav'],'end_nav_until_next_R1':next(x['end_nav'] for x in rows if x['round_id']==f'official-{d}-r7'),'intraday_HOLD_gross':sum(x['gross'] for x in rows[1:7]),'all_weights_actual':True}
  held=np.asarray(r['shares'],float);used=np.asarray(r['prices_used'],float);postnav=r['pre_nav']-r['fee'];actual=np.where(held!=0,held*used/postnav,0.)
  out[n].update(actual_post_fee_stock_weights=dict(zip(z['symbols'],actual.tolist())),actual_cash_weight=r['cash']/postnav,actual_status=r['status'],target_available=r['target_weights'] is not None,forecast_quality_context='See support_fallback_by_date_'+str(2025)+'.csv; invalidoutput wholeHOLD doesnotmeanallcash oromitteddate',example_scope='Firstactual2025R1 evenifHOLD; None target isnotanallzeroTARGET')
 write('actual_flow_example.json',out);return out

def missing_execution_case():
 # Two controlled omissions; original quote data remains unchanged.
 import engine,agent
 days=read(H/'evaluation_windows.json')['operations_2024_two_days']
 for sub,tag,missingday in [('missing_execution_fixture','TEST_MISSING_EXECUTION_14',0),('missing_held_overnight_fixture','TEST_MISSING_HELD_OVERNIGHT_14',1)]:
  root=H/'verification'/sub;folder=root/'accounts'/tag
  if (folder/'sealed.json').exists():continue
  root.mkdir(parents=True,exist_ok=True)
  with np.load(H/'quotes.npz') as z:payload={k:z[k].copy() for k in z.files}
  row=int(np.flatnonzero(np.char.startswith(payload['times'],days[missingday]))[0]);original=float(payload['quotes'][row,0,0]);payload['quotes'][row,0,0]=np.nan;np.savez_compressed(root/'quotes.npz',**payload)
  for n in ['features.npz','allocators.py','agent.py']:
   if not (root/n).exists():(root/n).symlink_to(H/n)
  original_h=engine.H;original_write=engine.write;agent_write=agent.write
  def fixturewrite(rel,obj):
   dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n')
  engine.H=root;engine.write=fixturewrite;agent.write=fixturewrite
  try:engine.account(tag,days,model='B2')
  finally:engine.H=original_h;engine.write=original_write;agent.write=agent_write
  rows=read(folder/'rounds.json');r=rows[missingday*7]
  assert r['status']=='EXECUTION_MISSING_HOLD' and r['gross']==r['fee']==0
  assert r['cash']==r['cash_before'] and r['shares']==r['shares_before']
  for a,b in zip(rows,rows[1:]):assert abs(a['end_nav']-b['pre_nav'])<1e-7
  if missingday==0:assert r['cash']==1e6 and all(x==0 for x in r['shares']) and rows[7]['status']=='TARGET_EXECUTED'
  else:assert rows[0]['status']=='TARGET_EXECUTED' and r['shares'][0]>0
  write('verification/'+sub+'/fixture.json',{'scope':'Controlled omission of ONE historical execution open; notfinancialcomparison','days':days,'row':row,'symbol_index':0,'symbol':str(payload['symbols'][0]),'field_index':0,'original_price':original,'replacement':None,'original_quotes_sha256':sha(H/'quotes.npz'),'fixture_quotes_sha256':sha(root/'quotes.npz'),'account':str(folder),'new_account_attempts':1,'missingday_index':missingday,'missing_round_preserves_shares_and_cash':True,'consecutive_endpoint_pre_nav_equal':True,'original_quotes_unchanged':True})

def core_source_packet():
 names=['models.py','train.py','prepare_data.py','build_factor_asof.py','predict.py','allocators.py','agent.py','engine.py','common.py','study.py','analysis_results.py','audit_all.py','independent_verification.py','independent_verification_corrected.py','diagnose_support.py','versions/pre_S_durability/train.py','versions/pre_weight_sum_roundoff/agent.py','rounding_recovery.py','finalize.py'];parts=[]
 for n in names:parts.append('\n===== '+n+' SHA256 '+sha(H/n)+' =====\n'+(H/n).read_text())
 parts.append('\n===== originalfeeledger =====\n'+(R/'experiments/model_comparison_v1_20261003/ledger.py').read_text());(H/'reviews/final_sources.txt').write_text(''.join(parts))

def final_reviews():
 core_source_packet();fit_summary={}
 for p in (H/'fits').glob('*/completed.json'):
  c=read(p);logs=read(p.parent/'training_log.json');fit_summary[p.parent.name]={'completed':c,'first_loss':logs[0],'last_loss':logs[-1],'minimum_noise_MSE':min(x['noise_mse'] for x in logs),'started_source_hashes':read(p.parent/'started.json')['source_hashes'],'source_sha256':read(p.parent/'started.json')['source_hashes']['train'],'current_train_source_sha256':sha(H/'train.py'),'lineage_note':'Ddevelopment actualsource predates S-onlydurability interval500; archivedpre_S_durability/train.py; D math unchanged. Use startedhashes ratherthancurrentfile foractualfitidentity.','training_log_sha256':sha(p.parent/'training_log.json')}
 write('reviews/final_fit_summary.json',fit_summary)
 (H/'reviews/final_results.txt').write_text(''.join('\n=== '+n+' ===\n'+(H/n).read_text() for n in ['annual_comparison.csv','window_comparison.csv','rank_comparison.csv','short_window_rank_summary.csv','ablation.csv','prediction_diagnostic_summary.csv','support_fallback_summary.csv']))
 write('reviews/final_verification_packet.json',{'development_core_cost_review_2024':read(H/'verification/development_core_cost_review_2024.json'),'development_core_cost_review_2025':read(H/'verification/development_core_cost_review_2025.json'),'time_accounting':__import__('analysis_results').time_accounting(),'weight_roundoff_recovery':read(H/'verification/S_weight_roundoff_recovery.json'),'agent_roundoff_legacy_compatibility':read(H/'verification/agent_roundoff_cache_compatibility.json'),'independent_account_audit':read(H/'independent_verification_report.json'),'causality':read(H/'causality_verification.json'),'availability':read(H/'availability_and_purge_verification.json'),'operations':read(H/'operations_verification.json'),'preservation':read(H/'preservation_check.json'),'factor_availability':read(H/'factor_availability_report.json'),'information_time_correction':read(H/'factor_availability_correction_started.json'),'model_output_validity_2024':read(H/'model_validity_2024.json'),'model_output_validity_2025':read(H/'model_validity_2025.json'),'D_support_source_diagnosis':read(H/'verification/D_invalid_support_source_diagnosis.json'),'core_scope':read(H/'reviews/review_scope.json'),'temporal_close_carry_amendment':read(H/'reviews/temporal_close_carry_amendment.json'),'recovery_diagnosis':read(H/'recovery_diagnosis_20261005.json')})
 budget=Budget()
 for role in ['core_review','financial_review']:budget.use('workers',1,'ds_final_review_20261005/'+role)
 write('reviews/final_budget_snapshot.json',read(H/'budget_ledger.json'))
 names=['reviews/final_sources.txt','reviews/papers_combined.txt','paper_to_code_matrix.csv','reviews/final_fit_summary.json','reviews/final_results.txt','reviews/final_verification_packet.json','training_config.json','data_contract.json','prediction_and_execution_contract.json','freeze_manifest.json','reviews/final_budget_snapshot.json']
 packet={'research_id':'research_diffolio_stable_v1_20261005','scope':'Full equations/source/matrix plus actualfit/sample diagnostics and financial/causality/independent arithmetic results. Readonly review; no rerun or privatefiles/network. Publicmethodsource and aggregate auditonly.','hashes':{n:sha(H/n) for n in names},'frozen2025evaluation':True,'not_original_benchmark_reproduction':True};write('reviews/final_packet.json',packet)
 inputs={Path(n).name:str((H/n).relative_to(R)) for n in names};inputs['packet.json']=str((H/'reviews/final_packet.json').relative_to(R))
 tasks=[]
 for role,description in [('core_review','Review two papers core equations and paper_to_code_matrix against CURRENT source; sourceattention dimensions, DDIM schedule/loss/corr, conditionalUNet/macro/fullgate/productjoint assumption, recursiveKalman/normalization/BL equations, horizon/timestamps/purge/fit quantity/loss/samples. Check targetnormalization and resource-adaptation disclosure; do notrequireoriginaldataresults or profitability. Specifically identify actualblocking core/numerical/leakageerrors vs disclosed adaptation/uncertainty. Fullpapers andfit summaryprovided. Also inspect durability-only checkpoint writes and unknown-process-exit recovery fit/time accounting. Prior budgetguard approval isnotalone fullcoreapproval.'),('financial_review','Independently review CURRENT source/actualaggregates: cash/shares/initialfee/HOLD/overnight/finalclose/earlycalendar metrics4/rankscandidategroups, cost0fixedtargets/matchedexposure/ensemble, causal-isolationtest scope, final freeze and2025 no retuning, allaccount original independentcheckerhash/provenance, rootamended close-before-overnight chronology and TWO missingexecution fixtures plus archived accounts, maxerrors, restart/duplicate/full30schema, worker/fits/time caps. No actualrawreplay claim frompacket. Numerical/domain failures mustnotbe approved asvalidnormalmodeloutput. Distinguish completedaccounting/fallback-aware strategycomparison from invalidgenerative samples and unverifiedadoption. Checkphysical-invaliddates/HOLDcashshares, no hiddenclip/drop and adapter-only ensemblefeasibility distinction. No realserverreadyclaim.')]:
  tasks.append({'id':role,'role':'reviewer','description':description+' Return approve ifno blockingerrors or reject withspecificfile/line/evidence. Record actual scope andinputdigest.','inputs':inputs,'depends_on':[],'timeout_seconds':900})
 spec={'id':'ds_final_review_20261005','reasons':['independent_review'],'max_workers':2,'max_elapsed_seconds':1000,'uses_stress_for_tuning':False,'tasks':tasks};write('reviews/final_bundle.json',spec)
 env=os.environ.copy();env['PATH']='/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS:'+env.get('PATH','')
 with (H/'reviews/final_worker_stdout.log').open('x') as f:
  proc=subprocess.run([sys.executable,str(R/'scripts/research_orchestrate.py'),'run','--spec',str(H/'reviews/final_bundle.json')],env=env,cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=1050)
 results={}
 for role in ['core_review','financial_review']:
  q=R/'orchestration/ruflo/runs/ds_final_review_20261005/workers'/role/'execution.json'
  if not q.exists():results[role]={'decision':'missing','returncode':proc.returncode};continue
  e=read(q);budget.duration('worker_time',e['elapsed_seconds'],'ds_final_review_20261005/'+role);write('reviews/final_'+role+'.json',e);assert e['input_digest']==e['result']['reviewed_artifact_digest'];results[role]=e['result']
 assert all(sha(H/n)==v for n,v in packet['hashes'].items()),'REVIEWED_ARTIFACT_CHANGED'
 write('reviews/final_review_results.json',results);return results

def preservation():
 x=read(H/'protected_manifest.json');changed=[];missing=[]
 for n,digest in x['files'].items():
  p=R/n
  if not p.exists():missing.append(n)
  elif sha(p)!=digest:changed.append(n)
 write('preservation_check.json',{'utc':now().isoformat(),'protected_files_checked':len(x['files']),'changed_protected_files':changed,'missing_protected_files':missing,'raw_sha256':sha(R/'data/raw/hourly_market_data_2021_2026.parquet'),'passed':not changed and not missing});assert not changed and not missing

def report(complete,reviews):
 annual=pd.read_csv(H/'annual_comparison.csv');ranks=pd.read_csv(H/'short_window_rank_summary.csv');diag=pd.read_csv(H/'prediction_diagnostic_summary.csv');ab=pd.read_csv(H/'ablation.csv');flow=read(H/'actual_flow_example.json');audit=read(H/'independent_verification_report.json');actual=read(H/'budget_ledger.json')['actual'];fitrows=[]
 for p in sorted((H/'fits').glob('*/completed.json')):
  c=read(p);fitrows.append({'fit':p.parent.name,'rows':c['scaler']['train_rows'],'steps':c['steps'],'effective_epochs':c['effective_epochs'],'seconds':c['seconds'],'parameter_change_L2':c['parameter_change_l2']})
 fits=pd.DataFrame(fitrows)
 numerical=[x for yr in [2024,2025] for x in read(H/f'model_validity_{yr}.json')['model_results']];all_numeric=bool(numerical) and all(x['model_numeric_domain_pass'] for x in numerical)
 text='# Diffolio·STABLE 논문 핵심 방법의 자체 구현 및 ICAIF 적용 비교\n\n작성 시각: '+now().astimezone(datetime.timezone(datetime.timedelta(hours=9))).isoformat()+' KST\n\n'+('실제 안전fallback정책 계좌의 기본 금융 비교 실행·검산 완료.' if complete else '부분 완료 또는 검토 차단. status와 독립 리뷰의 미해결 사항을 확인한다.')+' 논문 원형 데이터의 성과 완전 재현이 아니다. 실전 운영 준비 완료를 의미하지 않는다.\n\n'
 text+='생성모델의 수치·물리유효성 전체 통과='+str(all_numeric)+'. 예측 유효성 실패 모델='+str([str(x["year"])+"/"+x["model"]+"/"+str(x["seed"]) for x in numerical if not x["model_numeric_domain_pass"]])+'. 회계 검산을 생성 샘플 유효성 승인으로 읽으면 안 된다.\n\n'
 text+='## 구현·입출력과 변경\n\nDiffolio는 63일 수익률·10개 자산 특성 및 8개 macro에서 자산 cross-attention→시장 self-attention으로 잡음을 예측하고 DDIM50/100개 공동 수익률 샘플을 생성한다. GOP가 비용과 long-only·30% cap·현금을 고려해 비중을 결정한다. STABLE은 5종 거시 proxy와 재귀 Kalman 기업 조건에서 조건부 UNet의 macro/full 잡음과 학습 gate를 결합해 DDIM30/50개 20일 log 경로를 생성한다. 누적 simple return view와 prior를 Black–Litterman으로 결합해 제약 Sharpe 배분한다. STABLE은 조건부 종목 독립 생성이며 학습된 cross-asset joint coupling을 주장하지 않는다.\n\n원문의 미상 UNet/Kalman/schedule 세부는 등록한 자체 선택이다. ICAIF R1→R1 target, 일별 갱신·장중 실제 수량 HOLD, 종목별 target 정규화, Diffolio batch32(원문1024; 별도 자원 표4096), covariance intensity 근사 및 shrinkage, cash/cap, 0.1% fee를 적용했다. 원문 Diffolio100000 update와 STABLE200 epoch는 완료 로그로 확인한다. 문헌 결과는 Diffolio 비용 후 Table4 Ret≠CR·monthly one-wayTO≠round buy+sellTO; STABLE 원문 Sharpe1.85/MDD7.82%에 미확인 CR/TO/비용을 채우지 않는다.\n\n'
 text+='## 환경·학습 실사용\n\n환경은 environment_lock.json, 입력·데이터·출처는 data_contract.json/history_provenance.json, 상세 수식 연결은 paper_to_code_matrix.csv에 보존했다.\n\n'+table(fits,list(fits.columns))+'\n\n'
 text+='## 연간 실제 성과와 두 seed\n\nCR는 누적수익률, MDD는 양의 최대 낙폭, turnover는 라운드 평균 buy+sell/B다. 2025는 설정 동결 후 역사 평가이며 이전 연구에서 본 구간이라 완전 독립 holdout이 아니다.\n\n'+table(annual,['year','candidate','seed','CR','Sharpe','MDD','turnover','fees','exposure'])+'\n\n'
 text+='## 네 단기 창 순위\n\n같은 seed·창·후보 집합에서 동률 평균 순위 후 네 지표 평균을 계산했다. 연간 표와 별개다. 기본5와 앙상블6 집합을 섞지 않는다. seed_mean_range.csv에는 두 seed 평균·범위가 있다.\n\n'+table(ranks,list(ranks.columns))+'\n\n'
 support=pd.read_csv(H/'support_fallback_summary.csv')
 text+='## 모델 출력 유효성과 fallback 포함 계좌의 구분\n\n아래 기본 금융 성과는 안전 HOLD/fallback이 포함된 실제 정책 계좌다. 정상 예측만의 성과나 물리 제약 검증 통과로 부르지 않는다. invalid sample/guard 실패 때 실제 수량·현금을 유지했고 전액 현금 목표로 바꾸지 않았다. 저장 sample을 clip/drop하지 않았다. 날짜·invalid율·현금/주식 노출·거래·fee는 support_fallback_by_date_2024/2025.csv와 groups 파일에 있다. 조건별 실제 day수익 평균은 서로 다른 날짜군의 기술 통계이며 causal alpha나 연간 CR가 아니다.\n\n'+table(support,[c for c in ['year','model','seed','model_numeric_domain_status','origins','native_invalid_origins','native_invalid_elements','allocator_guard_HOLD_origins','pipeline_HOLD_origins','mean_cash_fraction_guard_HOLD','pipeline_CR_including_HOLD'] if c in support])+'\n\n'
 text+='첫 D2024 seed1은 97origins의229/756000samples≤−1로 HOLD했다. 단위·purged train scaler·inverse·표준 DDIM oracle은 통과했고 원문에 individualsample invalid처리 규칙은 확인되지 않았다. terminalalpha_bar≈4.04e−5에서 초기ε오차 증폭≈157.41이나 이것이 실제 원인이라고 확정하지 않는다. 추가 D과학변경 잔여0이며 증명된 구현 버그 없으므로 숨은clip·재학습으로 개선하지 않았다. 진단근거 verification/D_invalid_support_source_diagnosis.json.\n\n'
 text+='## 예측·비용·현금·배분 원인 분리\n\n'+table(diag,[c for c in ['year','model','seed','horizon','MSE','bias','RankIC','CRPS','EnergyScore','coverage_50','coverage_80','coverage_90','width_90','signal_above_roundtrip_20bp_fraction'] if c in diag])+'\n\n'
 text+='같은 target 경로의 cost0 및 native 비용 계좌 비교로 비용 영향을 분리했다. matched는 사전 target 노출을 유지하며 종목만 동일비중으로 바꿔 이후 drift 차이가 생길 수 있다. S_GOP는 STABLE 첫 단계와 Diffolio와 같은 GOP를 사용한 공통 horizon·배분기 대조다. EMP_HISTORY120은 당시 완료된 120개 과거 R1 수익률 분포다. 이는 미래 수익으로 현금 비중을 역산한 대조가 아니다. 비용을 넘는 signal 비율의 20bp는 진단용 왕복 명목 문턱이며 투자 채택 문턱이 아니다.\n\n'+table(ab,[c for c in ['kind','account','CR','Sharpe','MDD','turnover','fees','exposure'] if c in ab])+'\n\n'
 choice=read(H/'ensemble_registration.json');text+='앙상블: '+json.dumps(choice,ensure_ascii=False)+'. 고정50/50이며 수익성 gate 없이 가용·유효target을 만드는 adapter/fallback 경로의 기능·예산으로 판단했다. 이 choice는 모든 원sample의물리유효성 PASS를 의미하지 않는다. 한쪽target=None이면 해당E계좌도 수량HOLD로 기록하며 날짜를 삭제하지 않는다. D에는 첫금융평가 전에 월말+45일 요인 가용 시각을 적용하는 한 가지 정보시각 변경을 등록했다. 최초 unlagged학습은 중단checkpoint·실패1회로 보존했다. 원래10개 특성과756일정의·신경망구조를 유지했고 2024수익으로 설정을 탐색하지 않았다. factor_availability_report.json에 실제표본수와 시각검증이 있다.\n\n'
 for yr in [2024,2025]:
  sub=annual[(annual.year==yr)&annual.candidate.isin(['D','S'])]
  if not sub.empty:
   means=sub.groupby('candidate')[['CR','Sharpe','MDD','turnover']].mean();text+=f'{yr} 두 seed 평균에서 '+', '.join(m+' 우위='+str(means[m].idxmax() if m in ['CR','Sharpe'] else means[m].idxmin()) for m in means.columns)+'.\n\n'
 bas=annual[(annual.year==2025)&(annual.candidate=='B1')];models=annual[(annual.year==2025)&annual.candidate.isin(['D','S'])]
 winners=[]
 if not bas.empty:
  b=bas.iloc[0]
  for n,g in models.groupby('candidate'):
   m=g[['CR','Sharpe','MDD','turnover']].mean()
   if m.CR>b.CR and m.Sharpe>b.Sharpe:winners.append(n)
 text+='채택 판단: '+('기준 B1 대비 CR·Sharpe 평균 우위 관찰='+','.join(winners)+'; 나머지 지표와 seed·창 안정성을 함께 확인해야 한다.' if winners else '기준 B1 대비 두 seed 평균 CR와 Sharpe를 모두 개선한 채택 후보 없음.')+' 이는 공식 합격 기준이 아니라 보고용 기술 통계다. 비-PIT macro·미확인 가격 정책·과거 구간 반복 노출 때문에 실전 채택을 확정하지 않는다.\n\n'
 text+='## 실제 시점 전체 흐름\n\n'
 for n,x in flow.items():
  text+=n+': '+x['date']+' cutoff09:09 ET, lastcompleted='+x['last_complete_price_day']+', latestR1='+str(x['last_known_R1_interval'])+', context='+str(x['context_shapes'])+', samples='+str(x['sample_shape'])+'. 과거 raw 4종='+str(x['past_raw_values_first4'])+'. R1 gross='+str(x['gross'])+', fee='+str(x['fee'])+', cash_after='+str(x['cash_after'])+', nextR1 NAV='+str(x['end_nav_until_next_R1'])+', intraday HOLD gross='+str(x['intraday_HOLD_gross'])+'.\n\n'
  text+='실제상태='+x['actual_status']+', target가용='+str(x['target_available'])+', 실제cash비중='+str(x['actual_cash_weight'])+'. 아래target가 None이면 HOLD이며 실제보유비중 열은 별도다.\n\n'
  ss=pd.DataFrame({'symbol':list(x['stock_weights']),'actual_post_fee_stock_weight':list(x['actual_post_fee_stock_weights'].values()),'forecast_native_mean':list(x['native_forecast_mean'].values()),'forecast_native_std':list(x['native_forecast_std'].values()),'target_weight':list(x['stock_weights'].values()),'delta_shares':list(x['delta_shares'].values())});text+=table(ss,list(ss.columns))+'\n\ncash target='+str(x['cash_target'])+'. full source: actual_flow_example.json.\n\n'
 text+='## 검산·리뷰·보존·미확인\n\n독립 worker가 작성한 별도 수식 검산기의 모든 봉인 계좌 검증: passed='+str(audit['passed'])+', accounts='+str(audit['accounts_checked'])+', 실패='+str(len(audit['failures']))+', tolerance abs1e-7/rel1e-9, 최대 오차='+str(max(audit['maxerrors'].values(),default=0))+'. code hashes와 필드별 최대 오차는 independent_verification_report.json에 있다. 원 독립 worker 검산기 SHA는 보존했다. root가 일말 close를 다음 open보다 먼저 반영하는 시간 순서만 수정한 별도 검산기를 신규 계좌에 적용했다. 과거 버전 봉인 계좌는 원 검산기를 사용했다. 최종 금융 리뷰는 수정 범위와 두 결측 fixture를 포함한다. cost0 fee 선택과 필드별 오차 집계는 별도 wrapper다. 작성자 자체 확인을 독립 작성 검산으로 혼동하지 않는다.\n\n보호 파일 '+str(read(H/'preservation_check.json')['protected_files_checked'])+'개 hash 확인, 변경/누락0. 미래 label/가격 변조 테스트는 과거 tensor·현재 계좌를 고정한 추론 격리 검증이고 raw preprocessing 전체를 재생성한 검증은 아니다. timestamp 의존성·학습 purge를 별도로 확인했다. 14round restart·중복 방지·30종목 decision schema는 로컬 검증이며 실제 서버 HOLD 동작은 미확인이다.\n\n독립 리뷰: '+json.dumps({k:{'decision':v.get('decision'),'summary':v.get('summary')} for k,v in reviews.items()},ensure_ascii=False)+'\n\n'
 text+='bar 시작/종료 의미, 공식 close와 마지막 제공 close 차이, 배당 조정 정책은 미확인이다. 분할은 연구용 조정 가격·합성 수량 가정으로 이중 반영하지 않았다. Yahoo2017–20 quoteclose와 GE/T 단위 anchor는 provenance에 남겼고 anchor 알려지기 전 Jan4행은 제외했다. macro는 최신 개정 역사+45일 지연이므로 정확한 point-in-time 인증이 아니다. 공개 자료 이용조건·시계열 revision 한계가 있다. 실제2026 입력 수집·서버 체결·업로드·공식 팀 순위·등록/제출은 이번에 실행하지 않았다.\n\n'
 text+='## 개발 핵심 검증·변경 선택과 시간 계수\n\nSTABLE 저장 checkpoint의 실제 U-Net shared/full 두 평가, gate0/1 경계 및 MLG 식을 CPU에서 검증했다. 정확한 저자 층수·Kalman 파라미터·padding·noise schedule 재현은 주장하지 않는다. 비용/노출/공통배분 대조는 verification/development_core_cost_review_2024.json 및 _2025.json에 있다. 추가 과학 변경은 선택하지 않았다. D 변형 상한1은 가용시각 보정에 이미 사용했고, S 수익 저조만으로 비용 계수/거래빈도/guidance/손실을 탐색하지 않았다. 수치 합계 오류 수정과 기존 25봉인 계좌 타깃 동등성·실패 계좌 보존/차감은 S_weight_roundoff_recovery.json 및 agent_roundoff_cache_compatibility.json에 기록했다.\n\n시간은 실측 계산시간과 별개로 전체 경과 wall + 기록된 stage duration을 합산하는 보수적 상한이다. stage가 wall 안에 중복 포함되며 idle/연결 간격도 wall에 남는다. 실패 S 계좌의 추가 시간은 이전 D 계좌 완료부터 실패까지 과대계수했고, 원장 account 시작 timestamp부터 실패까지의 실측 창도 verification/time_accounting.json에 함께 공개한다. 과대계수는 환불하지 않았다. 예약 수와 남은 검산7200초는 사용된 횟수/시간이 아니다. 최종 breakdown: '+json.dumps(__import__('analysis_results').time_accounting(),ensure_ascii=False)+'\n\n'
 text+='## 실행 명령과 예산\n\n```sh\ncd /Users/soobeenkim/Projects/ICAIF2026\n.venv-model-comparison/bin/python experiments/research_diffolio_stable_v1_20261005/study.py\n.venv-model-comparison/bin/python experiments/research_diffolio_stable_v1_20261005/audit_all.py\n```\n\n원장 실사용: '+json.dumps(actual,ensure_ascii=False)+'. 금융 LLM0; 유료 서비스·등록·제출·이메일0. 완료된 fit/계좌는 자동 재실행하지 않는다. 신규 파일 목록은 changed_files.json, 실패 목록은 study_failures.json 및 benchmark_failure_01.json/reviews/*.json에 보존한다. 그래프는 plots/, 상세 실제 거래·cash·NAV·30비중은 accounts/, 예측 cache는 forecasts/, checkpoint는 fits/에 있다.\n'
 destination=R/'docs/ICAIF2026_Diffolio_STABLE_research_20261005.md';destination.write_text(text);write('report_path.json',{'path':str(destination),'sha256':sha(destination)})

def final_checks_and_reviews():
 budget=Budget();started=time.monotonic();budget.check_time(verification=True);environment();flow_example();missing_execution_case()
 with (H/'independent_verification_report.json').open('x') as out:proc=subprocess.run([sys.executable,str(H/'audit_all.py')],stdout=out,stderr=subprocess.STDOUT,cwd=R,timeout=1800)
 assert proc.returncode==0,'INDEPENDENT_ALL_ACCOUNT_VERIFICATION_FAILED';preservation()
 fits={}
 for p in (H/'fits').glob('*/completed.json'):
  x=read(p);yr=int(p.parent.name[-4:]);assert x['scaler']['max_label_end']<=f'{yr}-12-31';fits[p.parent.name]={k:x['scaler'][k] for k in ['max_label_end','feature_fit_maxdate','train_rows']}
 availability=read(H/'availability_and_purge_verification.json');availability['fits']=fits;write('availability_and_purge_verification.json',availability)
 budget.duration('verification_time',time.monotonic()-started,'allaccount_and_preservation');reviews=final_reviews()
 expected=[f'{n}_{s}_train{y}' for n in ['D','S'] for s in SEEDS for y in [2023,2024]];win=read(H/'evaluation_windows.json');accounttags=[b+'_'+k for b in ['B0','B1','B2'] for k in win if k.startswith(('2024_','2025_'))]+[f'{n}_{s}_'+k for n in ['D','S'] for s in SEEDS for k in win if k.startswith(('2024_','2025_'))]
 complete=all((H/'fits'/tag/'completed.json').exists() for tag in expected) and all((H/'accounts'/tag/'sealed.json').exists() for tag in accounttags) and all(x.get('decision')=='approve' for x in reviews.values())
 with (H/'budget.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);ledger=read(H/'budget_ledger.json');ledger['actual']['active_seconds']=(now()-datetime.datetime.fromisoformat(budget.contract['started_utc'])).total_seconds()+sum(x.get('seconds',0) for x in ledger['events']);write('budget_ledger.json',ledger)
 report(complete,reviews);write('changed_files.json',{'new_research_files':[str(p.relative_to(R)) for p in sorted(H.rglob('*')) if p.is_file()],'docs':[str(p.relative_to(R)) for p in sorted((R/'docs').glob('ICAIF2026_Diffolio_STABLE*.md')) if str(p.relative_to(R)) not in read(H/'protected_manifest.json')['files']],'protected_original_changes':[],'incidental_out_of_current_scope_artifacts':['experiments/research_v5_20261004/local_verification/resumed_completion_check_20261004T151326603954Z.json','experiments/research_v5_20261004/local_verification/reconnection_verified_20261004T181257Z.json','docs/ICAIF2026_V5_reconnection_verified_20261004T181257Z.md'],'Ruflo_run_artifacts':'orchestration/ruflo/runs/ds_*_20261005/'})
 write('status.json',{'phase':'COMPARISON_COMPLETE' if complete else 'PARTIAL_OR_REVIEW_BLOCKED','updated_utc':now().isoformat(),'comparison_complete':complete,'execution_comparison_complete':complete,'valid_generative_model_comparison_complete':complete and all(x['model_numeric_domain_pass'] for yr in [2024,2025] for x in read(H/f'model_validity_{yr}.json')['model_results']),'actual':read(H/'budget_ledger.json')['actual'],'current_processes':'finalizationdriver exiting; heavy0','report':str(R/'docs/ICAIF2026_Diffolio_STABLE_research_20261005.md'),'remaining_blockers':[] if complete else ['See final_review_results or missing mandatoryfit/account'],'model_output_validity':{'2024':read(H/'model_validity_2024.json'),'2025':read(H/'model_validity_2025.json')},'comparison_scope':'Completed fallback-aware policy accounting comparison; not assertionallgenerative samples physicallyvalid ornormalprediction-onlyalpha','all_models_numerically_valid':all(x['model_numeric_domain_pass'] for yr in [2024,2025] for x in read(H/f'model_validity_{yr}.json')['model_results']),'financial_llm_calls':0,'real_server_readiness':False,'cycle27_reexecuted':False});budget.check_time(verification=True)
 print('COMPARISON_COMPLETE' if complete else 'PARTIAL_OR_REVIEW_BLOCKED',flush=True)
