"""검토할 한 가설과 유한 명령을 원자적으로 사전등록한다. 실행하지 않는다."""
from record_support import *

code=FOLDER/'code'; previous=LAB/'service/iterations/20261011T074749Z-8'
hashes={p.name:sha(p) for p in sorted(code.glob('*.py'))}
hashes['origin-snapshot.json']=sha(code/'origin-snapshot.json')
inspection=read(code/'model-implementation-check.json')
assert hashes==inspection['code_hashes']
for n in ('audit.py','common_daily_replay.py','origin-snapshot.json','runtime_config.py'):
    assert hashes[n]==sha(LAB/'remote-runtime'/n)
registry=read(LAB/'remote-service/stateful-interface-registry.json')
assert hashes['independent_audit.py']==registry['profiles']['stateful_v2']['auditor_sha256']
jobs=[]
for arm in ('real','detach'):
    for gpu,seed in enumerate((20261010,20261011,20261012)):
        job=f'{arm}_{seed}'
        argv=['env',f'TRADING_PROJECT_ROOT={ROOT}','PYTHONDONTWRITEBYTECODE=1',str(ROOT/'.venv/bin/python'),str(LAB/'remote-runtime/launch_job.py'),'--run-id',FOLDER.name,'--job-id',job,'--seed',str(seed),'--penalty','0.001','--gpu',str(gpu),'--mode','fit','--max-epochs','40','--max-seconds','240','--code-dir',str(code)]
        jobs.append({'arm':arm,'seed':seed,'job_id':job,'physical_gpu':gpu,'state_scale':1.0,'detach_before':arm=='detach','command_argv':argv})
evidence=[ref(FOLDER/n) for n in ('evidence-release.json','evidence-review.json','literature-review.json')]
evidence += [ref(previous/n) for n in ('decision.json','paired-results.json')]
inputs=evidence+[ref(ROOT/a['path']) for a in read(FOLDER/'evidence-release.json')['artifacts']]
inputs += [ref(p) for p in (LAB/'challenger-pilot/data.npz',LAB/'challenger-pilot/data-manifest.json',ROOT/'source/ICAIF2026/data/raw/hourly_market_data_2021_2026.parquet',LAB/'remote-service/stateful-interface-registry.json')]
fit={'training_rows':708,'market_source_end_max':'2023-12-27T20:00:00+00:00','label_end_max':'2023-12-29T14:30:00+00:00','validation_rows':251,'validation_target_end_max':'2024-12-31T14:30:00+00:00','scaler':'훈련708행만 fit; clip8 고정','state':'결정 이전 직전 세션의 관측가격과 자기주식·현금만 사용','purge':'라벨 종료2024미만; 훈련과 개발 경계 유지'}
learning=read(previous/'hypothesis.json')['fixed_learning_contract']
learning['objective']='-(mean(net)-2.5 var(net)-.001 mean(turnover))*10000; net 비용.001. before.detach 여부만 변경해 net 평균·분산·추가 회전율항의 이전목표 미분 경로에 함께 적용한다.'
limitations=['출력 gradient 차이는 parameter 성과나 기존코드 오류의 증거가 아니다.','같은 frozen 출력에서만 loss/net 값이 동일하다. 학습 궤적은 달라질 수 있다.','두 arm 모두 상태전이 기울기는 끊는다. 이번 비교는 비용용 이전목표 경로만 바꾼다.','기존 동일 seed 재현은 새 독립 표본이 아니다.','2024 개발에서 선택한 모델·기간의 진단이며 미관측 일반화·공식순위·기존6.020%와 직접 비교하지 않는다.','전체 컨테이너 해시/추출 바이트 접근과2025새 분석·추론·평가0을 구분한다.','hourly bar 의미·수정판·당시 공개 시점 가정은 유지한다.']
h={'iteration_id':FOLDER.name,'status':'research_only','created_at':now(),'registration_stage':'실행 전 사전등록; GPU 실행은 세 역할의 최종 가설SHA 검토와 실제 증거 검산 이후에만 수행','hypothesis':'이전 실험의 회전율 상충은 비용용 이전 목표까지 공동 미분하는 학습 경로에 일부 의존할 수 있다. 상태배율1과 동일 구조·초기값·목적의 순방향 값·40epoch·선택규칙을 고정하고 before.detach()만 적용하면 동일2024 정확 계좌에서 회전율이 대응 세시드 모두 감소할 것이다.','failure_evidence':evidence,'changed_component':'비용용 before의 이전 목표 기울기 경로만 차단. net.mean/net.var/추가TO에 함께 반영되며 수수료율·정규화계수·모델크기·상태배율을 바꾸지 않는다.','development_period':'2024','closed_test_periods':['2025'],'control_set':['real: 동일 상태배율1·기존 비용용 이전목표 기울기 유지','equal31: 같은 기간·초기NAV·정확 수수료의 균등 기준'],'seeds':[20261010,20261011,20261012],'budget':{'max_epochs':40,'max_seconds':240,'max_gpus':3,'max_jobs':6},'registered_jobs':jobs,'resource_contract':{'max_cycle_seconds':1800,'gpu_memory_limit_bytes':25769803776,'gpu_memory_enforcement':'물리 GPU24GiB 용량과 CUDA 메모리 오류 중단. 확장 없음. 실제 peak 미수집이면null.','audit_max_seconds_per_job':60,'max_concurrent_jobs':3,'minimum_final_review_reserve_seconds':180,'launch_cutoff':'남은 시간이 등록 GPU파동·독립감사·최종검토 예산보다 작으면 시작하지 않는다.'},'fit_cutoffs':fit,'fixed_learning_contract':learning,'prediction':{'primary':'detach의 정확계좌 회전율이 대응real보다 세시드 모두 감소(차이<-1e-12).','falsification':'어느 seed라도 감소하지 않으면 주예측 미충족. 악화 가능성도 있으며 결과에 따라 설정을 재탐색하지 않는다.','performance':'각seed의 real/equal31 대비 수익·Sharpe·낙폭·회전율 모두 보고. 일부 상충이면tradeoff_candidate; equal31 네지표 비열세와 하나 이상 개선이어야 improved 가능(1e-12).','diagnostics':['정확 수수료·보유가격손익의 산술분해','평균현금비중·목표주식비중 변화','TRADE/HOLD·보간·결측·fallback','동일초기tensor와 최종parameter 차이·선택epoch·모든history'],'representative_job':'detach_20261010','representative_reason':'결과를 보기 전 고정한 계약 대표이며 다른 두seed 및 세대조를 모두 보고한다.'},'stop_conditions':['원본 불일치·잔여 GPU자식·실제 peer 검토 미완료이면 실행 차단','job240초·40epoch 상한','등록결과 일부누락은partial; 실패 삭제·임의 재시도 없음','종료 후 추가 새 근거 없으면 근거 부족 대기'],'execution_contract':'stateful_v2','registry':ref(LAB/'remote-service/stateful-interface-registry.json'),'registered_auditor':ref(code/'independent_audit.py'),'code_hashes':hashes,'input_artifacts':inputs,'limitations':limitations}
write('hypothesis.json',h);write('preregistration-snapshot.json',h)
implementation={'iteration_id':FOLDER.name,'status':'research_only','hypothesis_sha256':sha(FOLDER/'hypothesis.json'),'command_argv':jobs[3]['command_argv'],'changed_files':[ref(code/n) for n in ('stateful_core.py','train.py')],'input_artifacts':inputs,'actual_execution':None,'fit_cutoffs':fit,'code_bundle':{'directory':str(code),'code_hashes':hashes,'approved_change':h['changed_component']},'registered_jobs':jobs,'implementation_check':ref(code/'model-implementation-check.json'),'execution_stage':'미실행','copied_template_notes':'code의 기존 검증기록.json·상호검토기록.json은 시작 복사본의 과거 기록이며 이번 결과로 쓰지 않는다.'}
write('implementation.json',implementation)
checks=[{'name':n,'status':'미실행','evidence':ref(FOLDER/'preregistration-snapshot.json')} for n in ('independent_accounting','period_alignment','metric_recalculation','input_cutoffs','preservation')]
review={'iteration_id':FOLDER.name,'status':'research_only','actual_agent_ids':IDS,'delegations':{},'replies':{},'peer_exchanges':[],'rules_review':'중간 검토상 단일 기울기 비교 적격. 최종 가설SHA 회신 대기.','validation_review':'훈련 경계·원본·새 자료 해시 확인. 구현 최종 재검토와 실행 감사는 미실행.','checks':checks,'metrics':None,'unresolved_findings':['실행 전 최종 가설SHA에 묶인 세 역할의 실제 최종 회신 검산이 남았다.'],'evidence_backend':'persisted_rollout'}
write('review.json',review)
guard=read(FOLDER/'preflight-preservation.json')
decision={'iteration_id':FOLDER.name,'status':'research_only','decided_at':now(),'verdict':'hold','contract_hashes':{n:sha(FOLDER/(n+'.json')) for n in ('hypothesis','implementation','review')},'result_artifacts':[],'selection_scope':'development_diagnostic','candidate_status':'undetermined','next_action':'세 역할의 현재 가설SHA 회신·6방향 교환을 검산한 다음에만 등록6작업을 실행한다.','stagnation_count':8,'test_exposure':{'closed_periods':['2025'],'new_evaluations':0,'used_for_selection':False,'prior_exposure_preserved':True},'constraints':{'paid_api_krw':0,'auto_promote':False,'official_orders':False,'evaluation_split':'validation','long_only':True,'stock_cap':.3,'evaluation_fee':.001},'original_guard':{'manifest':guard['manifest'],'before_passed':True,'after_passed':False},'reason':'실행 전 사전등록을 검토 중이다. 새 GPU 성과는 아직 없다.','improved':False,'requested_supervisor_state':'근거 부족 대기','supervisor_state_modified_by_parent':False}
write('decision.json',decision)
event('preregistration','대응3시드·6작업·상태배율1·before.detach 단일 비교를 사전등록했다.',hypothesis=ref(FOLDER/'hypothesis.json'))
print(json.dumps({'hypothesis_sha256':sha(FOLDER/'hypothesis.json'),'jobs':len(jobs),'code_hashes':hashes},ensure_ascii=False))
