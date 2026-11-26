"""등록된 실제 산출물을 연결하고 대응 비교한다. 재학습·재선택 기능 없음."""
from record_support import *
import math, collections, torch

h=read(FOLDER/'hypothesis.json');code=FOLDER/'code';run=ROOT/'runs/remote'/FOLDER.name
raw=(FOLDER/'codex-events.jsonl').read_text().splitlines()
dispatch=read(FOLDER/'launch-observations.json')
executions=[];jobs=[];artifacts=[];worker_results={};all_pass=True
for job in h['registered_jobs']:
    jid=job['job_id'];worker=run/'workers'/jid;launch=run/'launches'/jid
    state=read(launch/'state.json')
    if state['status']!='COMPLETED':raise ValueError('부분실행 기록 필요: '+jid)
    result=read(worker/'results.json');audit=read(worker/'independent-audit.json');ledger=read(worker/'ledger.json');history=read(worker/'history.json')
    assert result['status']=='COMPLETED' and result['epochs_completed']==40 and audit['status']=='PASS'
    assert result['preregister']['code_sha256']=={k:v for k,v in h['code_hashes'].items() if k.endswith('.py')}
    assert result['detach_before']==job['detach_before'] and result['state_scale']==1 and result['state_mode']=='real'
    for name,hashed in audit['input_sha256'].items():assert sha(worker/name)==hashed,(jid,name)
    assert audit['audit_sha256']==sha(code/'independent_audit.py')
    expected=result['results'][0]['validation']
    for k in KEYS:assert math.isclose(expected[k],audit['verified_metrics'][k],rel_tol=1e-10,abs_tol=1e-12)
    matches=[]
    for number,line in enumerate(raw,1):
        d=json.loads(line);item=d.get('item',{})
        if d.get('type')=='item.completed' and item.get('type')=='command_execution' and item.get('exit_code')==0 and all(a in item.get('command','') for a in job['command_argv']):
            matches.append({'line':number,'item_id':item['id'],'line_sha256':hashlib.sha256(line.encode()).hexdigest()})
    if not matches:raise ValueError('실제 명령 완료 증거 대기: '+jid)
    execution={'kind':'training','job_id':jid,'command_argv':job['command_argv'],'device':result['device'],'started_at':dispatch[jid]['dispatched_at'],'started_at_basis':'주 부모의 실제 명령 전달 직전 UTC 관측','ended_at':state['updated_at'],'exit_code':state['exit_code'],'log':ref(launch/'stdout.log'),'stderr':ref(launch/'stderr.log'),'results':ref(worker/'results.json'),'ledger':ref(worker/'ledger.json'),'model':ref(worker/'model.pt'),'command_evidence':matches[-1],'launcher_pid':state['launcher_pid'],'worker_pid':state['worker_pid'],'physical_gpu':job['physical_gpu'],'gpu_lock':result['preregister']['GPU배타잠금'],'wrapper_elapsed_seconds':state['elapsed_seconds'],'audit':ref(worker/'independent-audit.json')}
    executions.append(execution)
    for n in ('results.json','ledger.json','model.pt','independent-audit.json','preregister.json','initial-state.pt','history.json'):
        artifacts.append(ref(worker/n))
    cash=[r['cash']/(r['nav_before']-r['fee']) for r in ledger]
    changes=[math.fsum(abs(a-b) for a,b in zip(ledger[i]['target_weights'],ledger[i-1]['target_weights'])) for i in range(1,len(ledger))]
    fees=math.fsum(r['fee'] for r in ledger);price_pnl=math.fsum(r['nav_after_period']-r['nav_before']+r['fee'] for r in ledger)
    net_change=ledger[-1]['nav_after_period']-ledger[0]['nav_before']
    assert math.isclose(price_pnl-fees,net_change,abs_tol=1e-6)
    equal=result['results'][1]['validation'];directions=[expected['cumulative_return']-equal['cumulative_return'],expected['sharpe_ratio']-equal['sharpe_ratio'],equal['maximum_drawdown']-expected['maximum_drawdown'],equal['turnover']-expected['turnover']]
    summary={'job_id':jid,'arm':job['arm'],'seed':job['seed'],'metrics':expected,'equal31':{k:equal[k] for k in KEYS},'equal31_pareto_improved':all(x>=-1e-12 for x in directions) and any(x>1e-12 for x in directions),'selected_epoch':result['selected_epoch'],'epochs_completed':result['epochs_completed'],'history':history,'exact_fees_usd':fees,'price_pnl_usd':price_pnl,'nav_change_usd':net_change,'accounting_attribution_note':'보유가격손익과 수수료의 산술분해이며 과거 비용의 후속투자 효과를 분리한 인과효과가 아니다.','mean_cash_fraction_after_execution':math.fsum(cash)/len(cash),'mean_target_stock_l1_change':math.fsum(changes)/len(changes),'maximum_target_stock_weight':max(max(r['target_weights']) for r in ledger),'actions':dict(collections.Counter(r['action'] for r in ledger)),'reasons':dict(collections.Counter(r['reason'] for r in ledger)),'execution_price_substituted_count':sum(bool(r['execution_price_substituted']) for r in ledger),'execution_stale_asset_rows':sum(bool(r['execution_stale_assets']) for r in ledger),'initial_state_sha256':result['preregister']['initial_state_sha256'],'results':ref(worker/'results.json'),'ledger':ref(worker/'ledger.json'),'audit':ref(worker/'independent-audit.json'),'elapsed_seconds':state['elapsed_seconds']}
    jobs.append(summary);worker_results[jid]=summary
pairs=[]
for seed in h['seeds']:
    a=worker_results[f'real_{seed}'];b=worker_results[f'detach_{seed}']
    ai=torch.load(run/'workers'/a['job_id']/'initial-state.pt',map_location='cpu',weights_only=True);bi=torch.load(run/'workers'/b['job_id']/'initial-state.pt',map_location='cpu',weights_only=True)
    initial_equal=ai.keys()==bi.keys() and all(torch.equal(ai[k],bi[k]) for k in ai)
    assert initial_equal and a['initial_state_sha256']==b['initial_state_sha256']
    am=torch.load(run/'workers'/a['job_id']/'model.pt',map_location='cpu',weights_only=True)['state_dict'];bm=torch.load(run/'workers'/b['job_id']/'model.pt',map_location='cpu',weights_only=True)['state_dict']
    delta={k:b['metrics'][k]-a['metrics'][k] for k in KEYS};directions=[delta['cumulative_return'],delta['sharpe_ratio'],-delta['maximum_drawdown'],-delta['turnover']]
    old=read(ROOT/'runs/remote/20261011T074749Z-8/workers'/a['job_id']/'results.json')['results'][0]['validation']
    pairs.append({'seed':seed,'same_initial_tensors':initial_equal,'initial_state_sha256':a['initial_state_sha256'],'final_parameters_l2_difference':math.sqrt(math.fsum(float(((am[k].double()-bm[k].double())**2).sum()) for k in am)),'delta_detach_minus_real':delta,'all_four_nonworsening':all(x>=-1e-12 for x in directions),'any_strict_improvement':any(x>1e-12 for x in directions),'turnover_prediction_passed':delta['turnover']< -1e-12,'delta_fees_usd':b['exact_fees_usd']-a['exact_fees_usd'],'delta_price_pnl_usd':b['price_pnl_usd']-a['price_pnl_usd'],'delta_mean_cash_fraction':b['mean_cash_fraction_after_execution']-a['mean_cash_fraction_after_execution'],'control_reproduced_prior_metrics':all(abs(a['metrics'][k]-old[k])<=1e-12 for k in KEYS),'equal31_pareto_improved':b['equal31_pareto_improved']})
write('execution-records.json',{'iteration_id':FOLDER.name,'observed_at':now(),'completed_and_audited':len(jobs),'registered_jobs':len(h['registered_jobs']),'actual_executions':executions})
write('job-results.json',{'iteration_id':FOLDER.name,'observed_at':now(),'jobs':jobs,'all_audits_passed':True,'metric_units':'수익·낙폭·회전율은fraction, Sharpe는무차원','new_test_evaluations':0,'paid_api_krw':0})
write('paired-results.json',{'iteration_id':FOLDER.name,'observed_at':now(),'status':'COMPLETED','pairs':pairs,'mean_metrics':{arm:{k:math.fsum(j['metrics'][k] for j in jobs if j['arm']==arm)/3 for k in KEYS} for arm in ('real','detach')},'mean_is_ensemble_return':False,'primary_prediction_passed':all(p['turnover_prediction_passed'] for p in pairs),'all_changed_seeds_pareto_equal31':all(p['equal31_pareto_improved'] for p in pairs),'new_training_jobs':len(jobs),'new_test_evaluations':0,'paid_api_krw':0,'artifacts':artifacts,'limitations':['모든결과는2024개발진단이며미관측성과가아니다.','같은초기값·학습설정·선택규칙의파이프라인비교이다.','평균지표는seed산술평균이며앙상블수익이아니다.','고정독립감사는훈련비용근사미분자체를재계산하지않는다.']})
existing=set()
marker=FOLDER/'recorded-job-ids.json'
if marker.exists():existing=set(read(marker))
for j in jobs:
    if j['job_id'] not in existing:
        append('results.jsonl',{'type':'parent_job_result','iteration_id':FOLDER.name,'recorded_at':now(),'status':'COMPLETED','evaluation_split':'validation','test_evaluations':0,'selection_used_test':False,'paid_api_krw':0,**j});existing.add(j['job_id']);write('recorded-job-ids.json',sorted(existing))
event('execution_completed','등록된6개CUDA작업·독립감사와 대응초기tensor·전체seed 비교를 완료했다.',results=ref(FOLDER/'paired-results.json'))
print(json.dumps({'jobs':len(jobs),'pairs':pairs},ensure_ascii=False))
